"""Probe (illumination function) data structures and file I/O plugin interfaces."""

from __future__ import annotations
from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path
import logging
import math
from typing import cast

import numpy
from scipy.fft import fft2

from .accumulate import DiffractionMoments
from .assemble import AssembledDiffractionData
from .constants import PI, format_length
from .files import FileReader, FileWriter
from .fourier import fourier_shift_2d
from .geometry import ImageExtent, PixelGeometry
from .interpolate import resample_complex_on_grid, split_whole_pixel
from .moments import compute_intensity_moments
from .preprocess.diffraction import inpaint_bad_pixels
from .preprocess.noise import subtract_noise_floor
from .probe_positions import ProbePosition
from .propagate import (
    PropagatedWavefield,
    compute_far_field_pixel_geometry,
    compute_near_field_pixel_geometry,
    intensity,
)
from .scattering.geometry import ScatteringGeometry
from .typing import BooleanArrayType, ComplexArrayType, RealArrayType

logger = logging.getLogger(__name__)


def compute_shannon_entropy(distribution: RealArrayType, *, normalize: bool = True) -> float:
    """Shannon entropy (in bits) of a non-negative array treated as a distribution.

    Each element of ``distribution`` is normalized to a probability
    ``p_i = x_i / sum(x)`` and the Shannon entropy ``H = -sum(p_i log2 p_i)`` is
    computed over the non-zero probabilities. When ``normalize`` is ``True`` the
    result is divided by ``log2(N)`` (``N`` = number of elements), yielding a
    size-independent value in ``[0, 1]`` where ``1.0`` is a perfectly uniform
    distribution and values approaching ``0`` indicate concentration in a single
    element.

    Args:
        distribution: Array of non-negative values (e.g. an intensity or power
            spectrum). Negative values are clipped to zero.
        normalize: If ``True``, divide by ``log2(N)`` so the result lies in
            ``[0, 1]``. If ``False``, return the raw entropy in bits.

    Returns:
        The (optionally normalized) Shannon entropy. Returns ``0.0`` when the
        distribution has no positive mass.
    """
    values = numpy.clip(numpy.asarray(distribution, dtype=numpy.float64).ravel(), 0.0, None)
    total = values.sum()

    if total <= 0.0:
        return 0.0

    p = values / total
    nonzero = p[p > 0.0]
    entropy = -numpy.sum(nonzero * numpy.log2(nonzero))

    if normalize and p.size > 1:
        entropy /= numpy.log2(p.size)

    return float(entropy)


def compute_rms_contrast(image: RealArrayType) -> float:
    """Root-mean-square contrast ``std(I) / mean(I)`` of a non-negative image.

    Dividing by the mean makes the value independent of the image's overall scaling,
    so it is comparable between propagation planes and between probes. It attains a
    maximum where a converging beam is most concentrated, which makes it a focus
    indicator costing a single pass over the image rather than the median filter and
    sort that :func:`estimate_probe_size` requires.

    Returns:
        The RMS contrast, or ``0.0`` when the mean is not positive.
    """
    values = numpy.asarray(image, dtype=numpy.float64)
    mean = values.mean()

    if mean <= 0.0:
        return 0.0

    return float(values.std() / mean)


def compute_amplitude_deviation(wavefield: ComplexArrayType) -> float:
    """Normalized amplitude dispersion ``std(|psi|) / mean(|psi|)`` of a complex wavefield.

    The amplitude counterpart of :func:`compute_phase_deviation_rad`, normalized by the
    mean for the same scale-invariance reason as :func:`compute_rms_contrast`.

    Returns:
        The normalized amplitude deviation, or ``0.0`` when the mean amplitude is not
        positive.
    """
    return compute_rms_contrast(numpy.absolute(numpy.asarray(wavefield)))


def compute_phase_deviation_rad(wavefield: ComplexArrayType) -> float:
    """Intensity-weighted circular standard deviation of a wavefield's phase, in radians.

    With weights ``w = |psi|^2``, the normalized resultant of the phase distribution is
    ``R = |sum(w exp(i phi))| / sum(w)``. That simplifies to
    ``|sum(psi |psi|)| / sum(|psi|^2)``, so it is evaluated without ever taking an
    angle, and the dispersion reported is ``sqrt(-2 ln R)`` -- the circular analogue of
    a standard deviation, exactly recovering ``sigma`` for a wrapped-normal phase.

    Being built from a complex weighted sum, the result does not depend on where the
    branch cut of the phase happens to fall: a wavefield whose phase straddles
    ``+/-pi`` is measured as tightly clustered, where a plain standard deviation of
    :func:`numpy.angle` would report it as maximally dispersed. The same reasoning
    underlies the phase handling in :mod:`ptychodus.api.metrics`.

    Weighting by intensity means dim pixels, whose phase is the least trustworthy part
    of a reconstruction, contribute in proportion to how much light they carry.

    A flat wavefront gives ``0.0``. The value grows without bound as the phase spreads;
    for a phase that is uniformly distributed over the circle the resultant is limited
    only by the sample count, so the reported dispersion grows like ``sqrt(ln N)``.

    Returns:
        The circular standard deviation in radians; ``0.0`` when the wavefield carries
        no power, and ``inf`` in the degenerate case of an exactly vanishing resultant.
    """
    values = numpy.asarray(wavefield)
    amplitude = numpy.absolute(values)
    total_power = numpy.square(amplitude).sum()

    if total_power <= 0.0:
        return 0.0

    # sum(w exp(i phi)) == sum(|psi|^2 * psi / |psi|) == sum(psi |psi|), which also
    # leaves zero-amplitude pixels contributing nothing instead of dividing by zero.
    resultant = float(numpy.absolute(numpy.sum(values * amplitude)) / total_power)

    if resultant <= 0.0:
        return float('inf')

    # Rounding can push a perfectly coherent sum a hair above one, where the log would
    # return a small negative and the square root a NaN.
    return float(numpy.sqrt(-2.0 * numpy.log(min(resultant, 1.0))))


@dataclass(frozen=True)
class ProbeEntropyMetrics:
    """Normalized Shannon-entropy metrics for a probe, in bits and in ``[0, 1]``."""

    real_space_intensity_entropy: float
    """Normalized entropy of the real-space intensity distribution."""

    spectral_entropy: float
    """Normalized entropy of the power-spectrum (frequency-domain) distribution."""


@dataclass(frozen=True)
class ProbeSizeMetrics:
    """Probe size metrics: principal-axis tilt, FWHM and RMS extents, and encircled-energy diameter."""

    major_axis_tilt_rad: float
    minor_axis_tilt_rad: float

    fwhm_major_axis_length_m: float
    fwhm_minor_axis_length_m: float

    rms_major_axis_length_m: float
    rms_minor_axis_length_m: float

    encircled_energy_diameter_m: float


def _projected_fwhm(
    coordinate: RealArrayType,
    intensity: RealArrayType,
    num_bins: int,
) -> float:
    """FWHM of a 2D intensity distribution projected onto an arbitrary axis."""
    coord_flat = coordinate.ravel()
    intensity_flat = intensity.ravel()
    cmin = coord_flat.min()
    cmax = coord_flat.max()

    if cmax <= cmin:
        return 0.0

    hist, edges = numpy.histogram(
        coord_flat, bins=num_bins, range=(cmin, cmax), weights=intensity_flat
    )
    centers = 0.5 * (edges[:-1] + edges[1:])
    peak = hist.max()

    if peak <= 0.0:
        return 0.0

    half_max = 0.5 * peak
    above = hist >= half_max
    # Use the outermost crossings so isolated noise spikes inside the profile
    # don't fragment the half-max interval.
    left_idx = numpy.argmax(above)
    right_idx = len(above) - 1 - numpy.argmax(above[::-1])

    if left_idx == 0:
        left_x = centers[0]
    else:
        y0 = hist[left_idx - 1]
        y1 = hist[left_idx]
        x0 = centers[left_idx - 1]
        x1 = centers[left_idx]
        left_x = x0 + (half_max - y0) * (x1 - x0) / (y1 - y0) if y1 > y0 else x0

    if right_idx >= len(centers) - 1:
        right_x = centers[-1]
    else:
        y0 = hist[right_idx]
        y1 = hist[right_idx + 1]
        x0 = centers[right_idx]
        x1 = centers[right_idx + 1]
        right_x = x0 + (half_max - y0) * (x1 - x0) / (y1 - y0) if y0 > y1 else x1

    return float(right_x - left_x)


def _compute_axis_tilt_rad(axis: RealArrayType) -> float:
    """The angle of *axis* from the x axis, folded into ``[-pi/2, pi/2)``.

    An eigenvector's direction is sign-ambiguous, so its angle is only defined modulo pi.
    """
    angle = numpy.arctan2(axis[1], axis[0])
    return float((angle + PI / 2.0) % PI - PI / 2.0)


def estimate_probe_size(
    probe_intensity: RealArrayType,
    pixel_geometry: PixelGeometry,
    *,
    energy_fraction: float = 0.8,
    mad_threshold: float = 4.5,
) -> ProbeSizeMetrics:
    """Estimate transverse probe-size metrics from a 2D intensity distribution.

    The pipeline is:

    1. **Pre-filter and noise floor.** The input is cleaned by
       :func:`ptychodus.api.preprocess.noise.subtract_noise_floor`: a 3x3
       median filter suppresses hot pixels and other isolated outliers, Otsu's
       method identifies the background class when the histogram is bimodal
       and the outermost ring of pixels stands in for it when it is not, the
       background is subtracted, and pixels below ``background + mad_threshold
       * MAD`` are set to zero. Pixels above the threshold keep their full
       height, so every width below is that of the measured profile, truncated
       only where it sinks into the noise. Larger ``mad_threshold`` is more
       aggressive at suppressing noise but truncates more of the wings.
    2. **Principal axes.** The centroid and intensity-weighted 2x2 covariance
       are computed on the cleaned image (in physical metres). Its eigenvectors
       define the major/minor axes; the tilt of each is reported in radians,
       folded into ``[-pi/2, pi/2)`` since the axis direction is sign-ambiguous.
    3. **RMS widths.** Twice the square root of each covariance eigenvalue —
       i.e. the full ``2 sigma`` width of the intensity distribution along
       each principal axis. The factor of two makes these comparable to the
       FWHM and encircled-energy *diameters* rather than radii.
    4. **FWHM widths.** The cleaned intensity is projected onto each principal
       axis (weighted 1D histogram) and the full width at half maximum is read
       off by linearly interpolating the outermost half-max crossings, which
       makes the result insensitive to isolated bins above half-max inside the
       profile.
    5. **Encircled-energy diameter.** Pixels are sorted by radial distance from
       the centroid; the cumulative cleaned power is taken; and the diameter
       reported is twice the radius at which the cumulative power reaches
       ``energy_fraction`` of the total (with linear interpolation between
       adjacent sorted pixels).

    The major and minor axis tilts in :class:`ProbeSizeMetrics` are *shared*
    between the FWHM and RMS measurements: both are reported along the
    eigenvectors of the second-moment covariance. This assumes the intensity
    distribution is approximately elliptically symmetric (the typical case for
    Gaussian-like probes), so the half-max contour and the variance ellipse
    line up. For distributions where they don't — bimodal lobes, vortex /
    donut probes, or strongly non-elliptical apertures — the reported FWHM
    values are still the projections onto the variance principal axes, which
    may not coincide with the directions of largest / smallest half-max
    extent.

    Args:
        probe_intensity: 2D array of intensity values (any non-negative units).
        pixel_geometry: Physical pixel size used to convert pixel indices into
            metres.
        energy_fraction: Fraction of cleaned total power that defines the
            encircled-energy diameter; must be in ``(0, 1]``.
        mad_threshold: Significance threshold, in units of MAD, above the
            estimated background; pixels below it are set to zero. ``0.0``
            keeps every pixel above the background.

    Raises:
        ValueError: If ``probe_intensity`` is not 2D, ``energy_fraction`` is
            outside ``(0, 1]``, or ``mad_threshold`` is negative.

    Returns:
        A :class:`ProbeSizeMetrics` populated with the shared axis tilts and
        the FWHM, RMS, and encircled-energy widths. If thresholding wipes out
        all signal (cleaned total power is zero), every field is returned as
        ``0.0``.
    """

    if probe_intensity.ndim != 2:
        raise ValueError(f'probe_intensity must be 2-dimensional, got {probe_intensity.ndim}D')

    if not (0.0 < energy_fraction <= 1.0):
        raise ValueError(f'energy_fraction must be in (0, 1], got {energy_fraction}')

    if mad_threshold < 0.0:
        raise ValueError(f'mad_threshold must be non-negative, got {mad_threshold}')

    height_px, width_px = probe_intensity.shape

    cleaned, _ = subtract_noise_floor(
        probe_intensity, mad_threshold=mad_threshold, fall_back_to_border=True
    )
    moments = compute_intensity_moments(cleaned)

    if not moments.total > 0.0:
        return ProbeSizeMetrics(
            major_axis_tilt_rad=0.0,
            minor_axis_tilt_rad=0.0,
            fwhm_major_axis_length_m=0.0,
            fwhm_minor_axis_length_m=0.0,
            rms_major_axis_length_m=0.0,
            rms_minor_axis_length_m=0.0,
            encircled_energy_diameter_m=0.0,
        )

    pixel_width_m = pixel_geometry.width_m
    pixel_height_m = pixel_geometry.height_m
    y_idx, x_idx = numpy.mgrid[:height_px, :width_px]  # noqa: N806
    dx = (x_idx - width_px // 2 - moments.centroid_x_px) * pixel_width_m
    dy = (y_idx - height_px // 2 - moments.centroid_y_px) * pixel_height_m

    mxx = moments.covariance_xx_px2 * pixel_width_m**2
    myy = moments.covariance_yy_px2 * pixel_height_m**2
    mxy = moments.covariance_xy_px2 * pixel_width_m * pixel_height_m
    covariance = numpy.array([[mxx, mxy], [mxy, myy]])

    eigenvalues, eigenvectors = numpy.linalg.eigh(covariance)
    rms_minor_m = 2.0 * numpy.sqrt(max(eigenvalues[0], 0.0))
    rms_major_m = 2.0 * numpy.sqrt(max(eigenvalues[1], 0.0))
    minor_axis = eigenvectors[:, 0]
    major_axis = eigenvectors[:, 1]

    major_tilt = _compute_axis_tilt_rad(major_axis)
    minor_tilt = _compute_axis_tilt_rad(minor_axis)

    num_bins = max(height_px, width_px)
    projection_major = dx * major_axis[0] + dy * major_axis[1]
    projection_minor = dx * minor_axis[0] + dy * minor_axis[1]
    fwhm_major = _projected_fwhm(projection_major, cleaned, num_bins)
    fwhm_minor = _projected_fwhm(projection_minor, cleaned, num_bins)

    radial = numpy.hypot(dx, dy).ravel()
    intensity_flat = cleaned.ravel()
    order = numpy.argsort(radial)
    sorted_radii = radial[order]
    sorted_power = intensity_flat[order]
    cumulative = numpy.cumsum(sorted_power)
    target = energy_fraction * cumulative[-1]
    idx = numpy.searchsorted(cumulative, target)

    if idx <= 0:
        encircled_radius = sorted_radii[0]
    elif idx >= len(sorted_radii):
        encircled_radius = sorted_radii[-1]
    else:
        c0 = cumulative[idx - 1]
        c1 = cumulative[idx]
        r0 = sorted_radii[idx - 1]
        r1 = sorted_radii[idx]
        encircled_radius = r0 + (target - c0) * (r1 - r0) / (c1 - c0) if c1 > c0 else r1

    return ProbeSizeMetrics(
        major_axis_tilt_rad=major_tilt,
        minor_axis_tilt_rad=minor_tilt,
        fwhm_major_axis_length_m=fwhm_major,
        fwhm_minor_axis_length_m=fwhm_minor,
        rms_major_axis_length_m=float(rms_major_m),
        rms_minor_axis_length_m=float(rms_minor_m),
        encircled_energy_diameter_m=float(2.0 * encircled_radius),
    )


@dataclass(frozen=True)
class ProbeExtent:
    """A probe's angular spread, and the real-space sizes it implies at the object.

    `spread_major_per_m` and `spread_minor_per_m` are the 1-sigma widths of the far-field
    intensity, in cycles per meter, along its principal axes, the major tilted
    `major_axis_tilt_rad` from x. The object sits `defocus_distance_m` past the focus.

    Two kinds of size follow from them. A **beam** width is the probe's own second
    moment, ``sigma**2 = sigma_0**2 + (lambda * z * sigma_q)**2`` with the
    transform-limited waist ``sigma_0 = 1 / (4 pi sigma_q)``: exact for a Gaussian beam
    at any defocus. An **aperture** width is the geometric shadow of the cone,
    ``lambda * |z| * sigma_q``, which is what the hard-edged disk and rectangle
    generators take as their size; it leaves out the diffraction tails around the
    shadow, which carry second moment but are not part of the aperture. At zero defocus
    there is no shadow, and the aperture width falls back to the waist. A **focal waist**
    is the 1/e^2 intensity radius ``2 sigma_0`` of that transform-limited waist, the size
    a Gaussian beam is specified by at its focus; it depends on the spread alone, so it
    holds at any defocus.

    Two measures say how far from focus the object sits. The **depth of focus**
    ``lambda / NA**2`` depends on the spread alone, and the **Fresnel number** is the
    defocus in units of it. The Fresnel number is also ``R**2 / (lambda |z|)`` for the
    shadow radius ``R``, half of `disk_diameter_m`: below one, a curved hard-edged
    aperture is no longer the geometric-optics model it stands for, and the probe is
    within a few Rayleigh ranges ``1 / (4 pi lambda sigma_q**2)`` of its waist.
    """

    spread_major_per_m: float
    spread_minor_per_m: float
    major_axis_tilt_rad: float
    photon_wavelength_m: float
    defocus_distance_m: float

    def _waist_sigma_m(self, spread_per_m: float) -> float:
        """The transform-limited 1-sigma waist ``1 / (4 pi sigma_q)``."""
        return 1.0 / (4.0 * PI * spread_per_m)

    def _beam_width_m(self, spread_per_m: float) -> float:
        return math.hypot(
            self._waist_sigma_m(spread_per_m),
            self.photon_wavelength_m * self.defocus_distance_m * spread_per_m,
        )

    def _aperture_width_m(self, spread_per_m: float) -> float:
        if self.defocus_distance_m == 0.0:
            return self._waist_sigma_m(spread_per_m)

        return self.photon_wavelength_m * abs(self.defocus_distance_m) * spread_per_m

    def _along_x_and_y(self, along_major_m: float, along_minor_m: float) -> tuple[float, float]:
        cos_tilt = math.cos(self.major_axis_tilt_rad)
        sin_tilt = math.sin(self.major_axis_tilt_rad)
        return (
            math.hypot(along_major_m * cos_tilt, along_minor_m * sin_tilt),
            math.hypot(along_major_m * sin_tilt, along_minor_m * cos_tilt),
        )

    def _isotropic(self, along_major_m: float, along_minor_m: float) -> float:
        return math.sqrt((along_major_m**2 + along_minor_m**2) / 2.0)

    @property
    def beam_sigma_x_m(self) -> float:
        major = self._beam_width_m(self.spread_major_per_m)
        minor = self._beam_width_m(self.spread_minor_per_m)
        return self._along_x_and_y(major, minor)[0]

    @property
    def beam_sigma_y_m(self) -> float:
        major = self._beam_width_m(self.spread_major_per_m)
        minor = self._beam_width_m(self.spread_minor_per_m)
        return self._along_x_and_y(major, minor)[1]

    @property
    def beam_sigma_m(self) -> float:
        """The isotropic beam width with the same mean variance, ``sqrt((a**2 + b**2) / 2)``."""
        return self._isotropic(
            self._beam_width_m(self.spread_major_per_m),
            self._beam_width_m(self.spread_minor_per_m),
        )

    @property
    def focal_waist_x_m(self) -> float:
        """The 1/e^2 intensity radius along x at the focus, ``2 sigma_0``, at any defocus.

        Transform-limited: a partly coherent beam spreads wider in the far field than its
        focal waist implies, so this underestimates that beam's waist.
        """
        major = 2.0 * self._waist_sigma_m(self.spread_major_per_m)
        minor = 2.0 * self._waist_sigma_m(self.spread_minor_per_m)
        return self._along_x_and_y(major, minor)[0]

    @property
    def focal_waist_y_m(self) -> float:
        """The 1/e^2 intensity radius along y at the focus; see `focal_waist_x_m`."""
        major = 2.0 * self._waist_sigma_m(self.spread_major_per_m)
        minor = 2.0 * self._waist_sigma_m(self.spread_minor_per_m)
        return self._along_x_and_y(major, minor)[1]

    @property
    def gaussian_fwhm_m(self) -> float:
        """A Gaussian's full width at half maximum is ``2 sqrt(2 ln 2) sigma``."""
        return 2.0 * math.sqrt(2.0 * math.log(2.0)) * self.beam_sigma_m

    @property
    def disk_diameter_m(self) -> float:
        """A uniform disk of diameter ``D`` has ``sigma = D / 4`` along any axis."""
        return 4.0 * self._isotropic(
            self._aperture_width_m(self.spread_major_per_m),
            self._aperture_width_m(self.spread_minor_per_m),
        )

    @property
    def rectangle_width_m(self) -> float:
        """A uniform rectangle of width ``W`` has ``sigma_x = W / sqrt(12)``."""
        major = self._aperture_width_m(self.spread_major_per_m)
        minor = self._aperture_width_m(self.spread_minor_per_m)
        return math.sqrt(12.0) * self._along_x_and_y(major, minor)[0]

    @property
    def rectangle_height_m(self) -> float:
        """A uniform rectangle of height ``H`` has ``sigma_y = H / sqrt(12)``."""
        major = self._aperture_width_m(self.spread_major_per_m)
        minor = self._aperture_width_m(self.spread_minor_per_m)
        return math.sqrt(12.0) * self._along_x_and_y(major, minor)[1]

    @property
    def depth_of_focus_m(self) -> float:
        """``lambda / NA**2 = 1 / (lambda q_max**2)``, with ``q_max = 2 sigma_q`` the radius
        of the uniform disk of the same mean spread, as for `disk_diameter_m`."""
        spread_per_m = self._isotropic(self.spread_major_per_m, self.spread_minor_per_m)
        return 1.0 / (self.photon_wavelength_m * (2.0 * spread_per_m) ** 2)

    @property
    def fresnel_number(self) -> float:
        """The defocus in depths of focus, ``|z| / depth_of_focus_m``; zero at focus."""
        return abs(self.defocus_distance_m) / self.depth_of_focus_m


def estimate_probe_extent(
    mean_pattern: RealArrayType,
    probe_geometry: ProbeGeometry,
    *,
    photon_wavelength_m: float,
    defocus_distance_m: float,
    bad_pixels: BooleanArrayType | None = None,
    mad_threshold: float = 4.5,
) -> ProbeExtent:
    """Estimate the probe's real-space size from the second moments of its far-field intensity.

    The mean diffraction pattern is the probe's power spectrum, attenuated and blurred
    by the sample but not reshaped by it, so its second moments are the probe's angular
    spread. They are measured by :func:`estimate_probe_size` on the pattern's
    reciprocal-space grid, ``dq = 1 / (N * dx)`` with ``dx`` the probe pixel size, which
    first removes the background and the noise around the bright field. The returned
    :class:`ProbeExtent` turns that spread into the sizes the parametric probes take at
    an object *defocus_distance_m* past the focus.

    At zero defocus only the transform-limited waist is left, which describes a Gaussian
    focus but only approximates the Airy-like focus of a hard-edged aperture; a warning
    says so.

    A bright field with a central stop -- a zone plate's annulus -- has more spread for
    its outer radius than a full disk: the disk diameter reads ``sqrt(1 + (r_i /
    r_o)**2)`` times the outer diameter, about 5% more at a stop of a third.

    Pixels flagged in *bad_pixels* are inpainted before the moments are taken.
    *mad_threshold* sets the noise rejection, as for :func:`estimate_probe_size`.

    Raises:
        ValueError: if *mean_pattern* does not have the probe's shape, or no signal
            rises above the noise floor.
    """
    height_px, width_px = mean_pattern.shape[-2:]

    if (width_px, height_px) != (probe_geometry.width_px, probe_geometry.height_px):
        raise ValueError(
            f'Mean pattern shape ({width_px}x{height_px} px) does not match the probe '
            f'({probe_geometry.width_px}x{probe_geometry.height_px} px)!'
        )

    pattern = mean_pattern

    if bad_pixels is not None:
        # A float64 pattern inpaints to float64; the overload only promises the family.
        pattern = cast(
            RealArrayType, inpaint_bad_pixels(mean_pattern.astype(numpy.float64), bad_pixels)
        )

    spread = estimate_probe_size(
        pattern,
        PixelGeometry(
            width_m=1.0 / (width_px * probe_geometry.pixel_width_m),
            height_m=1.0 / (height_px * probe_geometry.pixel_height_m),
        ),
        mad_threshold=mad_threshold,
    )
    # The reported RMS lengths are 2 sigma, here in cycles per meter.
    sigma_q_major = spread.rms_major_axis_length_m / 2.0
    sigma_q_minor = spread.rms_minor_axis_length_m / 2.0

    if not sigma_q_minor > 0.0:
        raise ValueError('No signal rises above the noise floor of the mean pattern!')

    if defocus_distance_m == 0.0:
        logger.warning(
            'No defocus: the probe extent is the transform-limited waist of a Gaussian beam, '
            'which only approximates the focus of a hard-edged aperture.'
        )

    return ProbeExtent(
        spread_major_per_m=sigma_q_major,
        spread_minor_per_m=sigma_q_minor,
        major_axis_tilt_rad=spread.major_axis_tilt_rad,
        photon_wavelength_m=photon_wavelength_m,
        defocus_distance_m=defocus_distance_m,
    )


class FocusPolarity(Enum):
    """Whether a focus metric is best at a minimum or a maximum of its z curve."""

    MINIMUM = auto()
    MAXIMUM = auto()


class ProbeFocusMetric(Enum):
    """Focus metrics sampled along a propagation axis.

    Each member pairs a short display name with the direction in which the metric
    improves and the SI unit its samples are stored in (``'m'``, ``'rad'``, or the
    empty string when dimensionless). The name deliberately carries no unit -- callers
    append one derived from :attr:`si_unit`, converting to whichever display unit suits
    them, so that a script and a GUI describe the same quantity the same way.
    """

    FWHM_MAJOR = ('FWHM Major Axis', FocusPolarity.MINIMUM, 'm')
    FWHM_MINOR = ('FWHM Minor Axis', FocusPolarity.MINIMUM, 'm')
    RMS_MAJOR = ('RMS Major Axis', FocusPolarity.MINIMUM, 'm')
    RMS_MINOR = ('RMS Minor Axis', FocusPolarity.MINIMUM, 'm')
    ENCIRCLED_ENERGY_DIAMETER = ('Encircled Energy Diameter', FocusPolarity.MINIMUM, 'm')
    PEAK_INTENSITY = ('Peak Intensity', FocusPolarity.MAXIMUM, '')
    RMS_CONTRAST = ('RMS Contrast', FocusPolarity.MAXIMUM, '')
    INTENSITY_ENTROPY = ('Intensity Entropy', FocusPolarity.MINIMUM, '')
    AMPLITUDE_DEVIATION = ('Amplitude Deviation', FocusPolarity.MAXIMUM, '')
    PHASE_DEVIATION = ('Phase Deviation', FocusPolarity.MINIMUM, 'rad')

    def __init__(self, label: str, polarity: FocusPolarity, si_unit: str) -> None:
        self.label = label
        self.polarity = polarity
        self.si_unit = si_unit


@dataclass(frozen=True)
class ProbeFocusSeries:
    """One focus metric sampled at every plane of a propagated probe."""

    metric: ProbeFocusMetric
    """Which metric this curve measures, and how to interpret it."""

    value: RealArrayType
    """Samples in the SI unit named by ``metric.si_unit``, one per propagation step."""


@dataclass(frozen=True)
class FocalPlane:
    """Best-focus plane estimated from a single metric curve."""

    coordinate_m: float
    """Propagation coordinate of the estimated focus, in meters."""

    value: float
    """The metric's value there, interpolated when :attr:`is_refined` is true."""

    step: int
    """Index of the sampled plane nearest the focus."""

    is_refined: bool
    """Whether sub-step interpolation succeeded. When false the estimate is the
    extremal sample itself, so its precision is the sample spacing."""


@dataclass(frozen=True)
class ProbeFocusCurves:
    """Focus metrics for a propagated probe, sampled along the propagation axis."""

    coordinate_m: RealArrayType
    """Propagation coordinates in meters, shape ``(num_steps,)``."""

    series: Sequence[ProbeFocusSeries]
    """One entry per sampled metric, each the same length as :attr:`coordinate_m`."""

    def get_series(self, metric: ProbeFocusMetric) -> ProbeFocusSeries:
        """Return the sampled curve for *metric*.

        Raises:
            KeyError: If *metric* was not sampled.
        """
        for series in self.series:
            if series.metric is metric:
                return series

        raise KeyError(f'No focus series for {metric}!')

    def get_focal_plane(self, metric: ProbeFocusMetric) -> FocalPlane:
        """Best-focus plane according to *metric*, via :func:`estimate_focal_plane`.

        Raises:
            KeyError: If *metric* was not sampled.
        """
        series = self.get_series(metric)
        return estimate_focal_plane(self.coordinate_m, series.value, metric.polarity)


def estimate_focal_plane(
    coordinate_m: RealArrayType, value: RealArrayType, polarity: FocusPolarity
) -> FocalPlane:
    """Locate the best-focus plane of a sampled metric curve by parabolic refinement.

    The extremal sample is found according to *polarity*, a parabola is fitted through
    it and its two neighbors, and the vertex is reported. This resolves the focus to a
    fraction of the sample spacing, and is exact wherever the curve is locally
    quadratic -- which these metrics are near their extremum.

    The refinement is abandoned, and the extremal sample returned unchanged with
    :attr:`FocalPlane.is_refined` false, whenever it cannot be trusted:

    - there are fewer than three samples, or the extremum falls on either end of the
      curve, so that it is not bracketed;
    - the parabola is degenerate, meaning a flat or near-flat neighborhood in which the
      vertex could land anywhere;
    - the vertex leaves the bracketing interval.

    Args:
        coordinate_m: Propagation coordinates in meters, evenly spaced and increasing.
        value: Metric samples, the same shape as *coordinate_m*.
        polarity: Whether the metric is best at a minimum or a maximum.

    Raises:
        ValueError: If the two arrays differ in shape, or are empty.
    """
    coordinates = numpy.asarray(coordinate_m, dtype=numpy.float64)
    values = numpy.asarray(value, dtype=numpy.float64)

    if coordinates.shape != values.shape:
        raise ValueError(
            f'Coordinate and value arrays must have same shape; '
            f'got {coordinates.shape} vs {values.shape}!'
        )

    if values.size == 0:
        raise ValueError('Cannot locate a focal plane in an empty curve!')

    if polarity is FocusPolarity.MAXIMUM:
        index = int(numpy.argmax(values))
    else:
        index = int(numpy.argmin(values))

    grid_plane = FocalPlane(
        coordinate_m=float(coordinates[index]),
        value=float(values[index]),
        step=index,
        is_refined=False,
    )

    if values.size < 3 or index == 0 or index == values.size - 1:
        return grid_plane

    y_left = values[index - 1]
    y_here = values[index]
    y_right = values[index + 1]
    denominator = y_left - 2.0 * y_here + y_right

    # Scale the flatness tolerance to the curve so that the test means the same thing
    # whether the samples are nanometer-scale lengths or order-one dimensionless ratios.
    tolerance = 1e-12 * max(float(numpy.absolute(values).max()), 1.0)

    if numpy.absolute(denominator) <= tolerance:
        return grid_plane

    offset = 0.5 * (y_left - y_right) / denominator

    if numpy.absolute(offset) > 1.0:
        return grid_plane

    # The vertex formula assumes the even spacing the coordinates are documented to
    # have, which half the span of the bracketing pair measures; on an uneven grid the
    # refinement is only approximate.
    spacing_m = 0.5 * (coordinates[index + 1] - coordinates[index - 1])
    focus_m = coordinates[index] + offset * spacing_m
    # Vertex of the same parabola: y(x*) = y_here - (y_left - y_right) * x* / 4.
    vertex = y_here - 0.25 * (y_left - y_right) * offset

    return FocalPlane(
        coordinate_m=float(focus_m),
        value=float(vertex),
        step=int(numpy.argmin(numpy.absolute(coordinates - focus_m))),
        is_refined=True,
    )


def compute_probe_focus_curves(
    propagated_probe: PropagatedWavefield, *, mode: int = 0
) -> ProbeFocusCurves:
    """Sample every :class:`ProbeFocusMetric` at each plane of a propagated probe.

    The result is the input to :func:`estimate_focal_plane`, and is what turns a stack
    of propagated wavefields into a statement about where the probe comes to focus.

    Two families are measured on different data. The size and intensity metrics use the
    mode-summed intensity, since that is the physically observable quantity. The
    amplitude and phase deviations are measured on a single incoherent mode selected by
    *mode*, because phase is only defined per mode -- summing mutually incoherent modes
    is meaningful in intensity alone.

    Values are stored raw and in SI units, with no normalization applied, so that a
    caller comparing curves on one axis controls that choice itself.

    Cost is dominated by :func:`estimate_probe_size`, which median-filters, runs Otsu,
    and sorts every pixel once per plane; expect this to scale linearly in the step
    count and to run for seconds over a long sweep. The intensity stack is materialized
    once here rather than per step, since :attr:`PropagatedWavefield.intensity` rebuilds it
    on every access and would otherwise make the sweep quadratic.

    Args:
        propagated_probe: The propagated wavefield stack to measure.
        mode: Zero-based incoherent mode used for the wavefront metrics.

    Raises:
        ValueError: If *mode* is not a valid incoherent mode index.
    """
    num_modes = propagated_probe.num_incoherent_modes

    if not 0 <= mode < num_modes:
        raise ValueError(f'Mode index must be in [0, {num_modes}); got {mode}!')

    # Hoisted deliberately -- see the note on cost above.
    stack = propagated_probe.intensity
    pixel_geometry = propagated_probe.pixel_geometry
    num_steps = propagated_probe.num_steps

    coordinate_m = numpy.linspace(
        propagated_probe.begin_coordinate_m,
        propagated_probe.end_coordinate_m,
        num_steps,
    )
    samples: dict[ProbeFocusMetric, list[float]] = {metric: [] for metric in ProbeFocusMetric}

    for step in range(num_steps):
        plane = stack[step]
        size = estimate_probe_size(plane, pixel_geometry)
        wavefield = propagated_probe.get_xy_wavefield(step, mode)

        step_values = {
            ProbeFocusMetric.FWHM_MAJOR: size.fwhm_major_axis_length_m,
            ProbeFocusMetric.FWHM_MINOR: size.fwhm_minor_axis_length_m,
            ProbeFocusMetric.RMS_MAJOR: size.rms_major_axis_length_m,
            ProbeFocusMetric.RMS_MINOR: size.rms_minor_axis_length_m,
            ProbeFocusMetric.ENCIRCLED_ENERGY_DIAMETER: size.encircled_energy_diameter_m,
            ProbeFocusMetric.PEAK_INTENSITY: float(plane.max()),
            ProbeFocusMetric.RMS_CONTRAST: compute_rms_contrast(plane),
            ProbeFocusMetric.INTENSITY_ENTROPY: compute_shannon_entropy(plane),
            ProbeFocusMetric.AMPLITUDE_DEVIATION: compute_amplitude_deviation(wavefield),
            ProbeFocusMetric.PHASE_DEVIATION: compute_phase_deviation_rad(wavefield),
        }

        for metric, metric_value in step_values.items():
            samples[metric].append(metric_value)

    return ProbeFocusCurves(
        coordinate_m=coordinate_m,
        series=tuple(
            ProbeFocusSeries(metric=metric, value=numpy.array(values))
            for metric, values in samples.items()
        ),
    )


@dataclass(frozen=True)
class ProbeTransverseCoordinates:
    """2D Cartesian coordinate arrays for the transverse plane of the probe, in meters."""

    x_m: RealArrayType
    y_m: RealArrayType

    @property
    def position_r_m(self) -> RealArrayType:
        return numpy.hypot(self.y_m, self.x_m)

    @property
    def angle_rad(self) -> RealArrayType:
        return numpy.arctan2(self.y_m, self.x_m)


def _axis_offset_px(size_px: int) -> float:
    """How far pixel ``size_px // 2`` lies past the midpoint ``(size_px - 1) / 2``."""
    return size_px // 2 - (size_px - 1) / 2


@dataclass(frozen=True)
class PatchBounds:
    """Indexing bounds and sub-pixel offset for a probe-sized patch anchored at a float object-pixel center.

    ``x_slice`` and ``y_slice`` are numpy slices that select a
    ``height_px x width_px`` region from an object canvas at the integer
    lower-left corner. ``dx`` and ``dy`` are the residual sub-pixel offsets
    that a Fourier shift must apply to the probe.
    """

    x_slice: slice
    y_slice: slice
    dx: float
    dy: float


@dataclass(frozen=True)
class ProbeGeometry:
    """Pixel dimensions and physical size of the probe array."""

    width_px: int
    height_px: int
    pixel_width_m: float
    pixel_height_m: float

    @classmethod
    def from_far_field(
        cls,
        detector_pixel_geometry: PixelGeometry,
        image_extent: ImageExtent,
        *,
        wavelength_m: float,
        distance_m: float,
    ) -> ProbeGeometry:
        """Sample-plane probe geometry from the Fraunhofer relation ``dx_sample = lambda * |z| / (N * dx_detector)``."""
        pixel_geometry = compute_far_field_pixel_geometry(
            detector_pixel_geometry,
            image_extent,
            wavelength_m=wavelength_m,
            propagation_distance_m=distance_m,
        )
        return cls(
            width_px=image_extent.width_px,
            height_px=image_extent.height_px,
            pixel_width_m=pixel_geometry.width_m,
            pixel_height_m=pixel_geometry.height_m,
        )

    @classmethod
    def from_near_field(
        cls,
        detector_pixel_geometry: PixelGeometry,
        image_extent: ImageExtent,
        *,
        magnification: float,
    ) -> ProbeGeometry:
        """Sample-plane probe geometry from the geometric projection ``dx_sample = dx_detector / M``."""
        pixel_geometry = compute_near_field_pixel_geometry(
            detector_pixel_geometry, magnification=magnification
        )
        return cls(
            width_px=image_extent.width_px,
            height_px=image_extent.height_px,
            pixel_width_m=pixel_geometry.width_m,
            pixel_height_m=pixel_geometry.height_m,
        )

    @property
    def width_m(self) -> float:
        return self.width_px * self.pixel_width_m

    @property
    def height_m(self) -> float:
        return self.height_px * self.pixel_height_m

    def get_pixel_geometry(self) -> PixelGeometry:
        return PixelGeometry(
            width_m=self.pixel_width_m,
            height_m=self.pixel_height_m,
        )

    @property
    def axis_offset_x_px(self) -> float:
        """How far the beam axis, pixel ``width_px // 2``, lies from the array midpoint.

        0.5 on an even axis and 0 on an odd one, where the two coincide. The axis sits on
        the FFT bin convention's origin, the same index as a detector's DC pixel, so a
        flat-phase pupil transforms to a probe centered on it with no phase ramp.
        """
        return _axis_offset_px(self.width_px)

    @property
    def axis_offset_y_px(self) -> float:
        """See :attr:`axis_offset_x_px`; along the rows."""
        return _axis_offset_px(self.height_px)

    def get_transverse_coordinates(self) -> ProbeTransverseCoordinates:
        """Coordinates of every pixel, measured from the beam axis at pixel ``N // 2``."""
        Y, X = numpy.mgrid[: self.height_px, : self.width_px]  # noqa: N806
        x_px = X - self.width_px // 2
        y_px = Y - self.height_px // 2
        return ProbeTransverseCoordinates(
            x_m=x_px * self.pixel_width_m, y_m=y_px * self.pixel_height_m
        )

    def resolve_patch_bounds(
        self, cx: float, cy: float, *, snap_tolerance_px: float = 1.0e-9
    ) -> PatchBounds:
        """Locate a ``height_px x width_px`` patch whose beam axis falls at ``(cx, cy)``.

        The probe's axis, pixel ``N // 2`` of each axis as in
        ``get_transverse_coordinates``, is placed on the object-pixel center. Returns the
        numpy slices for the floored lower-left corner and the residual sub-pixel offset
        in ``[0, 1)`` that a Fourier shift must apply. A residual within
        *snap_tolerance_px* of a whole pixel is taken as that pixel, so round-off in the
        coordinate does not turn an aligned placement into a near-full-pixel Fourier
        shift that wraps an edge of the probe.
        """
        x_lower, dx = split_whole_pixel(
            cx - self.width_px // 2, snap_tolerance_px=snap_tolerance_px
        )
        y_lower, dy = split_whole_pixel(
            cy - self.height_px // 2, snap_tolerance_px=snap_tolerance_px
        )
        return PatchBounds(
            x_slice=slice(x_lower, x_lower + self.width_px),
            y_slice=slice(y_lower, y_lower + self.height_px),
            dx=dx,
            dy=dy,
        )

    def __str__(self) -> str:
        pixel_geometry = self.get_pixel_geometry()
        width_label = format_length(self.pixel_width_m)

        if pixel_geometry.is_square:
            pitch = f'{width_label}/px'
        else:
            pitch = f'{width_label} x {format_length(self.pixel_height_m)}/px'

        return f'{self.width_px} x {self.height_px} px @ {pitch}'


class ProbeGeometryProvider(ABC):
    """Abstract source of detector and probe geometry."""

    @property
    @abstractmethod
    def detector_distance_m(self) -> float:
        pass

    @property
    @abstractmethod
    def far_field(self) -> bool:
        """Whether the detector records the Fraunhofer diffraction pattern."""

    @property
    @abstractmethod
    def focus_object_distance_m(self) -> float:
        """Signed position of the beam focus, with the origin at the object.

        The beamline frame, +z downstream, so a focus upstream of the object -- the
        ordinary magnifying geometry -- is negative. Zero means no focusing optic.
        A probe formed by one is sampled this far past its focus, which is the same
        displacement with the opposite sign.
        """

    @property
    def defocus_distance_m(self) -> float:
        """How far past its focus the probe is sampled, the negated `focus_object_distance_m`.

        Positive downstream of the focus, where the beam diverges, and negative upstream of
        it. This is the one statement of that displacement, restated in the probe's frame;
        zero means no focusing optic.
        """
        return -self.focus_object_distance_m

    @property
    @abstractmethod
    def probe_photon_count(self) -> float:
        pass

    @property
    @abstractmethod
    def photon_wavelength_m(self) -> float:
        pass

    @property
    @abstractmethod
    def probe_power_W(self) -> float:  # noqa: N802
        pass

    @property
    @abstractmethod
    def num_probe_positions(self) -> int:
        pass

    @abstractmethod
    def get_detector_pixel_geometry(self) -> PixelGeometry:
        pass

    @abstractmethod
    def get_probe_geometry(self) -> ProbeGeometry:
        pass

    @abstractmethod
    def get_assembled_data(self) -> AssembledDiffractionData | None:
        """The diffraction data the product is bound to, or None while it is bound to none.

        Read at the point of use rather than kept, so a generator run for another
        product, or for a product rebound to other data, sees the data it has now.
        """

    @abstractmethod
    def get_diffraction_moments(self) -> DiffractionMoments | None:
        """The bound data's diffraction moments, or None while unbound or not yet computed.

        Accumulated once from the assembled patterns, so a generator needing only their
        statistics does not pass over every pattern itself.
        """

    @property
    def scattering_geometry(self) -> ScatteringGeometry:
        """The geometry a model probe is carried into the exit frame of; forward by default.

        A provider describing an off-axis product overrides this, so a probe generated
        across the incident beam can be resampled onto the exit frame the product is in.
        """
        return ScatteringGeometry()


class Probe:
    """Probe (illumination function) stored as a (modes, height, width) complex array.

    Amplitude is in photons per pixel, so ``sum(abs(array)**2)`` is the number of photons
    the probe carries in one exposure -- a count, not an intensity per unit area. An
    operation that changes the sampling therefore preserves that plain sum rather than an
    area-weighted integral: both :func:`resample_probe_ensemble`, which re-expresses a
    probe on a different pitch, and the propagators in :mod:`ptychodus.api.propagate`,
    which carry a field to another plane, leave it unchanged. Diffraction patterns are
    counted the same way, which is what makes the two comparable: a probe illuminating a
    transparent object yields patterns totalling ``sum(abs(array)**2)``.
    """

    def __init__(
        self,
        array: ComplexArrayType,
        pixel_geometry: PixelGeometry,
    ) -> None:
        if numpy.iscomplexobj(array):
            match array.ndim:
                case 2:
                    self._array = array[numpy.newaxis, :, :]
                case 3:
                    self._array = array
                case _:
                    raise ValueError('Probe must be a 2- or 3-dimensional ndarray.')

        self._pixel_geometry = pixel_geometry

        power = numpy.sum(intensity(self._array), axis=(-2, -1))
        powersum = numpy.sum(power)

        if powersum > 0.0:
            power /= powersum

        self._mode_relative_power = power.tolist()

    @property
    def nbytes(self) -> int:
        return self._array.nbytes

    def copy(self) -> Probe:
        return Probe(
            array=self._array.copy(),
            pixel_geometry=self._pixel_geometry.copy(),
        )

    def get_array(self) -> ComplexArrayType:
        return self._array

    def get_pixel_geometry(self) -> PixelGeometry:
        return self._pixel_geometry

    @property
    def dtype(self) -> numpy.dtype[numpy.complexfloating]:
        return self._array.dtype

    @property
    def width_px(self) -> int:
        return self._array.shape[-1]

    @property
    def height_px(self) -> int:
        return self._array.shape[-2]

    @property
    def num_incoherent_modes(self) -> int:
        return self._array.shape[-3]

    def get_incoherent_mode(self, number: int) -> ComplexArrayType:
        return self._array[number, :, :]

    def get_incoherent_modes_flattened(self) -> ComplexArrayType:
        return self._array.transpose((1, 0, 2)).reshape(self.height_px, -1)

    def get_incoherent_mode_relative_power(self, number: int) -> float:
        return self._mode_relative_power[number]

    def get_coherence(self) -> float:
        """The purity of the probe's state: ``sum(p**2)`` over the relative powers of its
        orthogonalized modes, one when coherent and ``1/N`` for N equally powerful modes.

        The orthogonalized powers do not depend on how a reconstruction split the state
        into modes; see :func:`compute_probe_mode_spectrum`. NaN when the probe carries no
        power.
        """
        try:
            return compute_probe_mode_spectrum(self).purity
        except ValueError:
            return float('nan')

    def get_intensity(self) -> RealArrayType:
        return numpy.sum(intensity(self._array), axis=-3)

    def get_power_spectrum(self) -> RealArrayType:
        """Incoherent-sum power spectrum ``|FFT(psi)|^2`` over the mode axis.

        No fftshift is applied: Shannon entropy is permutation-invariant, so the
        frequency ordering is irrelevant for entropy calculations.
        """
        return numpy.sum(intensity(fft2(self._array, axes=(-2, -1))), axis=-3)


def estimate_probe_entropy(probe: Probe) -> ProbeEntropyMetrics:
    """Compute normalized real-space and spectral Shannon entropy for a probe.

    Both quantities use the incoherent sum over modes: the real-space entropy is
    computed from :meth:`Probe.get_intensity` and the spectral entropy from
    :meth:`Probe.get_power_spectrum`. Each is a normalized value in ``[0, 1]``
    (see :func:`compute_shannon_entropy`).
    """
    return ProbeEntropyMetrics(
        real_space_intensity_entropy=compute_shannon_entropy(probe.get_intensity()),
        spectral_entropy=compute_shannon_entropy(probe.get_power_spectrum()),
    )


def orthogonalize_probe_modes(probe: Probe) -> Probe:
    """Re-express ``probe``'s incoherent modes as the eigenmodes of the state they describe.

    Any set of modes that mix incoherently describes one mutual coherence function, and
    so do infinitely many others: reordered, rotated into another orthogonal basis, or
    split into a different number of non-orthogonal modes. The singular value
    decomposition of the stacked modes picks the one orthogonal set sorted by
    descending power, unique up to a global phase per mode, so the result no longer
    depends on how a reconstruction happened to split the state. The total power and
    the incoherent intensity are unchanged.
    """
    array = probe.get_array()
    stacked = array.reshape(array.shape[0], -1).astype(numpy.complex128)
    _, singular_values, right = numpy.linalg.svd(stacked, full_matrices=False)
    orthogonal = (singular_values[:, numpy.newaxis] * right).reshape(array.shape)
    return Probe(orthogonal.astype(array.dtype), probe.get_pixel_geometry())


@dataclass(frozen=True)
class ProbeModeSpectrum:
    """Power spectrum of a probe's orthogonalized incoherent modes."""

    relative_power: RealArrayType
    """Fraction of the total power in each orthogonal mode, descending; sums to one."""
    purity: float
    """``sum(p**2)`` of the relative powers: one for a coherent probe, ``1/N`` for N equal modes."""
    von_neumann_entropy: float
    """``-sum(p log p)`` of the relative powers, in nats: zero for a coherent probe."""
    effective_mode_count: float
    """``exp(von_neumann_entropy)``: the number of equally powerful modes with that entropy."""


def compute_probe_mode_spectrum(probe: Probe) -> ProbeModeSpectrum:
    """Measure how ``probe``'s power divides among its orthogonalized modes.

    The powers are the squared singular values of the stacked modes, the eigenvalues of
    the density matrix they describe, so every figure here is independent of how the
    state was split into modes; see :func:`orthogonalize_probe_modes`.

    Raises:
        ValueError: If the probe carries no power.
    """
    array = probe.get_array()
    stacked = array.reshape(array.shape[0], -1).astype(numpy.complex128)
    power = numpy.square(numpy.linalg.svd(stacked, compute_uv=False))
    total_power = numpy.sum(power)

    if not total_power > 0.0:
        raise ValueError('Cannot compute a mode spectrum: the probe carries no power.')

    relative_power = power / total_power
    nonzero = relative_power[relative_power > 0.0]
    entropy = -numpy.sum(nonzero * numpy.log(nonzero))

    return ProbeModeSpectrum(
        relative_power=relative_power,
        purity=float(numpy.sum(numpy.square(relative_power))),
        von_neumann_entropy=float(entropy),
        effective_mode_count=float(numpy.exp(entropy)),
    )


def shift_probe(probe: Probe, *, shift_y_px: float, shift_x_px: float) -> Probe:
    """Translate every incoherent mode of ``probe`` by ``(shift_y_px, shift_x_px)``.

    The translation is applied as a Fourier phase ramp, matching :func:`shift_object`, so
    the complex phase survives and the shift is exact for a bandlimited wavefield at
    subpixel offsets. It is circular: content pushed past one edge reappears at the
    opposite one, which is inert for a probe whose support sits well inside the frame.
    A probe carries no world-coordinate center, so no metadata is adjusted.
    """
    if shift_y_px == 0.0 and shift_x_px == 0.0:
        return probe

    return Probe(
        array=fourier_shift_2d(probe.get_array(), dx=shift_x_px, dy=shift_y_px),
        pixel_geometry=probe.get_pixel_geometry().copy(),
    )


class ProbeEnsemble:
    """Position-dependent probe ensemble stored as a (coherent, incoherent, height, width) array.

    Supports optional OPR (orthogonal probe relaxation) weights for per-position probe
    variation. Deliberately not a sequence: without OPR weights a single probe describes
    every probe position, so there is no element count to report and no index that is out
    of range. :meth:`get_probe` names what an index means instead, and
    :attr:`num_opr_positions` answers how many positions the weights describe.
    """

    def __init__(
        self,
        array: ComplexArrayType | None,
        opr_weights: RealArrayType | None,
        pixel_geometry: PixelGeometry | None,
    ) -> None:
        if array is None:
            self._array: ComplexArrayType = numpy.zeros((1, 1, 0, 0), dtype=complex)
        elif numpy.iscomplexobj(array):
            match array.ndim:
                case 2:
                    self._array = array[numpy.newaxis, numpy.newaxis, ...]
                case 3:
                    self._array = array[numpy.newaxis, ...]
                case 4:
                    self._array = array
                case _:
                    raise ValueError('Probe must be 2-, 3-, or 4-dimensional ndarray.')
        else:
            raise TypeError('Probe must be a complex-valued ndarray')

        if opr_weights is None:
            self._opr_weights = None
        elif numpy.issubdtype(opr_weights.dtype, numpy.floating):
            if opr_weights.ndim == 2:
                num_weights_actual = opr_weights.shape[1]
                num_weights_expected = self._array.shape[0]

                if num_weights_actual == num_weights_expected:
                    self._opr_weights = opr_weights
                else:
                    raise ValueError(
                        (
                            'inconsistent number of opr weights!'
                            f' actual={num_weights_actual}'
                            f' expected={num_weights_expected}'
                        )
                    )
            else:
                raise ValueError('opr_weights must be 2-dimensional ndarray')
        else:
            raise TypeError('opr_weights must be a floating-point ndarray')

        self._pixel_geometry = pixel_geometry

    @classmethod
    def from_probe(cls, probe: Probe) -> ProbeEnsemble:
        """Wrap a single :class:`Probe` as an ensemble with no OPR basis."""
        return cls(
            array=probe.get_array(),
            opr_weights=None,
            pixel_geometry=probe.get_pixel_geometry(),
        )

    def copy(self) -> ProbeEnsemble:
        return ProbeEnsemble(
            self._array.copy(),
            None if self._opr_weights is None else self._opr_weights.copy(),
            None if self._pixel_geometry is None else self._pixel_geometry.copy(),
        )

    def get_array(self) -> ComplexArrayType:
        return self._array

    def get_opr_weights(self) -> RealArrayType:
        if self._opr_weights is None:
            raise ValueError('Missing opr_weights!')

        return self._opr_weights

    def get_opr_weights_or_none(self) -> RealArrayType | None:
        return self._opr_weights

    def get_pixel_geometry(self) -> PixelGeometry:
        if self._pixel_geometry is None:
            raise ValueError('Missing probe pixel geometry!')

        return self._pixel_geometry

    @property
    def dtype(self) -> numpy.dtype[numpy.complexfloating]:
        return self._array.dtype

    @property
    def nbytes(self) -> int:
        sz = self._array.nbytes

        if self._opr_weights is not None:
            sz += self._opr_weights.nbytes

        return sz

    @property
    def num_coherent_modes(self) -> int:
        return self._array.shape[0]

    @property
    def num_incoherent_modes(self) -> int:
        return self._array.shape[1]

    @property
    def height_px(self) -> int:
        return self._array.shape[2]

    @property
    def width_px(self) -> int:
        return self._array.shape[3]

    @property
    def axis_offset_x_px(self) -> float:
        """See :attr:`ProbeGeometry.axis_offset_x_px`; needs no pixel geometry."""
        return _axis_offset_px(self.width_px)

    @property
    def axis_offset_y_px(self) -> float:
        """See :attr:`ProbeGeometry.axis_offset_y_px`; needs no pixel geometry."""
        return _axis_offset_px(self.height_px)

    @property
    def num_opr_positions(self) -> int | None:
        """Probe positions the OPR weights describe.

        ``None`` when there are no weights, which is not zero positions but every
        position: one probe then describes the whole scan.
        """
        return None if self._opr_weights is None else self._opr_weights.shape[0]

    def iter_position_probes(
        self, positions: Sequence[ProbePosition]
    ) -> Iterator[tuple[ProbePosition, Probe]]:
        """Yield ``(probe_position, probe)`` pairs for every probe position, in order.

        Without OPR weights one probe describes the whole scan and is yielded at every
        position. With them each position takes its own weight row, and weights carrying
        more rows than the scan has positions are left unused -- a scan that is a prefix
        of the one that solved the probe still pairs row for row.

        Raises:
            ValueError: when the OPR weights describe fewer positions than the scan
                holds, which leaves later positions with no row to take. Reconcile the
                weights with an OPR weight policy before pairing them with this scan.
        """
        num_positions = len(positions)
        num_opr_positions = self.num_opr_positions

        if num_opr_positions is not None and num_opr_positions < num_positions:
            raise ValueError(
                f'Probe carries OPR weights for {num_opr_positions} probe position(s)'
                f' but the product has {num_positions}!'
            )

        for index, position in enumerate(positions):
            yield position, self.get_probe(index)

    def get_probe(self, position_index: int) -> Probe:
        """Return the probe at probe position ``position_index``.

        Without OPR weights one probe describes the whole scan and every position
        yields it. With them the index selects a weight row, which is why the valid
        range is the row count rather than anything about the scan.

        Raises:
            IndexError: when ``position_index`` is negative, or when OPR weights are
                present and it falls outside them. A position index is a non-negative
                ordinal rather than a Python sequence index, so a negative value is
                refused instead of counting from the end.
        """
        if position_index < 0:
            raise IndexError(f'Probe position index {position_index} is negative!')

        num_opr_positions = self.num_opr_positions

        if num_opr_positions is not None and position_index >= num_opr_positions:
            raise IndexError(
                f'Probe position index {position_index} is out of range for OPR weights'
                f' describing {num_opr_positions} position(s)!'
            )

        array = self._array[0, :, :, :].copy()

        if self._opr_weights is not None:
            array[0, :, :] = numpy.tensordot(
                self._opr_weights[position_index, :], self._array[:, 0, :, :], axes=1
            )

        return Probe(array, self.get_pixel_geometry())

    def get_opr_basis(self) -> ComplexArrayType:
        """Coherent modes at incoherent index 0, shape ``(num_coherent_modes, h, w)``.

        This is the basis the OPR weights mix. It is the whole stack regardless of
        whether weights are present; an ensemble without them simply never mixes it.
        """
        return self._array[:, 0, :, :]

    def compose_opr_field(self, weights: RealArrayType) -> ComplexArrayType:
        """Mix the coherent basis by ``weights`` into one complex field.

        :meth:`get_probe` composes a position's dominant incoherent mode from that
        position's weight row. Passing a row here gives the same field, and passing
        anything else gives the field that weighting would produce -- a deviation
        from the across-scan mean, for instance, which is not a stored row.
        """
        return numpy.tensordot(weights, self.get_opr_basis(), axes=1)

    def get_mean_probe(self) -> Probe:
        """Return the one probe standing for the whole scan.

        Without OPR weights that is the probe itself. With them, the dominant incoherent
        mode is the field composed at the across-scan mean weights, and the stable
        incoherent modes are kept as they are. Mixing the fields before squaring carries
        slightly less power than averaging the per-position intensities would, since
        ``|mean field|^2 <= mean |field|^2``; shot-to-shot variation is a property of the
        ensemble, not of this probe.
        """
        array = self._array[0, :, :, :].copy()

        if self._opr_weights is not None and self._opr_weights.shape[0] > 0:
            array[0, :, :] = self.compose_opr_field(self._opr_weights.mean(axis=0))

        return Probe(array, self.get_pixel_geometry())

    def get_geometry(self) -> ProbeGeometry:
        pixel_geometry = self.get_pixel_geometry()

        return ProbeGeometry(
            width_px=self.width_px,
            height_px=self.height_px,
            pixel_width_m=pixel_geometry.width_m,
            pixel_height_m=pixel_geometry.height_m,
        )

    def __repr__(self) -> str:
        return f'{self._array.dtype}{self._array.shape}'


@dataclass(frozen=True)
class OPRModeStatistics:
    """Across-scan statistics for one coherent (OPR) mode."""

    mean_weight: float
    """Mean of this mode's weight over all probe positions."""

    weight_deviation: float
    """Standard deviation of this mode's weight over all probe positions."""

    variance_fraction: float
    """Share of the across-scan variance attributed to this mode, in ``[0, 1]``.

    This is the mode's own contribution ``var(w[:, c]) * G[c, c]`` divided by the sum of
    those contributions over every mode, so the fractions sum to one. The cross terms
    between modes are left out, which makes the split exact for an orthogonal coherent
    basis and approximate otherwise; :attr:`OPRModeSeries.relative_variation` keeps them
    and so is exact either way.

    Zero throughout in the degenerate case where no mode's weight varies at all -- a
    single probe position, or a basis carrying no power -- since there is then no
    variance to apportion.
    """


@dataclass(frozen=True)
class OPRModeSeries:
    """Per-probe-position OPR diagnostics for a probe ensemble.

    Row ``i`` of every per-position array describes probe position ``i`` by row order,
    which is how a probe ensemble pairs with a sequence of probe positions; it is not
    the scan index.

    Powers are expressed the way a probe array stores them, as the sum of ``abs(psi)**2``
    over the pixels of a mode, so they are comparable with
    :attr:`ptychodus.api.product.ProductMetadata.probe_photon_count` and with each other
    but not with raw detector counts.
    """

    opr_weight: RealArrayType
    """OPR weights, shape ``(num_positions, num_coherent_modes)``."""

    primary_mode_photon_count: RealArrayType
    """Power in the OPR-composed incoherent mode 0, shape ``(num_positions,)``."""

    deviation_photon_count: RealArrayType
    """Power in the difference between that mode and its across-scan mean, shape
    ``(num_positions,)``. This isolates what OPR models: it is zero at every position of
    an ensemble whose weight rows are all equal."""

    secondary_mode_photon_count: float
    """Power in incoherent modes 1 and above.

    A probe ensemble composes only incoherent mode 0 from the coherent basis, so the
    remaining modes are the same at every probe position and their power is one number
    rather than a series.
    """

    mode_statistics: Sequence[OPRModeStatistics]
    """One entry per coherent mode, in mode order."""

    effective_mode_count: int
    """Coherent modes needed to account for the requested share of the across-scan
    variance, counting from the largest contributor down.

    The answer to how many coherent modes a reconstruction actually needs. Zero in the
    degenerate case where the variance is exactly zero; an ensemble whose weight rows
    agree only to roundoff reports one, alongside a :attr:`relative_variation` that
    rounds to nothing.
    """

    @property
    def num_positions(self) -> int:
        return self.opr_weight.shape[0]

    @property
    def num_coherent_modes(self) -> int:
        return self.opr_weight.shape[1]

    @property
    def total_photon_count(self) -> RealArrayType:
        """Whole-probe power per position: the composed mode plus the fixed remainder.

        This differs from :attr:`primary_mode_photon_count` by a constant, so the two
        curves have the same shape and the constant is the power the unvarying modes
        carry.
        """
        return self.primary_mode_photon_count + self.secondary_mode_photon_count

    @property
    def relative_variation(self) -> float:
        """Mean deviation power as a fraction of mean composed-mode power.

        The single number answering whether the OPR basis is doing anything: ``0.0`` for
        an ensemble that does not vary across the scan, and growing with the share of the
        illumination that the weights move around. Unlike the per-mode
        :attr:`OPRModeStatistics.variance_fraction` split, this keeps the cross terms
        between modes and so is exact for a non-orthogonal basis too.

        Returns ``0.0`` when the probe carries no power.
        """
        if self.primary_mode_photon_count.size == 0:
            return 0.0

        mean_primary = self.primary_mode_photon_count.mean()

        if mean_primary <= 0.0:
            return 0.0

        return float(self.deviation_photon_count.mean() / mean_primary)

    def get_mean_weight(self) -> RealArrayType:
        """Across-scan mean of each coherent mode's weight, shape ``(num_modes,)``."""
        return numpy.array([stat.mean_weight for stat in self.mode_statistics])

    def save_npz(self, file_path: Path) -> None:
        numpy.savez_compressed(
            file_path,
            allow_pickle=False,
            opr_weight=self.opr_weight,
            primary_mode_photon_count=self.primary_mode_photon_count,
            deviation_photon_count=self.deviation_photon_count,
            total_photon_count=self.total_photon_count,
            secondary_mode_photon_count=self.secondary_mode_photon_count,
            mean_weight=self.get_mean_weight(),
            weight_deviation=numpy.array([stat.weight_deviation for stat in self.mode_statistics]),
            variance_fraction=numpy.array(
                [stat.variance_fraction for stat in self.mode_statistics]
            ),
            effective_mode_count=self.effective_mode_count,
            relative_variation=self.relative_variation,
        )


def _evaluate_weight_quadratic_form(weight: RealArrayType, gram: RealArrayType) -> RealArrayType:
    """Row-wise ``w G w`` over a Hermitian Gram matrix's real part, floored at zero.

    Algebraically each row evaluates a sum of squared magnitudes and so cannot be
    negative, but routing it through the Gram matrix subtracts large terms: a weight row
    that nearly annihilates the basis can land a hair below zero by roundoff. A power
    must not be negative, so the floor applies unconditionally rather than at a
    caller-chosen tolerance.
    """
    value = numpy.einsum('nc,cd,nd->n', weight, gram, weight)
    return numpy.maximum(value, 0.0)


def compute_opr_mode_series(
    probes: ProbeEnsemble, *, variance_fraction_threshold: float = 0.95
) -> OPRModeSeries:
    """Reduce an OPR probe ensemble to per-position diagnostics.

    A probe ensemble composes incoherent mode 0 at probe position ``i`` as
    ``sum_c w[i, c] * A[c, 0]`` over the coherent basis ``A`` and leaves every other
    incoherent mode alone. Each quantity reported here is therefore a quadratic form in
    the weight row against the Hermitian Gram matrix ``G[c, d] = sum_pixels A[c, 0] *
    conj(A[d, 0])``, and no per-position probe is ever built: cost scales as
    ``num_coherent_modes**2`` in both the pixel count and the position count, where
    materializing the ensemble would scale in the pixel count per position.

    Only the real part of the Gram matrix contributes. The weights are real, so the
    product ``w[i, c] * w[i, d]`` is symmetric in its two indices while the Gram matrix's
    anti-Hermitian part is antisymmetric, and that contraction vanishes exactly. The Gram
    matrix is accumulated in double precision whatever the probe's own dtype, since a
    single-precision probe would otherwise sum one term per pixel in single precision.

    An ensemble with no OPR weights names a single probe position whose composed mode is
    the basis's first mode, which is the weight row this reports for it.

    Args:
        probes: Probe ensemble to measure, with or without an OPR basis.
        variance_fraction_threshold: Share of the across-scan variance that
            :attr:`OPRModeSeries.effective_mode_count` must reach. Lowering it reports
            fewer modes as sufficient; raising it toward one reports more.

    Raises:
        ValueError: If ``variance_fraction_threshold`` is outside ``(0, 1]``.
    """
    if not 0.0 < variance_fraction_threshold <= 1.0:
        raise ValueError(
            f'Variance fraction threshold must be in (0, 1]; got {variance_fraction_threshold}!'
        )

    array = probes.get_array()
    num_coherent_modes = probes.num_coherent_modes
    weights = probes.get_opr_weights_or_none()

    if weights is None:
        # With no weights the composed mode is the basis's first mode unchanged, which
        # is what a single row of unit weight on that mode reproduces.
        opr_weight = numpy.eye(1, num_coherent_modes)
    else:
        opr_weight = numpy.asarray(weights, dtype=numpy.float64)

    basis = array[:, 0, :, :].reshape(num_coherent_modes, -1).astype(numpy.complex128)
    gram: RealArrayType = (basis @ basis.conj().T).real

    mean_weight = (
        opr_weight.mean(axis=0) if opr_weight.size > 0 else numpy.zeros(num_coherent_modes)
    )
    primary_mode_photon_count = _evaluate_weight_quadratic_form(opr_weight, gram)
    deviation_photon_count = _evaluate_weight_quadratic_form(opr_weight - mean_weight, gram)

    secondary_mode_photon_count = float(
        numpy.sum(numpy.square(numpy.absolute(array[0, 1:, :, :])), dtype=numpy.float64)
    )

    weight_deviation = (
        opr_weight.std(axis=0) if opr_weight.size > 0 else numpy.zeros(num_coherent_modes)
    )
    mode_contribution = numpy.square(weight_deviation) * numpy.diagonal(gram)
    total_contribution = mode_contribution.sum()

    if total_contribution > 0.0:
        variance_fraction = mode_contribution / total_contribution
        # Count the largest contributors first: the question the count answers is how
        # many modes are worth keeping, not where they sit in the basis.
        ranked = numpy.sort(variance_fraction)[::-1]
        cumulative = numpy.cumsum(ranked)
        reached = numpy.flatnonzero(cumulative >= variance_fraction_threshold)
        effective_mode_count = int(reached[0]) + 1 if reached.size > 0 else int(num_coherent_modes)
    else:
        variance_fraction = numpy.zeros(num_coherent_modes)
        effective_mode_count = 0

    return OPRModeSeries(
        opr_weight=opr_weight,
        primary_mode_photon_count=primary_mode_photon_count,
        deviation_photon_count=deviation_photon_count,
        secondary_mode_photon_count=secondary_mode_photon_count,
        mode_statistics=tuple(
            OPRModeStatistics(
                mean_weight=float(mean_weight[mode]),
                weight_deviation=float(weight_deviation[mode]),
                variance_fraction=float(variance_fraction[mode]),
            )
            for mode in range(num_coherent_modes)
        ),
        effective_mode_count=effective_mode_count,
    )


def _centered_grid_indexes(
    source_pixel_m: float, source_px: int, target_pixel_m: float, target_px: int
) -> RealArrayType:
    """Fractional source indexes sampled by each target pixel of a grid sharing its axis.

    A probe grid's beam axis sits at index ``N // 2``, so the two grids share an axis and
    differ only in pitch and extent.
    """
    offsets_px = numpy.arange(target_px) - target_px // 2
    return offsets_px * (target_pixel_m / source_pixel_m) + source_px // 2


def resample_probe_ensemble(
    probes: ProbeEnsemble,
    target_geometry: ProbeGeometry,
    *,
    rel_tol: float = 1.0e-9,
    interpolation_order: int = 3,
) -> ProbeEnsemble:
    """Re-express ``probes`` on ``target_geometry``, preserving the integrated power.

    A probe saved by a previous run samples the illumination at that run's pixel size,
    which the photon energy and the detector distance fix. Reusing it against a different
    geometry without resampling starts the reconstruction from an illumination of the
    wrong physical size. This compares the two pitches and, when they disagree,
    interpolates every coherent and incoherent mode onto the target grid.

    A probe carries no world center, so both grids are centered on their own arrays and
    the resampling separates into one pass per axis
    (:func:`ptychodus.api.interpolate.resample_complex_on_grid`). The interpolant is a
    B-spline on the real and imaginary parts, linear in the field, so every mode is
    resampled consistently with its OPR weights and the result does not depend on the
    probe's arbitrary global phase. Content beyond the
    source is zero: outside the frame there is no illumination, which is the answer, not
    a filler. That is what distinguishes this from an object, where the same fill would
    assert an opaque border.

    Amplitudes scale by ``sqrt(target pixel area / source pixel area)`` so that
    ``sum(abs(P)**2)`` -- the photon count the probe carries -- comes through unchanged
    while the field it represents stays the same physical illumination.

    Returns ``probes`` itself when there is nothing to do: no pixel geometry to compare
    against, an axis too short to interpolate along, or pitches agreeing within
    ``rel_tol``. Returning the input itself keeps this a true no-op for callers that
    rebuild on every settings notification, which the interpolator by itself is not.

    Args:
        probes: Probe ensemble to re-express, typically an initial guess read from a file.
        target_geometry: Grid implied by the run's detector and illumination geometry.
        rel_tol: Largest relative pitch difference that still names the same sampling.
        interpolation_order: Spline order of the resampling. Lowering it is faster and
            blurs the probe's fringes.
    """
    try:
        pixel_geometry = probes.get_pixel_geometry()
    except ValueError:
        logger.debug('Probe records no pixel size; taking it to be at the run sampling.')
        return probes

    width_agrees = math.isclose(
        pixel_geometry.width_m, target_geometry.pixel_width_m, rel_tol=rel_tol
    )
    height_agrees = math.isclose(
        pixel_geometry.height_m, target_geometry.pixel_height_m, rel_tol=rel_tol
    )

    if width_agrees and height_agrees:
        return probes

    if probes.width_px < 2 or probes.height_px < 2:
        logger.warning(
            f'Probe is {probes.width_px} x {probes.height_px} px and cannot be resampled to '
            'the run sampling; leaving it at its own pixel size.'
        )
        return probes

    logger.info(
        'Probe pixel size is %s x %s and the run samples at %s x %s; resampling from '
        '%d x %d to %d x %d px.',
        format_length(pixel_geometry.width_m),
        format_length(pixel_geometry.height_m),
        format_length(target_geometry.pixel_width_m),
        format_length(target_geometry.pixel_height_m),
        probes.width_px,
        probes.height_px,
        target_geometry.width_px,
        target_geometry.height_px,
    )

    columns = _centered_grid_indexes(
        pixel_geometry.width_m,
        probes.width_px,
        target_geometry.pixel_width_m,
        target_geometry.width_px,
    )
    rows = _centered_grid_indexes(
        pixel_geometry.height_m,
        probes.height_px,
        target_geometry.pixel_height_m,
        target_geometry.height_px,
    )

    resampled = resample_complex_on_grid(
        probes.get_array(), rows, columns, order=interpolation_order
    )

    source_area_m2 = pixel_geometry.width_m * pixel_geometry.height_m
    target_area_m2 = target_geometry.pixel_width_m * target_geometry.pixel_height_m

    return ProbeEnsemble(
        array=resampled * numpy.sqrt(target_area_m2 / source_area_m2),
        opr_weights=probes.get_opr_weights_or_none(),
        pixel_geometry=target_geometry.get_pixel_geometry(),
    )


class OPRWeightPolicy(Enum):
    """How a loaded probe's OPR weights are reconciled with the current probe positions."""

    KEEP = auto()
    """Use the weights unchanged, and reject a probe sized for a different scan."""

    AVERAGE = auto()
    """Give every probe position the mean of the loaded weight rows.

    The coherent-mode basis survives and every position starts from the ensemble average
    of the scan that solved it, so the reconstruction refines per-position variation from
    a neutral start rather than from another scan's.
    """

    REINITIALIZE = auto()
    """Start the weights over: unit weight on the primary mode, noise on the rest.

    This is the state a fresh OPR run begins from. The loaded coherent modes are kept as
    a basis while the weights carry nothing from the scan that solved them.
    """

    COLLAPSE = auto()
    """Combine the coherent modes under the mean weight row into a single coherent mode.

    The result is the ensemble-average illumination the reconstruction solved for,
    expressed without an OPR basis.
    """

    DISCARD = auto()
    """Keep coherent mode 0 and drop the remaining modes along with the weights."""


def _pixel_geometry_or_none(probes: ProbeEnsemble) -> PixelGeometry | None:
    """Pixel geometry of ``probes``, or ``None`` when it records none."""
    try:
        return probes.get_pixel_geometry()
    except ValueError:
        return None


def conform_opr_weights(
    rng: numpy.random.Generator,
    probes: ProbeEnsemble,
    num_positions: int,
    policy: OPRWeightPolicy,
    *,
    small_value: float = 1.0e-6,
) -> ProbeEnsemble:
    """Re-express ``probes`` so its OPR weights describe ``num_positions`` probe positions.

    OPR weights carry one row per probe position, so a probe solved on one scan cannot
    be the initial guess for a reconstruction of another without a decision about what those rows mean
    there. ``policy`` names that decision; see :class:`OPRWeightPolicy`.

    The transform is unconditional: a probe whose weights already have ``num_positions``
    rows is still averaged, reinitialized or collapsed when asked. A caller that only
    wants to resolve a disagreement compares the row count itself and skips the call.

    A probe with no OPR weights and a single coherent mode names no basis to act on and
    is returned unchanged under every policy. With no weights but several coherent modes,
    :attr:`OPRWeightPolicy.COLLAPSE` has no mean row to weight by and reduces to
    :attr:`OPRWeightPolicy.DISCARD`, while :attr:`OPRWeightPolicy.REINITIALIZE` builds the
    weights the modes lack.

    :attr:`OPRWeightPolicy.COLLAPSE` applies the mean row across every incoherent mode,
    where :meth:`ProbeEnsemble.get_probe` only ever rewrites incoherent mode 0 from the
    coherent basis.

    Args:
        rng: Random generator for :attr:`OPRWeightPolicy.REINITIALIZE`; unused otherwise.
        probes: Probe ensemble to re-express, typically an initial guess read from a file.
        num_positions: Number of probe positions the result must describe.
        policy: How the loaded weights carry over.
        small_value: Scale of the Gaussian noise :attr:`OPRWeightPolicy.REINITIALIZE` puts
            on the non-primary modes. Larger values let the reconstruction move off the
            primary mode sooner, at the cost of starting further from the probe the modes
            were solved for.

    Raises:
        ValueError: If ``num_positions`` is not positive, or if ``policy`` is
            :attr:`OPRWeightPolicy.KEEP` and the weights describe a different number of
            probe positions.
    """
    if num_positions < 1:
        raise ValueError(f'Number of probe positions must be positive; got {num_positions}!')

    array = probes.get_array()
    weights = probes.get_opr_weights_or_none()
    num_cmodes = probes.num_coherent_modes
    pixel_geometry = _pixel_geometry_or_none(probes)

    if weights is None and num_cmodes < 2:
        # Nothing here names an OPR basis, so there is nothing to reconcile.
        return probes

    match policy:
        case OPRWeightPolicy.KEEP:
            if weights is not None and weights.shape[0] != num_positions:
                raise ValueError(
                    'OPR weights describe a different scan!'
                    f' weight rows={weights.shape[0]}'
                    f' probe positions={num_positions}'
                )

            return probes
        case OPRWeightPolicy.AVERAGE if weights is not None:
            mean_row = weights.mean(axis=0)
            return ProbeEnsemble(
                array=array,
                opr_weights=numpy.broadcast_to(mean_row, (num_positions, num_cmodes)).copy(),
                pixel_geometry=pixel_geometry,
            )
        case OPRWeightPolicy.AVERAGE:
            # Several coherent modes, but no weight rows to average over.
            return probes
        case OPRWeightPolicy.REINITIALIZE:
            reinitialized = small_value * rng.normal(size=(num_positions, num_cmodes))
            reinitialized[:, 0] = 1.0
            return ProbeEnsemble(
                array=array,
                opr_weights=reinitialized,
                pixel_geometry=pixel_geometry,
            )
        case OPRWeightPolicy.COLLAPSE if weights is not None:
            mean_row = weights.mean(axis=0)
            return ProbeEnsemble(
                array=numpy.tensordot(mean_row, array, axes=1).astype(array.dtype),
                opr_weights=None,
                pixel_geometry=pixel_geometry,
            )
        case _:
            # DISCARD, and COLLAPSE with no mean row to weight by. Copying rather than
            # slicing keeps the discarded modes from staying resident behind a view of
            # the original buffer.
            return ProbeEnsemble(
                array=array[:1].copy(),
                opr_weights=None,
                pixel_geometry=pixel_geometry,
            )


class ProbeFileReader(FileReader[ProbeEnsemble]):
    """Plugin interface for reading probe sequences."""


class ProbeFileWriter(FileWriter[ProbeEnsemble]):
    """Plugin interface for writing probe sequences."""
