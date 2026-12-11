"""Measurements of a probe: entropy, contrast, size, extent and focus curves."""

from __future__ import annotations
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum, auto
import logging
import math
from typing import cast

import numpy

from .constants import PI
from .geometry import PixelGeometry
from .moments import compute_intensity_moments
from .preprocess.diffraction import inpaint_bad_pixels
from .preprocess.noise import subtract_noise_floor
from .probe import Probe, ProbeGeometry
from .propagate import PropagatedWavefield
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

    def compute_defocus_magnitude_m(self, beam_sigma_m: float) -> float:
        """The defocus magnitude at which :attr:`beam_sigma_m` reaches *beam_sigma_m*.

        The isotropic beam width squared is the mean over the principal axes of ``sigma_0**2
        + (lambda * z * sigma_q)**2``, so ``z**2 = (sigma**2 - mean(sigma_0**2)) / (lambda**2
        * mean(sigma_q**2))``. It does not depend on :attr:`defocus_distance_m`. Zero where
        the transform-limited waist already reaches *beam_sigma_m*.
        """
        spreads_per_m = (self.spread_major_per_m, self.spread_minor_per_m)
        waist_variance_m2 = sum(self._waist_sigma_m(q) ** 2 for q in spreads_per_m) / 2.0
        spread_variance_per_m2 = sum(q**2 for q in spreads_per_m) / 2.0
        excess_m2 = beam_sigma_m**2 - waist_variance_m2

        if excess_m2 <= 0.0:
            return 0.0

        return math.sqrt(excess_m2 / spread_variance_per_m2) / self.photon_wavelength_m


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
