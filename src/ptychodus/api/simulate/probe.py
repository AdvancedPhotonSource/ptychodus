"""Probe generation functions: geometric apertures, zone plates, KB mirrors, Zernike modes, Hermite-Gauss modes, and OPR ensembles.

Also home to :class:`ProbeGenerator`, the interface a probe generator is offered through. It
sits beside the functions because it is how they are reached: a generator states what it
accepts and turns one set of those values into a probe, and the functions below are what
it turns them with.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Sequence
from enum import IntEnum, auto
import logging
import math

import numpy
import numpy.polynomial.legendre
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..constants import PI, TWO_PI, TWO_PI_J
from ..typing import ComplexArrayType, RealArrayType
from ..geometry import HermiteMode, ImageExtent, LegendreMode, PixelGeometry, ZernikeMode
from ..moments import compute_intensity_moments
from ..probe import (
    Probe,
    ProbeEnsemble,
    ProbeGeometry,
    ProbeGeometryProvider,
    ProbeTransverseCoordinates,
    fit_probe_ensemble,
)
from ..propagate import (
    AngularSpectrumPropagator,
    ExitWavePropagation,
    FresnelTransformPropagator,
    PropagatorParameters,
    compute_far_field_pixel_geometry,
    intensity,
)
from ..assemble import DetectorCorrections
from ..diffraction import BadPixels, DetectorBackground, DiffractionPattern, FlatField
from ..preprocess.diffraction import inpaint_bad_pixels
from ..preprocess.noise import subtract_noise_floor


logger = logging.getLogger(__name__)


class ProbeGenerator(ABC):
    """A probe generator, and the options it accepts.

    Stateless and configured per call: a generator holds no settings of its own, so it
    costs nothing to construct and two callers can drive the same one with different
    values at the same time. It does not name itself either; the name a person selects
    it by is the one it was registered under.

    A generator is a complete description of one kind of probe and knows nothing about
    where its option values come from. Its options may state what a field *is* -- its
    unit, its bounds, the measured quantity it corresponds to -- but never where a value
    for it is found.

    The defocus is the provider's, never an option: every generator produces its probe
    at :attr:`~ptychodus.api.probe.ProbeGeometryProvider.defocus_distance_m`, in the frame
    :func:`to_reconstruction_frame` describes for the provider's regime.

    What it returns is raw: a single incoherent mode, at whatever intensity the model
    produces. Expanding modes and normalizing the photon count are separate concerns
    from describing an illumination, and a generator that applied either would be
    applying it twice.
    """

    @abstractmethod
    def get_default_options(self) -> BaseModel:
        """Return this generator's options, populated with their defaults.

        A description, not live state: plain pydantic carrying values, types, ranges,
        enums and the words to put beside each field. A caller edits a copy and passes
        it back as ``options``, and its type is what an incoming ``options`` is
        validated against.

        An instance rather than the class, because a field declared with a
        ``default_factory`` reports its class-level default as undefined. Only an
        instance carries the value such a field actually starts at.
        """

    @abstractmethod
    def generate(self, options: BaseModel, geometry_provider: ProbeGeometryProvider) -> Probe:
        """Return the probe *options* describe, sampled on the provider's probe grid.

        Raises:
            GeometryNotDefinedError: while something the probe depends on is not yet
                available, which a caller should treat as "not yet" rather than as a
                failure.
        """

    @property
    def reads_diffraction_data(self) -> bool:
        """Whether :meth:`generate` reads the diffraction data, not only the geometry.

        Such a probe goes stale when the data changes under an unchanged detector
        geometry, which the geometry alone does not announce.
        """
        return False


def rescale_probe_intensity(probe: Probe, new_intensity: float) -> Probe:
    """Return a copy of *probe* rescaled so its total intensity equals *new_intensity*."""
    array = probe.get_array()
    old_intensity = numpy.sum(intensity(array))

    if new_intensity <= 0:
        logger.warning('Refusing to rescale probe to zero intensity!')
    elif numpy.isnan(old_intensity):
        logger.warning('Cannot rescale probe with NaN values!')
    elif old_intensity <= 0:
        logger.warning('Cannot rescale probe with zero intensity!')
    else:
        return Probe(
            array=array * numpy.sqrt(new_intensity / old_intensity),
            pixel_geometry=probe.get_pixel_geometry(),
        )

    return probe


def propagate_probe(
    probe: Probe,
    *,
    photon_wavelength_m: float,
    propagation_distance_m: float,
) -> Probe:
    """Propagate every incoherent mode of a probe by *propagation_distance_m*.

    Uses the angular-spectrum method, which is exact for all Fresnel numbers. The
    propagator acts on the last two axes, so the mode axis rides through untouched and
    every mode sees the same transfer function.
    """
    pixel_geometry = probe.get_pixel_geometry()
    propagator_parameters = PropagatorParameters(
        wavelength_m=photon_wavelength_m,
        width_px=probe.width_px,
        height_px=probe.height_px,
        pixel_width_m=pixel_geometry.width_m,
        pixel_height_m=pixel_geometry.height_m,
        propagation_distance_m=propagation_distance_m,
    )
    propagator = AngularSpectrumPropagator(propagator_parameters)
    return Probe(
        array=propagator.propagate(probe.get_array()),
        pixel_geometry=pixel_geometry,
    )


def apply_defocus_phase(
    probe: Probe,
    *,
    photon_wavelength_m: float,
    defocus_distance_m: float,
    significant_amplitude_ratio: float = 1.0e-2,
    min_fresnel_number: float = 1.0,
) -> Probe:
    """Give every incoherent mode the curvature of a beam sampled past its focus.

    The propagators here use ``exp(+ikz)``, so a probe sampled a signed distance *z*
    past its focus carries ``exp(+i pi (x^2 + y^2) / (lambda z))``: *z* > 0 lies
    downstream of the focus and the wave diverges, *z* < 0 lies upstream and it
    converges. ``x`` and ``y`` are measured in meters from the beam axis, pixel
    ``N // 2`` (:meth:`ProbeGeometry.get_transverse_coordinates`), the center every
    generator uses, so the curvature adds no tilt; each axis keeps its own pixel size. The factor is a pure phase, so the power is unchanged,
    and *z* = 0 returns *probe* itself.

    Two sampling checks run over the pixels whose combined amplitude is at least
    *significant_amplitude_ratio* times the peak; lowering it lets a fainter tail
    count. A warning is logged for each axis on which the local frequency
    ``|x| / (lambda |z|)`` exceeds the Nyquist limit ``1 / (2 dx)``, where the phase
    aliases. Another is logged when the Fresnel number ``R^2 / (lambda |z|)`` of that
    region falls below *min_fresnel_number*: a hard-edged aperture with curvature is a
    geometric-optics model, which holds only at a large Fresnel number.
    """
    if defocus_distance_m == 0.0:
        return probe

    coords = _probe_geometry(probe).get_transverse_coordinates()
    phase = _defocus_phase_rad(
        coords, photon_wavelength_m=photon_wavelength_m, defocus_distance_m=defocus_distance_m
    )
    array = probe.get_array()
    pixel_geometry = probe.get_pixel_geometry()

    _warn_about_defocus_sampling(
        numpy.sqrt(numpy.sum(intensity(array), axis=-3)),
        coords,
        pixel_geometry,
        wavelength_defocus_m2=photon_wavelength_m * abs(defocus_distance_m),
        significant_amplitude_ratio=significant_amplitude_ratio,
        min_fresnel_number=min_fresnel_number,
    )

    return Probe(array=array * numpy.exp(1j * phase), pixel_geometry=pixel_geometry)


def remove_defocus_phase(
    probe: Probe,
    *,
    photon_wavelength_m: float,
    defocus_distance_m: float,
) -> Probe:
    """Divide the curvature of a beam sampled past its focus out of every incoherent mode.

    The exact inverse of :func:`apply_defocus_phase`, about the same axis. It turns a
    field sampled *defocus_distance_m* past an ideal focus into its Fresnel-scaled
    equivalent: the field the equivalent parallel-beam geometry of a cone beam
    propagates. The sampling checks are not run, since they judge a curvature being
    applied, not one that cancels a curvature already present. Zero defocus returns
    *probe* itself.
    """
    if defocus_distance_m == 0.0:
        return probe

    phase = _defocus_phase_rad(
        _probe_geometry(probe).get_transverse_coordinates(),
        photon_wavelength_m=photon_wavelength_m,
        defocus_distance_m=defocus_distance_m,
    )
    return Probe(
        array=probe.get_array() * numpy.exp(-1j * phase),
        pixel_geometry=probe.get_pixel_geometry(),
    )


def to_reconstruction_frame(
    probe: Probe,
    *,
    exit_wave_propagation: ExitWavePropagation,
    photon_wavelength_m: float,
    defocus_distance_m: float,
) -> Probe:
    """Return a physical probe in the frame a reconstruction under this propagation uses.

    Fraunhofer and the Fresnel transform reconstruct the probe as the optic forms it,
    curvature and all. The angular spectrum reconstructs in the equivalent parallel-beam
    geometry of the cone beam, whose magnification already accounts for the spherical
    wave of the focus, so :func:`remove_defocus_phase` divides it out.
    """
    if not exit_wave_propagation.is_near_field:
        return probe

    return remove_defocus_phase(
        probe, photon_wavelength_m=photon_wavelength_m, defocus_distance_m=defocus_distance_m
    )


def _defocus_phase_rad(
    coords: ProbeTransverseCoordinates, *, photon_wavelength_m: float, defocus_distance_m: float
) -> RealArrayType:
    """The phase ``pi (x^2 + y^2) / (lambda z)`` of a beam sampled *z* past its focus."""
    phase = PI * (numpy.square(coords.x_m) + numpy.square(coords.y_m))
    return phase / (photon_wavelength_m * defocus_distance_m)


def _warn_about_defocus_sampling(
    amplitude: RealArrayType,
    coords: ProbeTransverseCoordinates,
    pixel_geometry: PixelGeometry,
    *,
    wavelength_defocus_m2: float,
    significant_amplitude_ratio: float,
    min_fresnel_number: float,
) -> None:
    """Warn when a defocus phase aliases, or when its region is too small to curve."""
    peak_amplitude = amplitude.max()

    if not peak_amplitude > 0.0:
        return

    is_significant = amplitude >= significant_amplitude_ratio * peak_amplitude

    for axis, position_m, pixel_size_m in (
        ('x', coords.x_m, pixel_geometry.width_m),
        ('y', coords.y_m, pixel_geometry.height_m),
    ):
        local_frequency_per_m = numpy.abs(position_m[is_significant]).max() / wavelength_defocus_m2
        nyquist_frequency_per_m = 0.5 / pixel_size_m

        if local_frequency_per_m > nyquist_frequency_per_m:
            logger.warning(
                'Defocus phase is aliased along %s: its local frequency reaches %g/m, '
                'beyond the %g/m Nyquist limit. Use a finer probe pixel size or a larger '
                'defocus distance.',
                axis,
                local_frequency_per_m,
                nyquist_frequency_per_m,
            )

    radius_m = coords.position_r_m[is_significant].max()
    fresnel_number = radius_m**2 / wavelength_defocus_m2

    if fresnel_number < min_fresnel_number:
        logger.warning(
            'Defocused probe has Fresnel number %.3g, below %.3g; a curved aperture is a '
            'geometric-optics model and diffraction dominates here.',
            fresnel_number,
            min_fresnel_number,
        )


def _cell_center_offsets(num_subsamples_per_axis: int) -> Iterator[tuple[float, float]]:
    """The centers of a pixel's n x n stratified cells, in pixels from the pixel's center.

    Symmetric about the pixel's center, so a box filter built on them keeps a probe
    centered on its axis; the centers rather than jittered points, so it is deterministic.

    Raises:
        ValueError: if *num_subsamples_per_axis* is less than one.
    """
    if num_subsamples_per_axis < 1:
        raise ValueError('num_subsamples_per_axis must be at least one!')

    offsets = [(k + 0.5) / num_subsamples_per_axis - 0.5 for k in range(num_subsamples_per_axis)]

    for dy in offsets:
        for dx in offsets:
            yield dx, dy


def _annulus_coverage(
    x_m: RealArrayType,
    y_m: RealArrayType,
    *,
    outer_radius_m: float,
    inner_radius_m: float = 0.0,
    pixel_width_m: float,
    pixel_height_m: float,
    num_subsamples_per_axis: int,
) -> RealArrayType:
    """The fraction of each pixel's cell centers with ``inner_radius_m <= r <= outer_radius_m``.

    A box filter of the annulus, measured on :func:`_cell_center_offsets` about each
    pixel center ``(x_m, y_m)``; a disk leaves *inner_radius_m* zero.
    """
    count = numpy.zeros(numpy.shape(x_m))

    for dx, dy in _cell_center_offsets(num_subsamples_per_axis):
        r_m = numpy.hypot(x_m + dx * pixel_width_m, y_m + dy * pixel_height_m)
        count += (inner_radius_m <= r_m) & (r_m <= outer_radius_m)

    return count / num_subsamples_per_axis**2


def _interval_coverage(
    position_m: RealArrayType, *, half_width_m: float, pixel_size_m: float
) -> RealArrayType:
    """The fraction of each pixel, centered at *position_m*, inside ``[-half_width_m, half_width_m]``.

    The exact box filter of a straight-edged aperture along one axis.
    """
    half_pixel_m = 0.5 * pixel_size_m
    overlap_m = numpy.minimum(position_m + half_pixel_m, half_width_m) - numpy.maximum(
        position_m - half_pixel_m, -half_width_m
    )
    return numpy.clip(overlap_m / pixel_size_m, 0.0, 1.0)


def generate_disk_probe(
    geometry: ProbeGeometry,
    *,
    radius_m: float,
    num_subsamples_per_axis: int = 4,
) -> Probe:
    """Generate a circular aperture probe with the given radius.

    Box-filtered: an edge pixel transmits the fraction of its
    ``num_subsamples_per_axis**2`` cell centers inside the closed disk, so a hard edge
    rings less and a change of radius moves the edge one cell at a time.
    """
    coords = geometry.get_transverse_coordinates()
    coverage = _annulus_coverage(
        coords.x_m,
        coords.y_m,
        outer_radius_m=radius_m,
        pixel_width_m=geometry.pixel_width_m,
        pixel_height_m=geometry.pixel_height_m,
        num_subsamples_per_axis=num_subsamples_per_axis,
    )
    return Probe(array=coverage + 0j, pixel_geometry=geometry.get_pixel_geometry())


def generate_rectangular_probe(
    geometry: ProbeGeometry,
    *,
    width_m: float,
    height_m: float,
) -> Probe:
    """Generate a rectangular aperture probe with the given physical dimensions.

    Exactly box-filtered: each pixel transmits the fraction of its area inside the
    rectangle, so its edges move continuously with its size.
    """
    coords = geometry.get_transverse_coordinates()
    coverage = _interval_coverage(
        coords.x_m, half_width_m=0.5 * width_m, pixel_size_m=geometry.pixel_width_m
    ) * _interval_coverage(
        coords.y_m, half_width_m=0.5 * height_m, pixel_size_m=geometry.pixel_height_m
    )
    return Probe(array=coverage + 0j, pixel_geometry=geometry.get_pixel_geometry())


def generate_super_gaussian_probe(
    geometry: ProbeGeometry,
    *,
    annular_radius_m: float,
    fwhm_m: float,
    order_parameter: float,
) -> Probe:
    """Generate a super-Gaussian (possibly annular) probe with tunable ring radius and order."""
    coords = geometry.get_transverse_coordinates()
    z = (coords.position_r_m - annular_radius_m) / fwhm_m
    zp = numpy.power(2 * z, 2 * order_parameter)
    return Probe(
        array=numpy.exp(-numpy.log(2) * zp) + 0j,
        pixel_geometry=geometry.get_pixel_geometry(),
    )


def generate_average_pattern_probe(
    geometry: ProbeGeometry,
    mean_pattern: DiffractionPattern | RealArrayType,
    *,
    bad_pixels: BadPixels,
    photon_wavelength_m: float,
    detector_distance_m: float,
    detector_pixel_geometry: PixelGeometry | None = None,
    exit_wave_propagation: ExitWavePropagation = ExitWavePropagation.FRAUNHOFER,
    background: DetectorBackground | None = None,
    flat_field: FlatField | None = None,
    defocus_distance_m: float = 0.0,
    bright_field_mad_threshold: float | None = None,
    rtol: float = 1.0e-3,
) -> Probe:
    """Back-propagate the square root of a mean diffraction pattern to estimate the probe.

    Fraunhofer and Fresnel-transform propagation take the square root as the probe's
    angular spectrum with a flat phase, so its inverse Fourier transform -- unitary,
    preserving the photon count -- is the beam at its waist, on the grid *geometry*
    describes: one detector pixel is one frequency step ``1 / (N * dx)`` of it. The
    phases the Fresnel transform adds, ``pi * x**2 / (lambda * z)`` across the object and
    ``pi * u**2 / (lambda * z)`` across the detector, belong to the propagator rather than
    the probe, and the intensity does not record them, so they are not undone; doing so
    would carry the waist the whole detector distance out of focus. The detector pitch is
    therefore not needed. Given one, the pitch the patterns imply, ``lambda * |z| / (N *
    dx_det)``, must match what *geometry* declares for the returned Probe to be
    self-consistent, so it is checked against *rtol*.

    Angular-spectrum propagation back-propagates with the angular spectrum, which
    preserves pitch, so the probe lands on the grid *geometry* already describes and
    there is no output pitch to check. The sample grid is the detector grid demagnified,
    which pins the magnification at ``dx_det / dx_probe`` and the equivalent
    parallel-beam distance at ``z_d / M``; the detector pitch is required.

    A *background* or *flat_field* the mean still carries is removed as ``(mean -
    background) / flat_field``, clipped at zero, before the square root. Otherwise a
    flat background would back-propagate into a bright spot at the probe center. Pass
    only maps the mean has not had applied, so none is removed twice. Bad pixels,
    including those the maps make unusable, are inpainted from their neighbours rather
    than zeroed: a zeroed pixel inside the bright field punches a hole in it that rings
    through the back-propagated probe.

    With *bright_field_mad_threshold*, a Fourier-plane mean keeps only its bright field:
    :func:`ptychodus.api.preprocess.noise.subtract_noise_floor` removes the background
    pedestal -- diffuse scattering, or an offset no background map accounts for -- and
    zeroes what lies within that many MADs of it. The median filter only decides which
    pixels belong to the bright field; those that do keep their measured values, so its
    edge is not eroded. An angular-spectrum mean is a hologram rather than a bright
    field and is left whole.

    *geometry* may be a whole multiple ``U`` of the pattern extent, the same on both axes:
    the wave grid of a forward model that sums ``U x U`` blocks of simulated intensity
    into each detector pixel (:meth:`ProbeGeometry.from_detector`). The mean is then
    back-propagated on the grid the patterns sample -- the same pitch in a window ``U``
    times smaller for Fraunhofer and the Fresnel transform, ``U`` times the pitch in the
    same window for the angular spectrum -- and re-expressed on *geometry* by
    :func:`ptychodus.api.probe.fit_probe_ensemble`.

    The returned probe is the field in the plane the patterns' geometry describes, or,
    for a nonzero *defocus_distance_m*, that field propagated the signed distance
    further by :func:`propagate_probe`. A flat-phase square root back-propagates to the
    beam at its waist, so the defocus is how far past the focus the object sits. The
    defocus is applied on *geometry*, after any re-expression, so a probe that spreads
    beyond the patterns' window keeps the light it carries there.

    Raises ValueError if the diffraction-pattern shape is not *geometry* or a whole
    submultiple of it, if the detector distance is zero, if the corrected mean holds no signal -- a crop
    that misses the beam, say -- if an angular-spectrum mean has no detector pitch, or --
    otherwise, given a detector pitch -- if the implied sample-plane pixel size disagrees
    with *geometry*.
    """
    if detector_distance_m == 0.0:
        raise ValueError(
            'Detector distance must be nonzero to back-propagate the average pattern; '
            'the Fresnel-transform output pixel size lambda*z/(N*dx_det) vanishes at z=0.'
        )

    corrections = DetectorCorrections(
        background=background,
        flat_field=flat_field,
        subtract_background=True,
        divide_flat_field=True,
    )
    usable_bad_pixels = corrections.apply_to_bad_pixels(bad_pixels)
    corrected = corrections.apply(numpy.asarray(mean_pattern)[numpy.newaxis])[0]
    detector_intensity = inpaint_bad_pixels(corrected.astype(numpy.float64), usable_bad_pixels)

    if not exit_wave_propagation.is_near_field and bright_field_mad_threshold is not None:
        detector_intensity, _ = subtract_noise_floor(
            detector_intensity,
            bad_pixels=usable_bad_pixels,
            mad_threshold=bright_field_mad_threshold,
            keep_filtered=False,
        )

    if not numpy.any(detector_intensity > 0.0):
        raise ValueError(
            'The mean diffraction pattern holds no signal once corrected; the probe would '
            'be zero. Check that the detector crop contains the beam.'
        )

    height_px, width_px = detector_intensity.shape[-2:]
    binning_x, remainder_x = divmod(geometry.width_px, width_px)
    binning_y, remainder_y = divmod(geometry.height_px, height_px)

    if remainder_x or remainder_y or binning_x != binning_y or binning_x < 1:
        raise ValueError(
            f'Diffraction pattern shape ({width_px}x{height_px} px) does not match probe '
            f'geometry ({geometry.width_px}x{geometry.height_px} px), nor divide it by the '
            'same whole factor on both axes; resample patterns first.'
        )

    # The grid the patterns sample: the angular spectrum keeps the window and Fraunhofer
    # and the Fresnel transform the pitch.
    pitch_factor = binning_x if exit_wave_propagation.is_near_field else 1
    pattern_geometry = ProbeGeometry(
        width_px=width_px,
        height_px=height_px,
        pixel_width_m=geometry.pixel_width_m * pitch_factor,
        pixel_height_m=geometry.pixel_height_m * pitch_factor,
    )
    probe_pixel_geometry = pattern_geometry.get_pixel_geometry()
    array: ComplexArrayType

    if not exit_wave_propagation.is_near_field:
        if detector_pixel_geometry is not None:
            _check_far_field_pitch(
                pattern_geometry,
                detector_pixel_geometry,
                photon_wavelength_m,
                detector_distance_m,
                rtol,
            )

        array = numpy.fft.fftshift(
            numpy.fft.ifft2(numpy.fft.ifftshift(numpy.sqrt(detector_intensity)), norm='ortho')
        )
    else:
        if detector_pixel_geometry is None:
            raise ValueError(
                'An angular-spectrum mean pattern needs the detector pitch, which sets the '
                'magnification it is demagnified by.'
            )

        # The sample grid is the detector grid demagnified, so the pitch ratio is the
        # magnification and no separate output-pitch check is possible or needed:
        # angular spectrum returns the field on the grid it was given.
        magnification = detector_pixel_geometry.width_m / probe_pixel_geometry.width_m
        propagator_parameters = PropagatorParameters(
            wavelength_m=photon_wavelength_m,
            width_px=width_px,
            height_px=height_px,
            pixel_width_m=probe_pixel_geometry.width_m,
            pixel_height_m=probe_pixel_geometry.height_m,
            propagation_distance_m=-detector_distance_m / magnification,
        )
        array = AngularSpectrumPropagator(propagator_parameters).propagate(
            numpy.sqrt(detector_intensity).astype(complex)
        )

    probe = Probe(array=array, pixel_geometry=probe_pixel_geometry)

    if pattern_geometry != geometry:
        probe = fit_probe_ensemble(ProbeEnsemble.from_probe(probe), geometry).get_mean_probe()

    # Skipped at zero: the angular spectrum is the identity there, but only after a full
    # transform pair.
    if defocus_distance_m != 0.0:
        probe = propagate_probe(
            probe,
            photon_wavelength_m=photon_wavelength_m,
            propagation_distance_m=defocus_distance_m,
        )

    return probe


def _check_far_field_pitch(
    geometry: ProbeGeometry,
    detector_pixel_geometry: PixelGeometry,
    photon_wavelength_m: float,
    detector_distance_m: float,
    rtol: float,
) -> None:
    """Raise unless the Fresnel transform's output pitch is the pitch *geometry* declares.

    Fraunhofer and Fresnel-transform propagation share that pitch, and the magnification
    cancels from it.
    """
    implied_geometry = ProbeGeometry.from_detector(
        detector_pixel_geometry,
        ImageExtent(width_px=geometry.width_px, height_px=geometry.height_px),
        exit_wave_propagation=ExitWavePropagation.FRAUNHOFER,
        wavelength_m=photon_wavelength_m,
        detector_distance_m=detector_distance_m,
        magnification=1.0,
    )

    if not numpy.isclose(
        implied_geometry.pixel_width_m, geometry.pixel_width_m, rtol=rtol
    ) or not numpy.isclose(implied_geometry.pixel_height_m, geometry.pixel_height_m, rtol=rtol):
        raise ValueError(
            'Fresnel-transform output pixel size '
            f'({implied_geometry.pixel_width_m:.3e} x '
            f'{implied_geometry.pixel_height_m:.3e} m) does not match '
            f'probe geometry ({geometry.pixel_width_m:.3e} x '
            f'{geometry.pixel_height_m:.3e} m) within rtol={rtol}.'
        )


class FresnelZonePlate(BaseModel):
    """Physical parameters of a Fresnel zone plate optic."""

    model_config = ConfigDict(frozen=True, extra='forbid', allow_inf_nan=False)

    zone_plate_diameter_m: float = Field(gt=0.0)
    """Diameter of the outermost zone."""
    outermost_zone_width_m: float = Field(gt=0.0)
    """Width of the outermost zone, which sets the diffraction-limited resolution."""
    central_beamstop_diameter_m: float = Field(ge=0.0)
    """Diameter of the central stop; zero means the zone plate has none."""

    @model_validator(mode='after')
    def _validate_beamstop_fits(self) -> FresnelZonePlate:
        # The pupil is the annulus between the stop and the outer zone, so a stop that
        # reaches the rim leaves nothing to illuminate with.
        if self.central_beamstop_diameter_m >= self.zone_plate_diameter_m:
            raise ValueError(
                f'Central beamstop diameter ({self.central_beamstop_diameter_m}) must be '
                f'smaller than the zone plate diameter ({self.zone_plate_diameter_m}); '
                'otherwise the zone plate passes no light at all.'
            )

        return self

    def get_focal_length_m(self, central_wavelength_m: float) -> float:
        """Return the zone plate focal length at *central_wavelength_m* (thin-lens formula)."""
        return self.zone_plate_diameter_m * self.outermost_zone_width_m / central_wavelength_m

    def get_numerical_aperture(self, central_wavelength_m: float) -> float:
        """Return the half-angle the outer zone subtends at the focus.

        ``D / (2 f)``, which reduces to ``lambda / (2 dr_N)`` -- the convergence aperture
        implied by :attr:`outermost_zone_width_m` alone, independent of the diameter.
        Counterpart of :meth:`KirkpatrickBaezMirror.get_numerical_aperture`, and distinct
        from the detector's collection aperture.

        Raises:
            ZeroDivisionError: at zero wavelength, where the focal length is undefined.
        """
        return 0.5 * self.zone_plate_diameter_m / self.get_focal_length_m(central_wavelength_m)


def _warn_about_zone_plate_chirp(
    zone_plate: FresnelZonePlate,
    fzp_pixel_geometry: PixelGeometry,
    *,
    photon_wavelength_m: float,
    focal_length_m: float,
    propagation_distance_m: float,
) -> None:
    """Warn when the defocus chirp the Fresnel transform sums aliases at the zone-plate rim.

    The zone phase ``exp(-i pi r^2 / (lambda f))`` and the transform's input chirp
    ``exp(+i pi r^2 / (lambda z))`` multiply into ``exp(i pi r^2 (1/z - 1/f) / lambda)``,
    whose local frequency at the rim is ``(D / 2) |1/z - 1/f| / lambda``. Beyond half a
    cycle per zone-plate sample the defocused cone overfills the probe grid.
    """
    cycles_per_px = (
        0.5
        * zone_plate.zone_plate_diameter_m
        * abs(1.0 / propagation_distance_m - 1.0 / focal_length_m)
        / photon_wavelength_m
        * max(abs(fzp_pixel_geometry.width_m), abs(fzp_pixel_geometry.height_m))
    )

    if cycles_per_px > 0.5:
        logger.warning(
            'Zone-plate defocus chirp aliases at the rim (%.3g cycles per zone-plate '
            'sample, beyond 0.5): the defocused cone overfills the probe grid. Use more or '
            'finer probe pixels, or less defocus.',
            cycles_per_px,
        )


def generate_fresnel_zone_plate_probe(
    geometry: ProbeGeometry,
    zone_plate: FresnelZonePlate,
    *,
    photon_wavelength_m: float,
    defocus_distance_m: float,
    num_subsamples_per_axis: int = 4,
) -> Probe:
    """Simulate the probe formed by a Fresnel zone plate propagated to a given defocus distance.

    The zone plate's axis, and so the focus, lies on pixel ``N // 2`` of the probe grid, the
    origin of the Fresnel transform. The transform returns exact point samples of the
    field, so :func:`remove_defocus_phase` maps it to the equivalent parallel-beam frame
    exactly, even where the curvature would alias on the probe grid. The annular pupil
    between the central stop and the outer rim is box-filtered on the zone-plate grid: an
    edge sample transmits the fraction of its ``num_subsamples_per_axis**2`` cell centers
    inside it.

    The zone phase is sampled at the sample centers, and that is exact rather than
    aliased, though it turns over many cycles per zone-plate sample at the rim: the
    transform sums it only multiplied by its own input chirp, sampled on the same grid,
    and the product is the slow residual chirp of the defocus. A warning is logged when
    even that chirp aliases at the rim, which no filter of the pupil could repair.
    """
    focal_length_m = zone_plate.get_focal_length_m(photon_wavelength_m)
    propagation_distance_m = focal_length_m + defocus_distance_m

    if propagation_distance_m == 0.0:
        raise ValueError(
            'Zone plate focal length plus defocus distance must be nonzero; the '
            'Fresnel-transform pixel size lambda*z/(N*dx) vanishes at z=0.'
        )

    probe_pixel_geometry = geometry.get_pixel_geometry()
    fzp_pixel_geometry = compute_far_field_pixel_geometry(
        probe_pixel_geometry,
        ImageExtent(width_px=geometry.width_px, height_px=geometry.height_px),
        wavelength_m=photon_wavelength_m,
        propagation_distance_m=propagation_distance_m,
    )

    # Downstream, the transform's input chirp is sampled on the zone-plate grid.
    if propagation_distance_m > 0.0:
        _warn_about_zone_plate_chirp(
            zone_plate,
            fzp_pixel_geometry,
            photon_wavelength_m=photon_wavelength_m,
            focal_length_m=focal_length_m,
            propagation_distance_m=propagation_distance_m,
        )

    # coordinate on FZP plane
    lx_fzp = -fzp_pixel_geometry.width_m * (
        numpy.arange(geometry.width_px) - geometry.width_px // 2
    )
    ly_fzp = -fzp_pixel_geometry.height_m * (
        numpy.arange(geometry.height_px) - geometry.height_px // 2
    )

    YY_FZP, XX_FZP = numpy.meshgrid(ly_fzp, lx_fzp, indexing='ij')  # noqa: N806

    # transmission function of FZP
    T = numpy.exp(  # noqa: N806
        -TWO_PI_J / photon_wavelength_m * (XX_FZP**2 + YY_FZP**2) / 2 / focal_length_m
    )
    pupil = _annulus_coverage(
        XX_FZP,
        YY_FZP,
        outer_radius_m=zone_plate.zone_plate_diameter_m / 2,
        inner_radius_m=zone_plate.central_beamstop_diameter_m / 2,
        pixel_width_m=fzp_pixel_geometry.width_m,
        pixel_height_m=fzp_pixel_geometry.height_m,
        num_subsamples_per_axis=num_subsamples_per_axis,
    )
    fzp_transmission_function = T * pupil

    # PropagatorParameters' pitch describes the upstream plane: the zone plate when the
    # probe plane lies downstream of it, and the probe plane itself when the distance is
    # negative and the propagation runs backward.
    upstream_pixel_geometry = (
        fzp_pixel_geometry if propagation_distance_m > 0.0 else probe_pixel_geometry
    )
    propagator_parameters = PropagatorParameters(
        wavelength_m=photon_wavelength_m,
        width_px=fzp_transmission_function.shape[-1],
        height_px=fzp_transmission_function.shape[-2],
        pixel_width_m=upstream_pixel_geometry.width_m,
        pixel_height_m=upstream_pixel_geometry.height_m,
        propagation_distance_m=propagation_distance_m,
    )
    propagator = FresnelTransformPropagator(propagator_parameters)

    return Probe(
        array=propagator.propagate(fzp_transmission_function),
        pixel_geometry=probe_pixel_geometry,
    )


# The figure-error and focus-sampling warnings below pull in opposite directions: a
# FWHM of the sinc focus a uniformly illuminated slit of numerical aperture NA forms,
# as a multiple of lambda / (2 NA).
_SINC_FWHM_FACTOR = 0.886


class KirkpatrickBaezMirror(BaseModel):
    """Physical parameters of one grazing-incidence focusing mirror of a KB pair."""

    model_config = ConfigDict(frozen=True, extra='forbid', allow_inf_nan=False)

    acceptance_length_m: float = Field(gt=0.0)
    """Illuminated length along the mirror surface."""
    grazing_angle_rad: float = Field(gt=0.0, lt=0.5 * PI)
    """Angle between the incident beam and the mirror surface.

    Bounded below normal incidence, which keeps ``sin(theta)`` positive so the projected
    and numerical apertures stay positive; past that it is not a grazing-incidence
    mirror. Real values are milliradians.
    """
    focus_distance_m: float = Field(gt=0.0)
    """Distance from the mirror center to the nominal focus."""
    source_distance_m: float = Field(default=0.0, ge=0.0)
    """Distance from the source to the mirror center. Zero means a collimated input."""

    @classmethod
    def from_numerical_aperture(
        cls,
        numerical_aperture: float,
        *,
        focus_distance_m: float,
        grazing_angle_rad: float,
        source_distance_m: float = 0.0,
    ) -> KirkpatrickBaezMirror:
        """Build a mirror from the numerical aperture rather than the acceptance length.

        Inverts :meth:`get_numerical_aperture`, so the acceptance length that comes back
        is the one that subtends *numerical_aperture* at *focus_distance_m* when projected
        through *grazing_angle_rad*.
        """
        projected_aperture_m = 2.0 * numerical_aperture * focus_distance_m
        return cls(
            acceptance_length_m=float(projected_aperture_m / numpy.sin(grazing_angle_rad)),
            grazing_angle_rad=grazing_angle_rad,
            focus_distance_m=focus_distance_m,
            source_distance_m=source_distance_m,
        )

    def get_projected_aperture_m(self) -> float:
        """Return the acceptance length projected normal to the beam: ``L sin(theta)``."""
        return float(self.acceptance_length_m * numpy.sin(self.grazing_angle_rad))

    def get_numerical_aperture(self) -> float:
        """Return the half-angle the projected aperture subtends at the focus."""
        return 0.5 * self.get_projected_aperture_m() / self.focus_distance_m

    def get_focal_length_m(self) -> float:
        """Return the focal length ``p q / (p + q)``.

        A zero source distance denotes collimated input, where the focal length is the
        focus distance itself.
        """
        if self.source_distance_m == 0.0:
            return self.focus_distance_m

        return (
            self.source_distance_m
            * self.focus_distance_m
            / (self.source_distance_m + self.focus_distance_m)
        )


class KirkpatrickBaezMirrorPair(BaseModel):
    """A Kirkpatrick-Baez pair: one mirror focusing in x, one focusing in y."""

    model_config = ConfigDict(frozen=True, extra='forbid', allow_inf_nan=False)

    horizontal: KirkpatrickBaezMirror
    """Mirror that focuses in the x-direction."""
    vertical: KirkpatrickBaezMirror
    """Mirror that focuses in the y-direction."""

    def get_reference_distance_m(self) -> float:
        """Return the pupil reference distance: the mean of the two mirror-focus distances.

        The two mirrors sit at different distances from a shared focal plane, so no single
        plane is *the* pupil. The mean is a convenient stand-in: the beam each mirror
        defines has half-width ``NA z`` at any plane z, so the choice changes the pupil
        sampling but not the field at the focus.
        """
        return 0.5 * (self.horizontal.focus_distance_m + self.vertical.focus_distance_m)


class KirkpatrickBaezMirrorPreset(BaseModel):
    """A Kirkpatrick-Baez pair as measured on an instrument, flattened axis by axis.

    The nested :class:`KirkpatrickBaezMirrorPair` is what the simulation reads; this is
    the same optic spelled as one flat record, one field per mirror quantity, which is
    the shape a set of named values takes. Each field carries the bounds of the
    :class:`KirkpatrickBaezMirror` field it mirrors.

    The source distance is left out because the simulation never reads it, and the
    astigmatism and defocus because they describe how the pair is aligned rather than
    the pair itself.
    """

    model_config = ConfigDict(frozen=True, extra='forbid', allow_inf_nan=False)

    horizontal_acceptance_length_m: float = Field(gt=0.0)
    horizontal_grazing_angle_rad: float = Field(gt=0.0, lt=0.5 * PI)
    horizontal_focus_distance_m: float = Field(gt=0.0)
    vertical_acceptance_length_m: float = Field(gt=0.0)
    vertical_grazing_angle_rad: float = Field(gt=0.0, lt=0.5 * PI)
    vertical_focus_distance_m: float = Field(gt=0.0)


def generate_mirror_figure_error(
    rng: numpy.random.Generator,
    *,
    rms_slope_error_rad: float,
    acceptance_length_m: float,
    num_modes: int = 12,
    lowest_order: int = 2,
    psd_exponent: float = -2.0,
) -> list[LegendreMode]:
    """Draw a random mirror figure error with a power-law spectrum and a given rms slope.

    Coefficient magnitudes are drawn proportional to ``order ** (psd_exponent / 2)``, so
    *psd_exponent* sets how fast the height spectrum falls with spatial frequency; more
    negative values concentrate the error in low orders. *num_modes* sets how many terms
    are returned and *lowest_order* where they start -- the default of 2 omits piston and
    tilt, matching the metrology convention of quoting figure error after removing them.
    The whole coefficient vector is then scaled so its rms slope over the aperture equals
    *rms_slope_error_rad*.

    Raises ValueError for a non-positive mode count, a negative lowest order, a negative
    rms slope error, or a non-positive acceptance length.
    """
    if num_modes < 1:
        raise ValueError(f'Mode count must be at least one (got {num_modes})!')

    if lowest_order < 0:
        raise ValueError(f'Lowest order must be non-negative (got {lowest_order})!')

    if rms_slope_error_rad < 0.0:
        raise ValueError(f'RMS slope error must be non-negative (got {rms_slope_error_rad})!')

    if acceptance_length_m <= 0.0:
        raise ValueError(f'Acceptance length must be positive (got {acceptance_length_m})!')

    orders = numpy.arange(lowest_order, lowest_order + num_modes)

    # Order zero is piston, whose power-law weight would diverge and whose slope is
    # identically zero; clamping keeps it finite and lets the renormalization below
    # ignore it on its own.
    spectrum = numpy.power(numpy.maximum(orders, 1), 0.5 * psd_exponent)
    coefficients = rng.normal(size=num_modes) * spectrum

    # Legendre polynomials are orthogonal on [-1, 1] but their derivatives are not, so
    # the rms slope of a sum is not the quadrature sum of per-order slopes. Differentiate
    # the assembled series instead and rescale once.
    legendre_series = numpy.zeros(lowest_order + num_modes)
    legendre_series[lowest_order:] = coefficients
    slope_series = numpy.polynomial.legendre.legder(legendre_series)

    # Gauss-Legendre is exact for the squared derivative, whose degree is at most
    # 2 (lowest_order + num_modes) - 2, so this many nodes integrates it without error.
    nodes, weights = numpy.polynomial.legendre.leggauss(lowest_order + num_modes)
    slope_per_u = numpy.polynomial.legendre.legval(nodes, slope_series)

    # du spans the aperture over [-1, 1], so arc length along the mirror is s = L u / 2.
    slope_per_s = 2.0 * slope_per_u / acceptance_length_m
    mean_square_slope = 0.5 * numpy.sum(weights * numpy.square(slope_per_s))

    if mean_square_slope <= 0.0:
        logger.warning('Cannot scale a figure error whose slope vanishes everywhere!')
        return [LegendreMode(coefficient_m=0.0, order=int(order)) for order in orders]

    scale = rms_slope_error_rad / numpy.sqrt(mean_square_slope)

    return [
        LegendreMode(coefficient_m=float(coefficient * scale), order=int(order))
        for coefficient, order in zip(coefficients, orders)
    ]


def _compute_figure_error_phase(
    u: RealArrayType,
    modes: Iterable[LegendreMode],
    *,
    photon_wavelength_m: float,
    grazing_angle_rad: float,
) -> RealArrayType:
    """Return the reflected phase imposed by a surface figure error on a grazing mirror.

    A height *h* normal to the surface shortens the reflected path by ``2 h sin(theta)``,
    which advances the wavefront -- hence the negative sign, matching the sign the
    converging pupil phase uses for an advanced wavefront.
    """
    height_m = numpy.zeros_like(u)

    for mode in modes:
        height_m = height_m + mode(u)

    return -2.0 * TWO_PI / photon_wavelength_m * height_m * numpy.sin(grazing_angle_rad)


def generate_kb_mirror_probe(
    geometry: ProbeGeometry,
    mirrors: KirkpatrickBaezMirrorPair,
    *,
    photon_wavelength_m: float,
    defocus_distance_m: float = 0.0,
    astigmatism_m: float = 0.0,
    incident_beam_fwhm_x_m: float = 0.0,
    incident_beam_fwhm_y_m: float = 0.0,
    figure_error_x: Iterable[LegendreMode] = (),
    figure_error_y: Iterable[LegendreMode] = (),
    min_pupil_px_for_figure_error: float = 16.0,
    min_px_per_focus_fwhm: float = 2.0,
) -> Probe:
    """Simulate the probe a Kirkpatrick-Baez mirror pair forms at a given defocus distance.

    The separable rectangular pupil is built on the plane conjugate to *geometry*, so the
    aperture is a real optic dimension and the focus lands critically sampled on the probe
    grid. Each axis gets the numerical aperture its mirror defines. The projected aperture
    is exactly box-filtered on the pupil grid: an edge sample transmits the fraction of its
    area inside it.

    *astigmatism_m* separates the two axes' foci along z, placing the x focus half of it
    upstream of the reference plane and the y focus half of it downstream. A per-axis
    propagation distance is algebraically the same as a residual quadratic pupil phase, so
    one propagation carries both axes exactly.

    *incident_beam_fwhm_x_m* and *incident_beam_fwhm_y_m* give the intensity FWHM of the
    beam illuminating the pupil, in projected pupil coordinates; zero means uniform
    illumination, whose hard edges produce far stronger sinc side lobes than a real mirror.
    *figure_error_x* and *figure_error_y* carry each mirror's surface height error over its
    own normalized aperture coordinate.

    *min_pupil_px_for_figure_error* and *min_px_per_focus_fwhm* set when the grid is
    called too coarse to warn about. Raising the first demands a better-resolved pupil
    before figure error is taken seriously; raising the second demands more probe pixels
    across the focus. They pull in opposite directions -- a finer probe pitch shrinks the
    pupil footprint while a coarser one undersamples the focus -- and both scale with the
    array size, so a grid too small satisfies neither. Only logging depends on them.

    The pupil's axis, and so the focus, lies on pixel ``N // 2``, as for
    :func:`generate_fresnel_zone_plate_probe`. In the equivalent parallel-beam frame
    (:func:`remove_defocus_phase` at *defocus_distance_m*) the phase *astigmatism_m* adds
    about that one sphere stays in the probe, since one magnification describes the
    equivalent geometry.

    Raises ValueError when the propagation distance vanishes, when either focus plane
    coincides with the pupil, or when a projected aperture does not fit inside the pupil
    window the conjugate grid provides.
    """
    # Materialize once: an Iterable may be a one-shot generator, and the modes are
    # both tested for emptiness and evaluated below.
    figure_error_x_modes = tuple(figure_error_x)
    figure_error_y_modes = tuple(figure_error_y)

    reference_distance_m = mirrors.get_reference_distance_m()
    propagation_distance_m = reference_distance_m + defocus_distance_m

    if propagation_distance_m == 0.0:
        raise ValueError(
            'Mirror reference distance plus defocus distance must be nonzero; the '
            'Fresnel-transform pixel size lambda*z/(N*dx) vanishes at z=0.'
        )

    focus_distance_x_m = reference_distance_m - 0.5 * astigmatism_m
    focus_distance_y_m = reference_distance_m + 0.5 * astigmatism_m

    if focus_distance_x_m == 0.0 or focus_distance_y_m == 0.0:
        raise ValueError(
            'Astigmatism places one axis focus at the pupil plane, where the converging '
            'phase pi x^2 / (lambda z) diverges; keep it below twice the reference '
            f'distance ({2 * reference_distance_m:.3e} m).'
        )

    probe_pixel_geometry = geometry.get_pixel_geometry()
    image_extent = ImageExtent(width_px=geometry.width_px, height_px=geometry.height_px)
    pupil_pixel_geometry = compute_far_field_pixel_geometry(
        probe_pixel_geometry,
        image_extent,
        wavelength_m=photon_wavelength_m,
        propagation_distance_m=propagation_distance_m,
    )

    # Centering matches PropagatorParameters.get_spatial_coordinates so that an odd
    # figure-error order shifts the focus the way the propagator's own grid implies.
    lx_pupil = pupil_pixel_geometry.width_m * (
        numpy.arange(geometry.width_px) - geometry.width_px // 2
    )
    ly_pupil = pupil_pixel_geometry.height_m * (
        numpy.arange(geometry.height_px) - geometry.height_px // 2
    )
    YY_PUPIL, XX_PUPIL = numpy.meshgrid(ly_pupil, lx_pupil, indexing='ij')  # noqa: N806

    numerical_aperture_x = mirrors.horizontal.get_numerical_aperture()
    numerical_aperture_y = mirrors.vertical.get_numerical_aperture()
    half_aperture_x_m = numerical_aperture_x * reference_distance_m
    half_aperture_y_m = numerical_aperture_y * reference_distance_m

    pupil_width_m = geometry.width_px * pupil_pixel_geometry.width_m
    pupil_height_m = geometry.height_px * pupil_pixel_geometry.height_m

    if 2.0 * half_aperture_x_m > pupil_width_m or 2.0 * half_aperture_y_m > pupil_height_m:
        raise ValueError(
            f'Projected aperture ({2 * half_aperture_x_m:.3e} x '
            f'{2 * half_aperture_y_m:.3e} m) does not fit the pupil window '
            f'({pupil_width_m:.3e} x {pupil_height_m:.3e} m); the numerical aperture '
            'would be clipped. The window is lambda*z/dx_probe, so use a finer probe '
            'pixel size; the array size does not enter.'
        )

    _warn_about_kb_sampling(
        numerical_aperture_x=numerical_aperture_x,
        numerical_aperture_y=numerical_aperture_y,
        half_aperture_x_m=half_aperture_x_m,
        half_aperture_y_m=half_aperture_y_m,
        pupil_pixel_geometry=pupil_pixel_geometry,
        probe_pixel_geometry=probe_pixel_geometry,
        photon_wavelength_m=photon_wavelength_m,
        has_figure_error=bool(figure_error_x_modes) or bool(figure_error_y_modes),
        min_pupil_px_for_figure_error=min_pupil_px_for_figure_error,
        min_px_per_focus_fwhm=min_px_per_focus_fwhm,
    )

    amplitude = _interval_coverage(
        XX_PUPIL, half_width_m=half_aperture_x_m, pixel_size_m=pupil_pixel_geometry.width_m
    ) * _interval_coverage(
        YY_PUPIL, half_width_m=half_aperture_y_m, pixel_size_m=pupil_pixel_geometry.height_m
    )

    # The FWHM describes the intensity, so the amplitude falls off half as fast.
    if incident_beam_fwhm_x_m > 0.0:
        amplitude = amplitude * numpy.exp(
            -2.0 * numpy.log(2.0) * numpy.square(XX_PUPIL / incident_beam_fwhm_x_m)
        )

    if incident_beam_fwhm_y_m > 0.0:
        amplitude = amplitude * numpy.exp(
            -2.0 * numpy.log(2.0) * numpy.square(YY_PUPIL / incident_beam_fwhm_y_m)
        )

    phase = (
        -PI
        / photon_wavelength_m
        * (
            numpy.square(XX_PUPIL) / focus_distance_x_m
            + numpy.square(YY_PUPIL) / focus_distance_y_m
        )
    )
    phase = phase + _compute_figure_error_phase(
        XX_PUPIL / half_aperture_x_m,
        figure_error_x_modes,
        photon_wavelength_m=photon_wavelength_m,
        grazing_angle_rad=mirrors.horizontal.grazing_angle_rad,
    )
    phase = phase + _compute_figure_error_phase(
        YY_PUPIL / half_aperture_y_m,
        figure_error_y_modes,
        photon_wavelength_m=photon_wavelength_m,
        grazing_angle_rad=mirrors.vertical.grazing_angle_rad,
    )

    kb_transmission_function = amplitude * numpy.exp(1j * phase)

    # PropagatorParameters' pitch describes the upstream plane: the pupil when the probe
    # plane lies downstream of it, and the probe plane itself when the distance is
    # negative and the propagation runs backward.
    upstream_pixel_geometry = (
        pupil_pixel_geometry if propagation_distance_m > 0.0 else probe_pixel_geometry
    )
    propagator_parameters = PropagatorParameters(
        wavelength_m=photon_wavelength_m,
        width_px=kb_transmission_function.shape[-1],
        height_px=kb_transmission_function.shape[-2],
        pixel_width_m=upstream_pixel_geometry.width_m,
        pixel_height_m=upstream_pixel_geometry.height_m,
        propagation_distance_m=propagation_distance_m,
    )
    propagator = FresnelTransformPropagator(propagator_parameters)

    return Probe(
        array=propagator.propagate(kb_transmission_function),
        pixel_geometry=probe_pixel_geometry,
    )


def _warn_about_kb_sampling(
    *,
    numerical_aperture_x: float,
    numerical_aperture_y: float,
    half_aperture_x_m: float,
    half_aperture_y_m: float,
    pupil_pixel_geometry: PixelGeometry,
    probe_pixel_geometry: PixelGeometry,
    photon_wavelength_m: float,
    has_figure_error: bool,
    min_pupil_px_for_figure_error: float,
    min_px_per_focus_fwhm: float,
) -> None:
    """Warn when the grid resolves either the pupil or the focus too coarsely."""
    if has_figure_error:
        pupil_px_x = 2.0 * half_aperture_x_m / pupil_pixel_geometry.width_m
        pupil_px_y = 2.0 * half_aperture_y_m / pupil_pixel_geometry.height_m
        fewest_pupil_px = min(pupil_px_x, pupil_px_y)

        if fewest_pupil_px < min_pupil_px_for_figure_error:
            logger.warning(
                'Projected aperture spans only %.1f pupil pixels; figure error is '
                'barely representable below %.1f. Use a finer probe pixel size.',
                fewest_pupil_px,
                min_pupil_px_for_figure_error,
            )

    focus_px_x = (
        _SINC_FWHM_FACTOR
        * photon_wavelength_m
        / (2.0 * numerical_aperture_x * probe_pixel_geometry.width_m)
    )
    focus_px_y = (
        _SINC_FWHM_FACTOR
        * photon_wavelength_m
        / (2.0 * numerical_aperture_y * probe_pixel_geometry.height_m)
    )
    fewest_focus_px = min(focus_px_x, focus_px_y)

    if fewest_focus_px < min_px_per_focus_fwhm:
        logger.warning(
            'Focus spans only %.1f probe pixels FWHM; below %.1f it is undersampled. '
            'Use a coarser probe pixel size.',
            fewest_focus_px,
            min_px_per_focus_fwhm,
        )


def generate_zernike_probe(
    geometry: ProbeGeometry,
    polynomial: Iterable[ZernikeMode],
    *,
    radius_m: float,
    num_subsamples_per_axis: int = 4,
) -> Probe:
    """Generate a probe as a superposition of Zernike polynomial modes within a circle of *radius_m*.

    Box-filtered as :func:`generate_disk_probe` is: each pixel is the mean of the summed
    modes over its ``num_subsamples_per_axis**2`` cell centers, a center outside the
    closed disk contributing zero, so the coefficients ``[1]`` give exactly that disk.
    """
    modes = tuple(polynomial)
    coords = geometry.get_transverse_coordinates()
    array: ComplexArrayType = numpy.zeros(coords.x_m.shape, dtype=complex)

    for dx, dy in _cell_center_offsets(num_subsamples_per_axis):
        x_m = coords.x_m + dx * geometry.pixel_width_m
        y_m = coords.y_m + dy * geometry.pixel_height_m
        r_m = numpy.hypot(x_m, y_m)
        # The disk's own test, in meters, so a near-tie rounds as it does for the disk.
        is_inside = r_m <= radius_m
        # Inside the disk the normalized distance is at most one; outside it is unused.
        distance = numpy.where(is_inside, numpy.minimum(r_m / radius_m, 1.0), 0.0)
        angle_rad = numpy.arctan2(y_m, x_m)
        value = numpy.zeros_like(array)

        for mode in modes:
            value += mode(distance, angle_rad)

        array += numpy.where(is_inside, value, 0.0)

    return Probe(
        array=array / num_subsamples_per_axis**2,
        pixel_geometry=geometry.get_pixel_geometry(),
    )


def _hermite_gauss_norm(order: int, beam_waist_m: float) -> float:
    """The factor normalizing the one-dimensional Hermite-Gauss mode *order* to unit power.

    ``(2 / pi)**(1/4) / sqrt(2**order * order! * w)``, evaluated through ``lgamma`` so a
    high order does not overflow the factorial before the square root brings it back.
    """
    log_norm = 0.25 * math.log(2.0 / PI) - 0.5 * (
        order * math.log(2.0) + math.lgamma(order + 1) + math.log(beam_waist_m)
    )
    return math.exp(log_norm)


def _gaussian_beam_axis(
    beam_waist_m: float, *, photon_wavelength_m: float, defocus_distance_m: float
) -> tuple[float, float, float]:
    """The width, inverse curvature radius and Gouy angle of one axis of a Gaussian beam.

    Sampled *defocus_distance_m* past a waist of 1/e^2 radius *beam_waist_m*: the width
    ``w0 sqrt(1 + (z / z_R)**2)``, ``1 / R = z / (z**2 + z_R**2)`` and ``atan(z / z_R)``,
    with the Rayleigh range ``z_R = pi w0**2 / lambda``. At the waist the curvature and the
    angle vanish, and the wavelength is not read.
    """
    if defocus_distance_m == 0.0:
        return beam_waist_m, 0.0, 0.0

    rayleigh_range_m = PI * beam_waist_m**2 / photon_wavelength_m
    beam_width_m = beam_waist_m * math.hypot(1.0, defocus_distance_m / rayleigh_range_m)
    inverse_radius_per_m = defocus_distance_m / (defocus_distance_m**2 + rayleigh_range_m**2)
    gouy_angle_rad = math.atan2(defocus_distance_m, rayleigh_range_m)
    return beam_width_m, inverse_radius_per_m, gouy_angle_rad


def generate_hermite_gauss_probe(
    geometry: ProbeGeometry,
    polynomial: Iterable[HermiteMode],
    *,
    beam_waist_x_m: float,
    beam_waist_y_m: float,
    photon_wavelength_m: float,
    defocus_distance_m: float = 0.0,
    significant_amplitude_ratio: float = 1.0e-2,
) -> Probe:
    """Generate a superposition of Hermite-Gauss modes sampled past their common waist.

    At the waist, mode ``(m, n)`` is ``N_m N_n H_m(sqrt(2) x / w_x) H_n(sqrt(2) y / w_y)
    exp(-x**2 / w_x**2 - y**2 / w_y**2)``. The waist ``w`` along each axis is the radius
    at which the intensity of mode ``(0, 0)`` falls to ``1 / e**2`` of its peak, so the
    coefficients state each mode's complex amplitude at the focus.

    Each one-dimensional factor is normalized to unit power, ``N_m = (2 / pi)**(1/4) /
    sqrt(2**m m! w)``, so a mode's coefficient is its amplitude relative to the other
    modes rather than being inflated by the growth of ``H_m``. The Gaussian envelope
    gives every mode a finite extent, about ``sqrt(2 m + 1) w`` along its axis: the
    scale of the polynomial and the size of the probe are one width, not two.

    Hermite-Gauss modes keep their shape in free space, so the field *defocus_distance_m*
    past the waist is evaluated in closed form, each axis on its own Rayleigh range
    ``z_R = pi w0**2 / lambda``: the width grows to ``w0 sqrt(1 + (z / z_R)**2)``, the
    field takes the curvature ``exp(+i pi x**2 / (lambda R))`` with ``R = z + z_R**2 / z``,
    and each mode the Gouy phase ``exp(-i (m + 1/2) atan(z / z_R))``. The signs are those
    of :func:`apply_defocus_phase`, which this curvature approaches far from the waist,
    and the normalization follows the width, so every mode keeps unit power. A focus too
    small to sample on the probe grid is no obstacle, since nothing is propagated.

    A warning is logged when the curvature aliases on the probe grid, judged as
    :func:`apply_defocus_phase` judges it over the pixels whose amplitude is at least
    *significant_amplitude_ratio* times the peak, at the steeper of the two axes'
    curvatures.

    Raises:
        ValueError: if either waist is not positive.
    """
    if beam_waist_x_m <= 0.0 or beam_waist_y_m <= 0.0:
        raise ValueError(
            f'Hermite-Gauss waists must be positive (got {beam_waist_x_m}, {beam_waist_y_m}).'
        )

    width_x_m, inverse_radius_x_per_m, gouy_x_rad = _gaussian_beam_axis(
        beam_waist_x_m,
        photon_wavelength_m=photon_wavelength_m,
        defocus_distance_m=defocus_distance_m,
    )
    width_y_m, inverse_radius_y_per_m, gouy_y_rad = _gaussian_beam_axis(
        beam_waist_y_m,
        photon_wavelength_m=photon_wavelength_m,
        defocus_distance_m=defocus_distance_m,
    )

    coords = geometry.get_transverse_coordinates()
    u = math.sqrt(2.0) * coords.x_m / width_x_m
    v = math.sqrt(2.0) * coords.y_m / width_y_m
    array = numpy.zeros_like(u, dtype=complex)

    for mode in polynomial:
        norm = _hermite_gauss_norm(mode.order_x, width_x_m) * _hermite_gauss_norm(
            mode.order_y, width_y_m
        )
        gouy_rad = (mode.order_x + 0.5) * gouy_x_rad + (mode.order_y + 0.5) * gouy_y_rad
        array += norm * numpy.exp(-1j * gouy_rad) * mode(u, v)

    # exp(-x**2 / w**2) is exp(-u**2 / 2) in the scaled coordinate.
    array *= numpy.exp(-0.5 * (u * u + v * v))
    pixel_geometry = geometry.get_pixel_geometry()

    if defocus_distance_m != 0.0:
        curvature_rad = (PI / photon_wavelength_m) * (
            numpy.square(coords.x_m) * inverse_radius_x_per_m
            + numpy.square(coords.y_m) * inverse_radius_y_per_m
        )
        # A Gaussian beam is exact at any Fresnel number, so only the aliasing check
        # applies; a zero minimum Fresnel number switches the other one off.
        _warn_about_defocus_sampling(
            numpy.abs(array),
            coords,
            pixel_geometry,
            wavelength_defocus_m2=photon_wavelength_m
            / max(abs(inverse_radius_x_per_m), abs(inverse_radius_y_per_m)),
            significant_amplitude_ratio=significant_amplitude_ratio,
            min_fresnel_number=0.0,
        )
        array *= numpy.exp(1j * curvature_rad)

    return Probe(array=array, pixel_geometry=pixel_geometry)


def _random_phase_shift_axis(rng: numpy.random.Generator, size: int) -> ComplexArrayType:
    a = rng.uniform() - 0.5
    b = (size - 1 - 2 * numpy.arange(size)) / size
    return numpy.exp(1j * PI * a * b)


def _gram_schmidt(rows: ComplexArrayType, *, dependence_floor: float) -> ComplexArrayType:
    """Orthonormalize *rows* in their original order by modified Gram-Schmidt.

    Unlike an SVD basis for the same span, this keeps row k paired with input row k, so a
    caller that attached meaning to the ordering -- a mode index, an eigenvalue -- still
    has it afterward. There is deliberately no column pivoting: it would sharpen rank
    detection at the cost of reordering the rows, which is the one property this exists
    to provide.

    A row is dropped to zero when the part of it orthogonal to its predecessors falls
    below *dependence_floor* times its own length. The comparison has to be relative: a
    dependent row leaves a residual that is roundoff rather than zero, so an absolute
    test against zero accepts it, scales it to unit length, and returns a vector of pure
    noise that is not orthogonal to anything.

    Each row is projected twice. One pass loses orthogonality in proportion to the
    conditioning of the input; the second restores it to roundoff, which holds even for
    inputs conditioned at the limit of the format.

    Returns double precision whatever it is given.
    """
    # Work at full precision with every row scaled to unit peak. numpy.linalg.norm sums
    # squares without guarding the exponent, so a row far from unit scale sends both
    # norms below to zero or to infinity and the row is then misread as dependent. The
    # scaling cancels out: the test below is a ratio of two norms of the same row, and
    # the rows that come back are normalized.
    work = rows.astype(numpy.complex128, copy=True)
    peak = numpy.abs(work).max(axis=-1, keepdims=True)
    work = numpy.divide(work, peak, out=numpy.zeros_like(work), where=peak > 0.0)

    orthonormal_rows = numpy.zeros_like(work)

    for k in range(work.shape[0]):
        residual = work[k].copy()
        original_norm = numpy.linalg.norm(residual)

        for _ in range(2):
            for j in range(k):
                residual -= numpy.vdot(orthonormal_rows[j], residual) * orthonormal_rows[j]

        norm = numpy.linalg.norm(residual)

        if norm > dependence_floor * original_norm:
            orthonormal_rows[k] = residual / norm
        else:
            logger.warning('Dropping an incoherent mode that is dependent on its predecessors!')

    return orthonormal_rows


class ProbeModeDecayType(IntEnum):
    """How power falls off across a sequence of incoherent probe modes."""

    NONE = auto()
    """All power in the first mode; every later mode gets none."""
    POLYNOMIAL = auto()
    """Mode n carries ``(n + 1) ** log2(decay_ratio)`` of the first mode's power."""
    EXPONENTIAL = auto()
    """Mode n carries ``decay_ratio ** n`` of the first mode's power."""

    def get_weights(self, num_modes: int, decay_ratio: float) -> Sequence[float]:
        """Return unnormalized relative power for *num_modes* modes.

        *decay_ratio* is the power of the second mode relative to the first, and must be
        positive for every type but :attr:`NONE`. A ratio of one makes the weights
        uniform; a ratio above one makes later modes outrank earlier ones.
        """
        match self:
            case ProbeModeDecayType.EXPONENTIAL:
                b = 1.0 / decay_ratio
                return [b**-n for n in range(num_modes)]
            case ProbeModeDecayType.POLYNOMIAL:
                b = math.log(decay_ratio) / math.log(2.0)
                return [(n + 1) ** b for n in range(num_modes)]
            case _:
                return [1.0] + [0.0] * (num_modes - 1)


def _validate_decay_ratio(decay_type: ProbeModeDecayType, decay_ratio: float) -> None:
    """Reject a decay ratio that would make the weights negative, infinite or undefined."""
    if decay_type is ProbeModeDecayType.NONE:
        return

    if not math.isfinite(decay_ratio) or decay_ratio <= 0.0:
        raise ValueError(f'Decay ratio must be positive and finite (got {decay_ratio})!')


def _probe_geometry(probe: Probe) -> ProbeGeometry:
    """Return the grid geometry a single probe occupies."""
    pixel_geometry = probe.get_pixel_geometry()
    return ProbeGeometry(
        width_px=probe.width_px,
        height_px=probe.height_px,
        pixel_width_m=pixel_geometry.width_m,
        pixel_height_m=pixel_geometry.height_m,
    )


class IncoherentModeStrategy(ABC):
    """Policy for the modes a probe gains when it is expanded.

    A strategy answers two questions: what shape the new modes take, and how power would
    divide across a mode sequence of a given length. Everything else -- preserving the
    modes a probe already carries, reconciling the count, dividing the power budget and
    orthogonalizing the result -- is the same for every strategy and belongs to
    :func:`generate_incoherent_probe_modes`.
    """

    @abstractmethod
    def get_imode_weights(self, num_imodes: int) -> RealArrayType:
        """Return unnormalized relative power for a sequence of *num_imodes* modes."""

    @abstractmethod
    def build_fill_imodes(self, probe: Probe, first_imode: int, num_fill: int) -> ComplexArrayType:
        """Return *num_fill* new mode shapes to occupy indices *first_imode* onward.

        The shapes are unweighted and need not be orthogonal, either to each other or to
        the modes *probe* already carries.
        """


class RandomPhaseRampStrategy(IncoherentModeStrategy):
    """Fill with copies of the dominant mode carrying random separable phase ramps.

    The new modes start with the dominant mode's amplitude structure and differ only by a
    random linear phase ramp in x and in y, which orthogonalization then spreads across
    the set. Nothing about the construction predicts how power should divide, so the
    weights come from a decay profile.
    """

    def __init__(
        self,
        rng: numpy.random.Generator,
        *,
        decay_type: ProbeModeDecayType = ProbeModeDecayType.EXPONENTIAL,
        decay_ratio: float = 0.5,
    ) -> None:
        _validate_decay_ratio(decay_type, decay_ratio)
        self._rng = rng
        self._decay_type = decay_type
        self._decay_ratio = decay_ratio

    def get_imode_weights(self, num_imodes: int) -> RealArrayType:
        return numpy.asarray(
            self._decay_type.get_weights(num_imodes, self._decay_ratio), dtype=float
        )

    def build_fill_imodes(self, probe: Probe, first_imode: int, num_fill: int) -> ComplexArrayType:
        array_in = probe.get_array()
        dominant_mode = array_in[0, :, :].astype(complex)

        return numpy.stack(
            [
                dominant_mode
                * numpy.outer(
                    _random_phase_shift_axis(self._rng, array_in.shape[-2]),
                    _random_phase_shift_axis(self._rng, array_in.shape[-1]),
                )
                for _ in range(num_fill)
            ]
        )


def _gaussian_schell_axis(beam_size_m: float, coherence_length_m: float) -> tuple[float, float]:
    """Return the coherent-mode envelope parameter c and the mode weight ratio r.

    Standard Gaussian-Schell algebra for one axis: with ``a = 1/(4 sigma^2)`` from the
    intensity width and ``b = 1/(2 xi^2)`` from the coherence length,
    ``c = sqrt(a^2 + 2ab)`` sets the envelope ``exp(-c x^2)`` of every eigenmode and
    ``r = b/(a + b + c)`` makes the eigenvalue spectrum the geometric series ``r^n``.
    Note c exceeds a whenever the beam is partially coherent, so each individual mode is
    narrower than the total intensity profile.
    """
    a = 1.0 / (4.0 * numpy.square(beam_size_m))
    b = 1.0 / (2.0 * numpy.square(coherence_length_m))
    c = numpy.sqrt(numpy.square(a) + 2.0 * a * b)
    return float(c), float(b / (a + b + c))


class GaussianSchellStrategy(IncoherentModeStrategy):
    """Fill with the Hermite-Gauss eigenmodes of a Gaussian-Schell source.

    The mode set is separable in x and y, so the two-dimensional weights are the outer
    product of the two per-axis geometric series and the strongest are kept. Unlike the
    other strategies the weights are predicted from the source rather than taken from a
    decay profile, which is the point of the model.

    Mode ``(m, n)`` is the dominant mode of the probe multiplied by
    ``H_m(x sqrt(2 c_x)) H_n(y sqrt(2 c_y))`` -- the Hermite factor of the eigenfunction
    without its Gaussian envelope, since the probe already carries an envelope of its
    own. That makes the construction exact when the probe's envelope is the
    ``exp(-c x^2)`` the model predicts, and a reasonable localized basis otherwise.

    The predicted spectrum describes this strategy's own eigenmodes. A probe that already
    carries modes keeps them, and they are not those, so the weights on the preserved
    indices become approximate whenever the input has more than one mode.
    """

    def __init__(
        self,
        *,
        beam_size_x_m: float,
        coherence_length_x_m: float,
        beam_size_y_m: float,
        coherence_length_y_m: float,
    ) -> None:
        for name, value in (
            ('beam_size_x_m', beam_size_x_m),
            ('coherence_length_x_m', coherence_length_x_m),
            ('beam_size_y_m', beam_size_y_m),
            ('coherence_length_y_m', coherence_length_y_m),
        ):
            if value <= 0.0:
                raise ValueError(f'{name} must be positive (got {value})!')

        self._envelope_x, self._ratio_x = _gaussian_schell_axis(beam_size_x_m, coherence_length_x_m)
        self._envelope_y, self._ratio_y = _gaussian_schell_axis(beam_size_y_m, coherence_length_y_m)

    def _get_strongest(self, num_imodes: int) -> tuple[list[tuple[int, int]], RealArrayType]:
        # Both per-axis series decrease in their own order, so the strongest num_imodes
        # products cannot involve an order at or beyond num_imodes on either axis.
        orders_x, orders_y = numpy.meshgrid(
            numpy.arange(num_imodes), numpy.arange(num_imodes), indexing='ij'
        )
        weights = numpy.power(self._ratio_x, orders_x) * numpy.power(self._ratio_y, orders_y)
        strongest = numpy.argsort(weights, axis=None, kind='stable')[::-1][:num_imodes]
        orders = [(int(orders_x.flat[i]), int(orders_y.flat[i])) for i in strongest]
        return orders, weights.flat[strongest]

    def get_imode_orders(self, num_imodes: int) -> list[tuple[int, int]]:
        """Return the Hermite order pair ``(m, n)`` backing each mode, strongest first."""
        return self._get_strongest(num_imodes)[0]

    def get_imode_weights(self, num_imodes: int) -> RealArrayType:
        return self._get_strongest(num_imodes)[1]

    def build_fill_imodes(self, probe: Probe, first_imode: int, num_fill: int) -> ComplexArrayType:
        array_in = probe.get_array()
        coords = _probe_geometry(probe).get_transverse_coordinates()
        x = coords.x_m * numpy.sqrt(2.0 * self._envelope_x)
        y = coords.y_m * numpy.sqrt(2.0 * self._envelope_y)
        dominant_mode = array_in[0, :, :].astype(complex)
        orders = self.get_imode_orders(first_imode + num_fill)[first_imode:]

        return numpy.stack(
            [
                dominant_mode * HermiteMode(1.0 + 0j, order_x, order_y)(x, y)
                for order_x, order_y in orders
            ]
        )


def _graded_polynomial_orders(num_orders: int) -> list[tuple[int, int]]:
    """Return *num_orders* polynomial order pairs, graded by increasing total degree.

    Every order of total degree d precedes every order of degree d + 1, so truncating
    the list keeps the lowest-degree terms: ``(0,0), (1,0), (0,1), (2,0), (1,1), (0,2)``.
    """
    orders: list[tuple[int, int]] = []
    degree = 0

    while len(orders) < num_orders:
        for order_x in range(degree, -1, -1):
            orders.append((order_x, degree - order_x))

            if len(orders) == num_orders:
                break

        degree += 1

    return orders


class ProbeMomentPolynomialStrategy(IncoherentModeStrategy):
    """Fill with damped polynomials scaled by the probe's own intensity moments.

    Alone among the strategies here, this one needs no physical parameters: it measures
    the intensity-weighted centroid and variance of the probe it is handed and uses that
    width to set its own length scale. The same call therefore suits any illumination --
    a focused optic, a pinhole, a back-propagated mean pattern -- without being told
    anything about how the probe was formed. The moments come from the incoherent sum of
    the probe's modes, which is the footprint the illumination actually covers.

    A fill mode is ``u**m * v**n`` times the dominant mode, where u and v are the
    transverse coordinates centered on the probe and expressed in units of its rms width,
    damped by a Gaussian of that same width. The polynomial factor alone would push each
    successive mode further into the tails; the damping holds the set inside the region
    the probe occupies. Orders are graded by total degree and skip the constant term,
    which would only reproduce the dominant mode.

    Weights come from a decay profile and depend on a mode's index, not its order, so
    when a count truncates part-way through a degree the surviving modes are not ranked
    among themselves by anything physical.

    *damping_width* scales the Gaussian in units of the probe's rms width; the default of
    one makes the first-order modes come out the same width as the dominant mode, while
    larger values damp less and let the higher orders spread.
    """

    def __init__(
        self,
        *,
        decay_type: ProbeModeDecayType = ProbeModeDecayType.EXPONENTIAL,
        decay_ratio: float = 0.5,
        damping_width: float = 1.0,
    ) -> None:
        _validate_decay_ratio(decay_type, decay_ratio)

        if damping_width <= 0.0:
            raise ValueError(f'Damping width must be positive (got {damping_width})!')

        self._decay_type = decay_type
        self._decay_ratio = decay_ratio
        self._damping_width = damping_width

    def get_imode_weights(self, num_imodes: int) -> RealArrayType:
        return numpy.asarray(
            self._decay_type.get_weights(num_imodes, self._decay_ratio), dtype=float
        )

    def build_fill_imodes(self, probe: Probe, first_imode: int, num_fill: int) -> ComplexArrayType:
        array_in = probe.get_array()
        pixel_geometry = probe.get_pixel_geometry()
        coords = _probe_geometry(probe).get_transverse_coordinates()

        # The plain intensity moments, with no filtering, thresholding or background
        # subtraction: the length scale of the distribution as given.
        moments = compute_intensity_moments(numpy.sum(intensity(array_in), axis=-3))

        if not moments.total > 0.0:
            raise ValueError('Cannot take moments of a probe with non-positive total intensity!')

        variance_x_m2 = moments.covariance_xx_px2 * pixel_geometry.width_m**2
        variance_y_m2 = moments.covariance_yy_px2 * pixel_geometry.height_m**2

        if not (variance_x_m2 > 0.0 and variance_y_m2 > 0.0):
            raise ValueError(
                'Probe intensity has no transverse extent on at least one axis, so it sets no '
                'length scale; a probe confined to a single row or column cannot seed '
                'polynomial modes.'
            )

        # Dimensionless offsets: a polynomial in meters would span tens of decades
        # between its lowest and highest order for no gain, since scaling a mode by a
        # constant leaves the orthogonalized result unchanged.
        u = (coords.x_m - moments.centroid_x_px * pixel_geometry.width_m) / math.sqrt(variance_x_m2)
        v = (coords.y_m - moments.centroid_y_px * pixel_geometry.height_m) / math.sqrt(
            variance_y_m2
        )
        damping = numpy.exp(
            -(numpy.square(u) + numpy.square(v)) / (2.0 * numpy.square(self._damping_width))
        )
        dominant_mode = array_in[0, :, :].astype(complex)
        orders = _graded_polynomial_orders(num_fill + 1)[1:]

        return numpy.stack(
            [
                numpy.power(u, order_x) * numpy.power(v, order_y) * dominant_mode * damping
                for order_x, order_y in orders
            ]
        )


def _spectral_axis(size: int, order: int) -> RealArrayType:
    """Return the FFT-ordered frequency indexes along one axis raised to *order*.

    The indexes are integers, which fixes each mode only up to a scale that the caller
    renormalizes. For an odd order the unpaired Nyquist bin of an even-length axis is
    zeroed: it has no sign, so keeping it would make the derivative of a field that is
    real in that direction come out complex.
    """
    frequency = numpy.fft.fftfreq(size) * size
    values = numpy.power(frequency, order)

    if order % 2 == 1 and size % 2 == 0:
        values[size // 2] = 0.0

    return values


class ProbeDerivativeStrategy(IncoherentModeStrategy):
    """Fill with spatial derivatives of the dominant mode, the modes that scan jitter makes.

    A probe displaced by a small random offset ``d`` is ``P(r - d) ~ P - d . grad P``, so
    positional vibration during an exposure adds incoherent power along the first
    derivatives of the dominant mode, and larger excursions reach the higher ones. A fill
    mode is the derivative ``d^(m+n) P / dx^m dy^n``, taken exactly by multiplying the
    dominant mode's spectrum by ``kx^m ky^n``. Orders are graded by total degree and skip
    the constant term, which would only reproduce the dominant mode. Circular products
    ``(kx + i ky)^a (kx - i ky)^b`` span the same space within each degree, so they would
    change the basis but not what orthogonalization keeps.

    This is the Fourier counterpart of :class:`ProbeMomentPolynomialStrategy`, whose
    real-space polynomials correspond to derivatives in angle: source size and angular
    jitter rather than positional jitter.

    Weights come from a decay profile, as nothing in the construction predicts how power
    divides among the orders.
    """

    def __init__(
        self,
        *,
        decay_type: ProbeModeDecayType = ProbeModeDecayType.EXPONENTIAL,
        decay_ratio: float = 0.5,
    ) -> None:
        _validate_decay_ratio(decay_type, decay_ratio)
        self._decay_type = decay_type
        self._decay_ratio = decay_ratio

    def get_imode_weights(self, num_imodes: int) -> RealArrayType:
        return numpy.asarray(
            self._decay_type.get_weights(num_imodes, self._decay_ratio), dtype=float
        )

    def build_fill_imodes(self, probe: Probe, first_imode: int, num_fill: int) -> ComplexArrayType:
        dominant_mode = probe.get_array()[0, :, :].astype(complex)
        height_px, width_px = dominant_mode.shape
        spectrum = numpy.fft.fft2(dominant_mode)
        orders = _graded_polynomial_orders(num_fill + 1)[1:]

        return numpy.stack(
            [
                numpy.fft.ifft2(
                    spectrum
                    * _spectral_axis(height_px, order_y)[:, numpy.newaxis]
                    * _spectral_axis(width_px, order_x)[numpy.newaxis, :]
                )
                for order_x, order_y in orders
            ]
        )


DEFAULT_INCOHERENT_MODE_STRATEGY = ProbeMomentPolynomialStrategy()
"""The strategy :func:`generate_incoherent_probe_modes` uses when none is named."""


def _split_imode_budget(
    profile: RealArrayType, measured: RealArrayType, num_existing: int
) -> RealArrayType:
    """Divide the power budget between preserved modes and newly built ones.

    The new modes take the share the strategy's profile puts on their indices; the modes
    the probe arrived with divide the rest in the proportions they arrived with, so a
    converged mixed state keeps its character instead of being flattened onto a profile
    that was never meant to describe it.
    """
    normalized_profile = profile / numpy.sum(profile)
    fill_budget = float(numpy.sum(normalized_profile[num_existing:]))

    weights = numpy.empty_like(normalized_profile)
    weights[:num_existing] = measured * (1.0 - fill_budget)
    weights[num_existing:] = normalized_profile[num_existing:]
    return weights


def _measured_imode_powers(probe: Probe) -> RealArrayType:
    """Return each existing mode's share of the probe's intensity, summing to one."""
    powers = numpy.asarray(
        [
            probe.get_incoherent_mode_relative_power(imode)
            for imode in range(probe.num_incoherent_modes)
        ],
        dtype=float,
    )
    total = numpy.sum(powers)

    if total <= 0.0:
        return numpy.full(len(powers), 1.0 / len(powers))

    return powers / total


def generate_incoherent_probe_modes(
    probe: Probe,
    num_imodes: int,
    *,
    strategy: IncoherentModeStrategy = DEFAULT_INCOHERENT_MODE_STRATEGY,
    orthogonalize: bool = True,
    mode_dependence_floor: float = 1.0e-8,
) -> Probe:
    """Return *probe* carried onto a sequence of *num_imodes* mutually incoherent modes.

    Modes the probe already carries are kept, in order, and *strategy* supplies only the
    shortfall; asking for fewer modes than the probe has keeps the strongest. Either way
    the probe's total power is unchanged, because the number of modes used to represent a
    beam is a modeling choice while its illumination is not.

    Preserved modes keep the share of the power they arrived with, and the new modes
    divide the share the strategy's profile assigns to their indices.

    *mode_dependence_floor* is the fraction of its own length a mode's orthogonal part
    must keep to be retained; raising it discards marginally independent modes sooner.
    """
    if num_imodes < 1:
        raise ValueError(f'Mode count must be at least one (got {num_imodes})!')

    array_in = probe.get_array()

    if numpy.isnan(array_in).any():
        logger.warning('Probe without incoherent modes contains NaN values!')
        return probe

    num_existing = array_in.shape[-3]
    measured = _measured_imode_powers(probe)

    if num_imodes < num_existing:
        strongest = numpy.argsort(measured, kind='stable')[::-1][:num_imodes]
        array_out = array_in[strongest, :, :].astype(complex)
        weights: RealArrayType = measured[strongest] / numpy.sum(measured[strongest])
    else:
        array_out = array_in.astype(complex)
        num_fill = num_imodes - num_existing

        if num_fill > 0:
            fill = strategy.build_fill_imodes(probe, num_existing, num_fill)
            array_out = numpy.concatenate([array_out, fill.astype(complex)])

        weights = _split_imode_budget(
            strategy.get_imode_weights(num_imodes), measured, num_existing
        )

    if orthogonalize and num_imodes > 1:
        array_out_shape = array_out.shape
        array_out = _gram_schmidt(
            array_out.reshape(num_imodes, -1), dependence_floor=mode_dependence_floor
        ).reshape(array_out_shape)

    if array_out.shape[-3] != len(weights):
        raise ValueError(
            f'Built {array_out.shape[-3]} incoherent mode(s) against {len(weights)} '
            'weight(s); the two must agree.'
        )

    if numpy.isnan(array_out).any():
        logger.warning('Probe with incoherent modes contains NaN values!')
        return probe

    # A mode the orthogonalization dropped cannot carry power, so its share goes back to
    # the modes that survived rather than leaving the probe dimmer than it arrived.
    surviving = numpy.asarray(
        [numpy.sum(intensity(values)) > 0.0 for values in array_out], dtype=bool
    )

    if not surviving.any():
        logger.warning('Every incoherent mode was dropped; keeping the probe unchanged!')
        return probe

    weights = numpy.where(surviving, weights, 0.0)
    weights = weights / numpy.sum(weights)
    imode_intensity = numpy.sum(intensity(array_in)) * weights

    for imode, intensity_out in enumerate(imode_intensity):
        intensity_in = numpy.sum(intensity(array_out[imode, :, :]))

        if intensity_in > 0.0:
            array_out[imode, :, :] *= numpy.sqrt(intensity_out / intensity_in)

    return Probe(
        array=array_out.astype(array_in.dtype),
        pixel_geometry=probe.get_pixel_geometry(),
    )


def generate_coherent_probe_modes(
    rng: numpy.random.Generator,
    probe: Probe,
    *,
    num_cmodes: int,
    num_positions: int,
    small_value: float = 1.0e-6,
    normalize_cmodes: bool = True,
) -> ProbeEnsemble:
    """Build an OPR ProbeEnsemble with *num_cmodes* coherent modes and random weights.

    The weights hold one row per probe position, so *num_positions* is the length of
    the product's position sequence, duplicates and surplus points included. Pairing
    rows with diffraction patterns is left to the index matcher, which conditions them
    as it does the coordinates.
    """
    opr_weights: RealArrayType | None = None

    if num_cmodes > 1:
        opr_weights = small_value * rng.normal(size=(num_positions, num_cmodes))
        opr_weights[:, 0] = 1.0

    array_in = probe.get_array()

    # Initialize every OPR mode (and its incoherent modes) with normalized Gaussian
    # random noise, then overwrite the main OPR mode with the input probe.
    array_out_shape = (num_cmodes, *array_in.shape)
    array_out = (rng.normal(size=array_out_shape) + 1j * rng.normal(size=array_out_shape)).astype(
        array_in.dtype
    )

    if normalize_cmodes:
        rms = numpy.sqrt(numpy.mean(intensity(array_out), axis=(-2, -1), keepdims=True))
        array_out /= rms

    array_out[0, :, :, :] = array_in[:, :, :]

    return ProbeEnsemble(
        array=array_out,
        opr_weights=opr_weights,
        pixel_geometry=probe.get_pixel_geometry(),
    )
