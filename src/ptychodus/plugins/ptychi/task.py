"""The pty-chi task boundary: options serialization plus the task run loop.

This module is SAFE TO IMPORT anywhere. It pulls ``ptychi.api`` in for the
options dataclasses, which imports torch for its type annotations but acquires
no CUDA context. :func:`reconstruct_with_ptychi` is the only place in the
ptychodus tree that instantiates ``ptychi.api.task.PtychographyTask``, which is
what acquires one, and the import of that class is deferred to call time so the
module itself stays context-free.

Wire format
-----------

:func:`dump_task_options` emits ``options.get_dict()`` as a bare JSON object.
pty-chi stamps every options dict -- the top-level one and each nested one --
with its own ``options_class_name``, so the payload names the class that
wrote it and :func:`load_task_options` can pick the right algorithm-specific
subclass (``DMOptions``, ``LSQMLOptions``, ...) without a side-channel argument.

That JSON is for transport between processes, where nothing reads it. The
options file a run leaves behind is YAML instead, written by
:func:`dump_task_options_yaml`, because it is meant to be read and edited.
Both encode the same ``get_dict()`` payload and both load through
:func:`load_task_options_from_mapping`, so the class stamp selects the subclass either
way.

That stamp is what keeps PIE, ePIE and rPIE apart. Their dicts are otherwise
identical -- ``EPIEReconstructorOptions`` and ``RPIEReconstructorOptions`` add
no fields over ``PIEReconstructorOptions`` -- so without it the three could
swap for each other silently and run a different algorithm.

:meth:`load_from_dict` is called with ``strict=True``, which checks the stamp
of every nested options object against the field it is being loaded into, so a
payload assembled from mismatched parts raises instead of loading quietly.
"""

from __future__ import annotations

import copy
import json
import logging
import math
from collections.abc import Iterator, Sequence
from typing import Any

import numpy
import yaml

import ptychi.api
from ptychi.api import NearFieldPropagators, ObjectPosOriginCoordsMethods
from ptychi.api.options.task import PtychographyTaskOptions

from ptychodus.api.constants import TWO_PI_J, format_length
from ptychodus.api.geometry import ImageExtent, PixelGeometry
from ptychodus.api.object import Object, ObjectPosition
from ptychodus.api.probe import ProbeEnsemble
from ptychodus.api.probe_positions import ProbePosition, ProbePositionSequence
from ptychodus.api.product import LossValue, Product
from ptychodus.api.propagate import (
    ExitWavePropagation,
    compute_detector_pixel_geometry,
    compute_minimum_sampled_extent,
    compute_sampling_numbers,
)
from ptychodus.api.reconstruct import (
    ReconstructInput,
    ReconstructOutput,
    warn_if_propagation_regime_disagrees,
)
from ptychodus.api.typing import BooleanArrayType, ComplexArrayType, RealArrayType

logger = logging.getLogger(__name__)

__all__ = [
    'align_task_options_with_product',
    'dump_task_options',
    'dump_task_options_yaml',
    'load_task_options',
    'load_task_options_from_mapping',
    'reconstruct_with_ptychi',
    'verify_exit_wave_propagation',
]


def dump_task_options(options: PtychographyTaskOptions) -> str:
    """Serialize a fully-built options object for transport to a child process.

    ``get_dict`` stamps the dict with ``options_class_name``, which is what lets
    PIE/ePIE/rPIE (which share a serialized field set) survive the round-trip as
    the correct subclass.
    """
    return json.dumps(options.get_dict())


def dump_task_options_yaml(options: PtychographyTaskOptions) -> str:
    """Serialize a fully-built options object as the YAML a run leaves behind.

    The same ``get_dict()`` payload :func:`dump_task_options` writes as JSON,
    including the ``options_class_name`` stamp that identifies the algorithm.
    ``sort_keys=False`` keeps pty-chi's own field order; alphabetizing would
    scatter each nested options block's fields for a file meant to be read.

    The payload goes through the JSON encoder on the way, because ``get_dict``
    hands back live Python objects that ``safe_dump`` will not represent:
    pty-chi's ``StrEnum`` members, and a tuple of them under
    ``probe_position_options.affine_transform_constraint``. ``json.dumps``
    already renders both -- a ``StrEnum`` is a ``str``, a tuple is an array --
    so decoding its output yields plain scalars, lists and dicts. Normalizing
    through the wire format rather than teaching a dumper about each type also
    means the two encodings cannot drift: whatever one writes, so does the
    other.
    """
    return yaml.safe_dump(json.loads(dump_task_options(options)), sort_keys=False)


def load_task_options_from_mapping(options_dict: Any) -> PtychographyTaskOptions:
    """Rebuild an options object from a decoded payload, whatever encoded it.

    ``options_class_name`` selects the algorithm-specific subclass.
    ``load_from_dict`` then resolves nested options through that subclass's
    declared field annotations, so no algorithm-specific field is silently
    dropped, and ``strict=True`` rejects a payload whose nested stamps disagree
    with the fields they are being loaded into.
    """
    if not isinstance(options_dict, dict):
        raise ValueError(f'Expected a mapping of options; got {type(options_dict).__name__}!')

    try:
        options_class_name = options_dict['options_class_name']
    except KeyError:
        raise ValueError('Options are missing "options_class_name"!') from None

    # pty-chi stamps the class name but offers no dict-to-options factory of its
    # own, so resolve it here. Going through ``ptychi.api``, which exports every
    # ``PtychographyTaskOptions`` subclass, means a pty-chi release that adds an
    # algorithm needs no change on this side, and the subclass test rejects both
    # an unknown name and an arbitrary attribute that happens to match one.
    options_cls = getattr(ptychi.api, options_class_name, None)

    if not isinstance(options_cls, type) or not issubclass(options_cls, PtychographyTaskOptions):
        raise ValueError(f'Unknown pty-chi options class "{options_class_name}"!')

    options = options_cls()
    options.load_from_dict(options_dict, strict=True)
    return options


def load_task_options(text: str) -> PtychographyTaskOptions:
    """Rebuild the options object that :func:`dump_task_options` serialized."""
    return load_task_options_from_mapping(json.loads(text))


def _initial_opr_mode_weights(probe: ProbeEnsemble) -> RealArrayType | None:
    """Return the probe's OPR weights, or all weight on the primary mode.

    A single-mode probe without weights returns ``None``, leaving pty-chi to fill in
    its default of ones, the same starting weights.
    """
    opr_weights = probe.get_opr_weights_or_none()

    if opr_weights is not None:
        return opr_weights

    if probe.num_coherent_modes == 1:
        return None

    initial_weights = numpy.zeros((probe.num_coherent_modes))
    initial_weights[0] = 1.0
    return initial_weights


def _differs(lhs: Any, rhs: Any) -> bool:
    """Compare two option values, reading an equal list and tuple as the same.

    ``position_origin_coords`` and ``slice_spacings_m`` are typed ``list |
    tuple``, so a bare ``!=`` would call ``[0.0, 0.0]`` and ``(0.0, 0.0)`` a
    change. Numbers compare exactly: the question is whether the caller supplied
    a different value, and a tolerance would only hide genuine disagreement
    between two products.
    """
    if isinstance(lhs, (list, tuple)) and isinstance(rhs, (list, tuple)):
        return list(lhs) != list(rhs)

    return bool(lhs != rhs)


def _overwrite(options: Any, name: str, value: Any) -> None:
    """Write `value` onto `options.name`, logging what changed.

    Warns only when the caller had expressed an intent that disagrees, i.e. the
    old value was neither pty-chi's default nor the value being written.
    """
    options_cls = type(options)
    old = getattr(options, name)
    setattr(options, name, value)
    # Read back rather than reusing `value`: pty-chi's mode='before' validators
    # normalize array-likes to lists, so both the log line and the comparison
    # below see the stored form and an ndarray does not warn against itself.
    new = getattr(options, name)
    logger.debug('%s.%s: %r -> %r', options_cls.__name__, name, old, new)

    # Defaults come off a throwaway instance rather than ``dataclasses.fields``:
    # pty-chi declares its constrained scalars with ``PydanticField(...)``, whose
    # ``.default`` is a ``FieldInfo`` and not the value -- and it does so
    # inconsistently, so the field route cannot be used uniformly. Construction
    # costs ~100 us against the eight writes one alignment performs.
    default = getattr(options_cls(), name)

    if _differs(old, default) and _differs(old, new):
        logger.warning(
            '%s.%s was %r but the product requires %r; overwriting.',
            options_cls.__name__,
            name,
            old,
            new,
        )


def _align_probe_pixel_geometry(
    aligned: PtychographyTaskOptions,
    product: Product,
    object_geometry: PixelGeometry,
    rel_tol: float = 1e-9,
) -> None:
    """Describe the product's probe sampling on `aligned.probe_options`.

    pty-chi inherits the object value for each probe pixel field left at
    ``None``, and it decides whether to resample by comparing pixel sizes rather
    than by testing for ``None``. Writing ``None`` when the two agree therefore
    both states the intent and keeps the no-resampling fast path.

    Width and aspect ratio are inherited independently upstream, so they are
    tested independently here.

    Pixel sizes agreeing to within `rel_tol` name the same sampling. A product
    round-tripped through HDF5 stores the probe and object geometries
    independently, so an exact comparison would let float noise engage pty-chi's
    Fourier resampling for what is physically an unresampled grid.
    """
    try:
        probe_geometry = product.probes.get_pixel_geometry()
    except ValueError:
        logger.debug('Product carries no probe pixel geometry; probe sampling follows the object.')
        return

    probe_options = aligned.probe_options

    probe_width_m = probe_geometry.width_m
    _overwrite(
        probe_options,
        'pixel_size_m',
        None
        if math.isclose(probe_width_m, object_geometry.width_m, rel_tol=rel_tol)
        else probe_width_m,
    )

    probe_aspect_ratio = probe_geometry.get_aspect_ratio()
    _overwrite(
        probe_options,
        'pixel_size_aspect_ratio',
        None
        if math.isclose(probe_aspect_ratio, object_geometry.get_aspect_ratio(), rel_tol=rel_tol)
        else probe_aspect_ratio,
    )


def _raise_pad_for_shift(
    task_options: PtychographyTaskOptions, near_field_pad_for_shift: int
) -> None:
    """Raise `pad_for_shift` from pty-chi's default for an angular-spectrum reconstruction.

    Unlike the product-derived fields beside it, this is a tunable with no formula
    behind it, so a value the caller chose is left alone and only the default is
    replaced.
    """
    forward_model_options = task_options.reconstructor_options.forward_model_options
    current = forward_model_options.pad_for_shift

    if current != 0:
        logger.debug("pad_for_shift is %d; leaving the caller's value alone.", current)
        return

    forward_model_options.pad_for_shift = near_field_pad_for_shift
    logger.info(
        'Raised pad_for_shift to %d for an angular-spectrum product. Set it explicitly, or '
        'pass near_field_pad_for_shift, to use a different value.',
        near_field_pad_for_shift,
    )


def _get_ptychi_probe_pixel_geometry(task_options: PtychographyTaskOptions) -> PixelGeometry:
    """The probe pitch pty-chi propagates on: the probe's as the options state it, each field
    left at ``None`` inheriting the object's."""
    object_options = task_options.object_options
    height_m, width_m = task_options.probe_options.get_pixel_size_m(
        object_options.pixel_size_m, object_options.pixel_size_aspect_ratio
    )
    return PixelGeometry(width_m=width_m, height_m=height_m)


def _detector_response(
    parameters: ReconstructInput, *, flat_field_floor: float
) -> tuple[tuple[RealArrayType, RealArrayType] | None, BooleanArrayType]:
    """pty-chi's detector response map for *parameters*, and its valid-pixel mask.

    pty-chi models ``intensity * gain + offset``, which is ptychodus's own model of an
    uncorrected pattern: the gain is the flat field and the offset the background, each
    ones or zeros when the patterns carry none, and no map at all when they carry
    neither. Both are on the pattern grid in the centered order ptychodus stores, which
    pty-chi shifts itself when it shifts the patterns. pty-chi requires a positive gain,
    so a flat-field pixel at or below *flat_field_floor* -- the one detector corrections
    mark bad when dividing -- takes a gain of one and leaves the valid-pixel mask, which
    otherwise excludes the bad pixels.
    """
    valid_pixel_mask = numpy.logical_not(parameters.bad_pixels)

    if parameters.flat_field is None and parameters.background is None:
        return None, valid_pixel_mask

    shape = valid_pixel_mask.shape

    if parameters.flat_field is None:
        gain = numpy.ones(shape)
    else:
        flat_field = numpy.nan_to_num(numpy.asarray(parameters.flat_field, dtype=float))
        responsive = flat_field > flat_field_floor
        gain = numpy.where(responsive, flat_field, 1.0)
        valid_pixel_mask = numpy.logical_and(valid_pixel_mask, responsive)

    if parameters.background is None:
        offset = numpy.zeros(shape)
    else:
        offset = numpy.nan_to_num(numpy.asarray(parameters.background, dtype=float))

    return (gain, offset), valid_pixel_mask


def _get_binning_factor(task_options: PtychographyTaskOptions) -> int:
    return int(
        task_options.reconstructor_options.forward_model_options.simulated_intensity_binning_factor
    )


def _get_binning_offset_px(task_options: PtychographyTaskOptions) -> float:
    """How far pty-chi's binned detector pixel lies past the one ptychodus centres, in
    wave-grid samples.

    pty-chi bins in its propagator's output order, each ``U x U`` block opening at the
    zero frequency (Fraunhofer) or the grid centre (the near-field propagators), so the
    block centre lies ``(U - 1) / 2`` samples beyond it. A detector pixel is centred on
    the beam axis.
    """
    return (_get_binning_factor(task_options) - 1) / 2


def _is_angular_spectrum(task_options: PtychographyTaskOptions) -> bool:
    forward_model_options = task_options.reconstructor_options.forward_model_options
    return bool(
        math.isfinite(task_options.data_options.free_space_propagation_distance_m)
        and forward_model_options.near_field_propagator == NearFieldPropagators.ANGULAR_SPECTRUM
    )


def _get_binning_phase_ramp(
    task_options: PtychographyTaskOptions, height_px: int, width_px: int
) -> ComplexArrayType | None:
    """The probe phase ramp that centres pty-chi's binned detector, or None if none is needed.

    Under Fraunhofer and the Fresnel transform the detector samples the Fourier transform of
    the exit wave, so displacing it by :func:`_get_binning_offset_px` samples is a linear
    phase across the exit wave, which the probe carries. Multiplying a probe by this ramp
    moves it into pty-chi's frame, and by its conjugate back. The Fresnel transform at a
    negative distance reverses its Fourier exponent, and with it the ramp. The angular
    spectrum shifts instead; see :func:`_get_binning_position_offset_px`.
    """
    offset_px = _get_binning_offset_px(task_options)

    if offset_px == 0.0 or _is_angular_spectrum(task_options):
        return None

    if task_options.data_options.free_space_propagation_distance_m < 0.0:
        offset_px = -offset_px

    y = (numpy.arange(height_px) - height_px // 2) / height_px
    x = (numpy.arange(width_px) - width_px // 2) / width_px
    return numpy.exp(TWO_PI_J * offset_px * numpy.add.outer(y, x))


def _get_binning_position_offset_px(task_options: PtychographyTaskOptions) -> float:
    """The object-pixel offset that keeps an angular-spectrum object registered under binning.

    The angular spectrum is shift invariant, so pty-chi's displaced detector pixel shifts
    the exit wave by :func:`_get_binning_offset_px` wave-grid samples, which are object
    pixels here. pty-chi cuts patch pixel ``r`` from object pixel ``c - (N - 1) / 2 + r``,
    so positions that much smaller leave the object where it was; the probe takes up the
    shift. Zero for the other propagations, whose detector displacement is a phase.
    """
    if not _is_angular_spectrum(task_options):
        return 0.0

    return _get_binning_offset_px(task_options)


def _to_ptychi_positions_px(
    x_px: RealArrayType,
    y_px: RealArrayType,
    probes: ProbeEnsemble,
    *,
    binning_offset_px: float = 0.0,
) -> tuple[RealArrayType, RealArrayType]:
    """Object-pixel positions of the beam axis, in the frame pty-chi places probes in.

    ptychodus puts the probe's beam axis, pixel ``N // 2``, on a position; pty-chi puts
    the probe's midpoint ``(N - 1) / 2`` there, and the axis lies ``axis_offset`` past
    it. pty-chi's absolute centre is ``positions + position_origin_coords``, and the
    options carry the offset as that origin, so the positions handed over are the axis
    less twice the offset: the absolute centre is then the midpoint, the axis lands on
    the position, and pty-chi's integer snap, ``positions.round() + origin``, cuts the
    patch at the corner ``axis - N // 2`` whatever the position's parity.

    *binning_offset_px*, from :func:`_get_binning_position_offset_px`, is subtracted
    besides.
    """
    return (
        x_px - 2 * probes.axis_offset_x_px - binning_offset_px,
        y_px - 2 * probes.axis_offset_y_px - binning_offset_px,
    )


def _from_ptychi_positions_px(
    x_px: RealArrayType,
    y_px: RealArrayType,
    probes: ProbeEnsemble,
    *,
    binning_offset_px: float = 0.0,
) -> tuple[RealArrayType, RealArrayType]:
    """The inverse of :func:`_to_ptychi_positions_px`."""
    return (
        x_px + 2 * probes.axis_offset_x_px + binning_offset_px,
        y_px + 2 * probes.axis_offset_y_px + binning_offset_px,
    )


def align_task_options_with_product(
    task_options: PtychographyTaskOptions,
    product: Product,
    *,
    near_field_pad_for_shift: int = 50,
) -> PtychographyTaskOptions:
    """Return a copy of `task_options` whose product-derived fields agree with `product`.

    This is the single source of truth for which pty-chi options describe the
    ptychodus product rather than user settings. Everything it writes is either
    a value read off `product` or the position-origin convention that
    :func:`reconstruct_with_ptychi` relies on when it maps probe positions to
    object pixels.

    `task_options` is not modified, so a caller can compare before against
    after::

        aligned = align_task_options_with_product(options, product)
        before, after = dump_task_options(options), dump_task_options(aligned)

    ``get_dict`` strips the task-data arrays, so that pair is a readable diff of
    the settings alone. The copy is deep: a caller that has attached task arrays
    to the options pays to duplicate them, though no in-ptychodus path does.

    `free_space_propagation_distance_m` follows the product's declared exit-wave
    propagation: infinite for Fraunhofer, which pty-chi runs as a plain FFT; the lab-frame
    detector distance for the Fresnel transform, whose probe keeps its curvature; and the
    demagnified detector distance for the angular spectrum, which propagates in the
    equivalent parallel-beam geometry. A caller-supplied distance that disagrees is
    overwritten with a warning, as any other product-derived field would be. A Fraunhofer
    product whose geometry needs the Fresnel transform warns separately and is not
    corrected. `near_field_propagator` names the declared propagator, which pty-chi then
    runs. `simulated_intensity_binning_factor` is the caller's: a product built for a
    factor ``U`` has a probe ``U`` times the patterns
    (:meth:`ptychodus.api.probe.ProbeGeometry.from_detector`). Whether the product is
    sampled for its propagator, and built for the factor, is checked where the patterns
    are at hand, by :func:`verify_exit_wave_propagation`.

    Two more options follow the propagation, and they are different kinds of thing.
    `fft_shift` is product-derived in both directions: ptychodus stores patterns with
    the DC component centered, so Fraunhofer must roll it to the corner the plain FFT
    puts it at, while the Fresnel transform and the angular spectrum are centered in and
    out and must not be rolled at all. Neither is a choice, so both are overwritten the
    way the distance is.

    `pad_for_shift` is a tunable rather than a fact about the product. An
    angular-spectrum bright-field probe wants a positive value and there is no formula
    for it, so a caller's choice is never clobbered: it is raised to
    `near_field_pad_for_shift` only when it is still at pty-chi's default of zero. Pass
    that keyword to use a different value.

    The probe pixel fields are written from the product's probe pixel geometry
    by :func:`_align_probe_pixel_geometry`, which leaves them ``None`` -- pty-chi
    then inherits the object values -- whenever the two samplings agree. A
    product whose probe carries no pixel geometry leaves them untouched.

    Per-field pydantic validation runs on each assignment, so a degenerate
    product (`pixel_size_m` must be > 0, `probe_power` >= 0) raises
    ``ValidationError`` from here rather than from the options constructor.
    """
    aligned = copy.deepcopy(task_options)
    metadata = product.metadata
    object_geometry = product.object_.get_pixel_geometry()

    object_options = aligned.object_options
    _overwrite(object_options, 'pixel_size_m', object_geometry.width_m)
    _overwrite(object_options, 'pixel_size_aspect_ratio', object_geometry.get_aspect_ratio())

    # pty-chi types slice spacings as a serializable list, not an ndarray. Test
    # length rather than truthiness: a product read back from HDF5 carries an
    # ndarray, and `if array` raises for every length but one.
    slice_spacings_m = product.object_.layer_spacing_m
    _overwrite(
        object_options,
        'slice_spacings_m',
        [float(spacing) for spacing in slice_spacings_m] if len(slice_spacings_m) > 0 else None,
    )

    # ptychodus hands pty-chi probe positions already mapped to 0-based object pixel
    # indices, and pty-chi computes `positions_pxind = positions + position_origin_coords`
    # -- the default of SUPPORT would add half the object shape to every position. The
    # origin carries the probe's axis offset instead; see `_to_ptychi_positions_px`.
    _overwrite(
        object_options,
        'determine_position_origin_coords_by',
        ObjectPosOriginCoordsMethods.SPECIFIED,
    )
    _overwrite(
        object_options,
        'position_origin_coords',
        [product.probes.axis_offset_y_px, product.probes.axis_offset_x_px],
    )

    _overwrite(aligned.data_options, 'wavelength_m', metadata.photon_wavelength_m)

    exit_wave_propagation = metadata.exit_wave_propagation

    # The angular spectrum propagates in the equivalent parallel-beam geometry, so a cone
    # beam contributes its demagnified distance; without a focusing optic the
    # magnification is 1 and this is the detector distance unchanged. The Fresnel
    # transform propagates the lab-frame distance, its probe carrying the focus curvature.
    # pty-chi refuses a near-field propagator at an infinite distance.
    if exit_wave_propagation is ExitWavePropagation.FRAUNHOFER:
        propagation_distance_m = math.inf
        near_field_propagator = NearFieldPropagators.UNSELECTED
    elif exit_wave_propagation is ExitWavePropagation.FRESNEL_TRANSFORM:
        propagation_distance_m = metadata.detector_distance_m
        near_field_propagator = NearFieldPropagators.FRESNEL_TRANSFORM
    else:
        propagation_distance_m = metadata.detector_distance_m / metadata.magnification
        near_field_propagator = NearFieldPropagators.ANGULAR_SPECTRUM

    _overwrite(aligned.data_options, 'free_space_propagation_distance_m', propagation_distance_m)

    forward_model_options = aligned.reconstructor_options.forward_model_options
    _overwrite(forward_model_options, 'near_field_propagator', near_field_propagator)

    # Fraunhofer compares against a plain FFT, whose DC sits at a corner; the Fresnel
    # transform and the angular spectrum are centered, with no DC corner to roll to.
    _overwrite(
        aligned.data_options,
        'fft_shift',
        exit_wave_propagation is ExitWavePropagation.FRAUNHOFER,
    )

    if exit_wave_propagation.is_near_field:
        _raise_pad_for_shift(aligned, near_field_pad_for_shift)

    warn_if_propagation_regime_disagrees(product)

    _overwrite(aligned.probe_options.power_constraint, 'probe_power', metadata.probe_photon_count)

    _align_probe_pixel_geometry(aligned, product, object_geometry)

    return aligned


def _format_pitch(pixel_geometry: PixelGeometry) -> str:
    return f'{format_length(pixel_geometry.width_m)} x {format_length(pixel_geometry.height_m)}'


def verify_exit_wave_propagation(
    task_options: PtychographyTaskOptions,
    parameters: ReconstructInput,
    *,
    pitch_rel_tol: float = 1.0e-6,
    sampling_rel_tol: float = 1.0e-12,
) -> None:
    """Raise unless the product is consistent with, and sampled for, its declared propagation.

    pty-chi has no detector pitch: it propagates the probe grid with the propagator
    :func:`align_task_options_with_product` selected, and sums ``U x U`` blocks of the
    simulated intensity for a `simulated_intensity_binning_factor` ``U``. Three checks hold
    that grid to the patterns.

    First, for ``U`` above one, the probe must be exactly ``U`` times the patterns, the
    grid :meth:`ptychodus.api.probe.ProbeGeometry.from_detector` builds for the factor.

    Second, given the detector pitch of the patterns, the pitch the declaration implies for
    the probe grid (:func:`ptychodus.api.propagate.compute_detector_pixel_geometry`) must
    match it within *pitch_rel_tol*. A mismatch means the object pitch belongs to another
    propagation -- a declaration changed after the arrays were built, say. It raises for
    the Fresnel transform and the angular spectrum, and only warns for Fraunhofer.

    Third, for the Fresnel transform and the angular spectrum, every sampling number
    (:func:`ptychodus.api.propagate.compute_sampling_numbers`) must reach one, within
    *sampling_rel_tol*; below it the propagator undersamples the detector plane.

    Degenerate geometry is left to the reconstruction to report.
    """
    product = parameters.product
    metadata = product.metadata
    exit_wave_propagation = metadata.exit_wave_propagation
    probe_geometry = product.probes.get_geometry()
    binning_factor = _get_binning_factor(task_options)

    if binning_factor > 1:
        pattern_height_px, pattern_width_px = parameters.diffraction_patterns.shape[-2:]
        binned_width_px = binning_factor * pattern_width_px
        binned_height_px = binning_factor * pattern_height_px

        if (probe_geometry.width_px, probe_geometry.height_px) != (
            binned_width_px,
            binned_height_px,
        ):
            raise ValueError(
                f'With simulated_intensity_binning_factor {binning_factor}, the probe of '
                f'product "{metadata.name}" must be {binning_factor} times the '
                f'{pattern_width_px}x{pattern_height_px} px patterns, '
                f'{binned_width_px}x{binned_height_px} px, but it is '
                f'{probe_geometry.width_px}x{probe_geometry.height_px} px. Prepare the product '
                'with this options document so that its probe is built on that grid.'
            )

    # The detector the probe grid simulates, U times finer than the patterns.
    extent = ImageExtent(
        width_px=probe_geometry.width_px // binning_factor,
        height_px=probe_geometry.height_px // binning_factor,
    )
    wavelength_m = metadata.photon_wavelength_m
    detector_distance_m = metadata.detector_distance_m
    magnification = metadata.magnification

    try:
        implied_pixel_geometry = compute_detector_pixel_geometry(
            _get_ptychi_probe_pixel_geometry(task_options),
            extent,
            exit_wave_propagation=exit_wave_propagation,
            wavelength_m=wavelength_m,
            detector_distance_m=detector_distance_m,
            magnification=magnification,
            binning_factor=binning_factor,
        )
    except ZeroDivisionError:
        logger.debug('Product geometry is degenerate; skipping the propagation check.')
        return

    logger.debug(
        'The declared %s propagation implies a %s detector pitch.',
        exit_wave_propagation.value,
        _format_pitch(implied_pixel_geometry),
    )
    detector_pixel_geometry = parameters.detector_pixel_geometry

    if detector_pixel_geometry is not None and not (
        math.isclose(
            implied_pixel_geometry.width_m, detector_pixel_geometry.width_m, rel_tol=pitch_rel_tol
        )
        and math.isclose(
            implied_pixel_geometry.height_m,
            detector_pixel_geometry.height_m,
            rel_tol=pitch_rel_tol,
        )
    ):
        message = (
            f'The object pitch of product "{metadata.name}" implies a detector pitch of '
            f'{_format_pitch(implied_pixel_geometry)} under its declared '
            f'{exit_wave_propagation.value} propagation, but the patterns have '
            f'{_format_pitch(detector_pixel_geometry)}.'
        )

        if exit_wave_propagation is ExitWavePropagation.FRAUNHOFER:
            logger.warning(message)
        else:
            raise ValueError(message)

    if exit_wave_propagation is ExitWavePropagation.FRAUNHOFER:
        return

    sampled_pixel_geometry = (
        implied_pixel_geometry if detector_pixel_geometry is None else detector_pixel_geometry
    )

    try:
        sampling_numbers = compute_sampling_numbers(
            sampled_pixel_geometry,
            extent,
            exit_wave_propagation=exit_wave_propagation,
            wavelength_m=wavelength_m,
            detector_distance_m=detector_distance_m,
            magnification=magnification,
            binning_factor=binning_factor,
        )
    except ZeroDivisionError:
        logger.debug('Product geometry is degenerate; skipping the sampling check.')
        return

    least_sampling_number = min(sampling_numbers)

    if least_sampling_number >= 1.0 or math.isclose(
        least_sampling_number, 1.0, rel_tol=sampling_rel_tol
    ):
        return

    minimum_extent = compute_minimum_sampled_extent(
        sampled_pixel_geometry,
        extent,
        exit_wave_propagation=exit_wave_propagation,
        wavelength_m=wavelength_m,
        detector_distance_m=detector_distance_m,
        magnification=magnification,
        binning_factor=binning_factor,
        rel_tol=sampling_rel_tol,
    )
    remedies = [
        f'bin the patterns by at least {math.ceil(1.0 / least_sampling_number)}, at the cost '
        'of resolution',
        f'crop them to at least {minimum_extent.width_px // binning_factor} x '
        f'{minimum_extent.height_px // binning_factor} pixels, if the detector has them',
    ]

    if exit_wave_propagation.is_near_field:
        fresnel_sampling_number = min(
            compute_sampling_numbers(
                sampled_pixel_geometry,
                extent,
                exit_wave_propagation=ExitWavePropagation.FRESNEL_TRANSFORM,
                wavelength_m=wavelength_m,
                detector_distance_m=detector_distance_m,
                magnification=magnification,
                binning_factor=binning_factor,
            )
        )

        if fresnel_sampling_number >= 1.0:
            remedies.append(
                'declare Fresnel-transform propagation, if the illumination fits within the '
                f'detector, whose sampling number is {fresnel_sampling_number:.3g} here'
            )

    raise ValueError(
        f'The declared {exit_wave_propagation.value} propagation of product '
        f'"{metadata.name}" is undersampled on this grid: its sampling numbers are '
        f'{sampling_numbers[0]:.3g} (width) and {sampling_numbers[1]:.3g} (height), and both '
        f'must reach 1. To fix it, {"; or ".join(remedies)}.'
    )


def _recover_layer_spacing_m(task: Any, object_in: Object) -> Sequence[float]:
    """Return the slice spacings the task ended with, falling back to the ones it started with.

    pty-chi can optimize slice spacings, but its readback API covers only the object,
    probe, positions and OPR weights, so the optimized values are reachable only through
    the task's own object. That is private structure and has churned before, so every
    failure here degrades to the input spacing rather than propagating: a stale thickness
    is a cosmetic loss, whereas a wrong-length one would make the Object constructor
    raise.
    """
    num_spacings = object_in.num_layers - 1

    if num_spacings < 1:
        return list(object_in.layer_spacing_m)

    try:
        spacing_m = [float(value) for value in task.object.slice_spacings.data.detach().cpu()]
    except (AttributeError, TypeError, RuntimeError, ValueError) as exc:
        logger.warning(
            'Could not read slice spacings back from pty-chi (%s); keeping the input '
            'spacing. Any slice-spacing optimization is not reflected in the output.',
            exc,
        )
        return list(object_in.layer_spacing_m)

    if len(spacing_m) != num_spacings:
        logger.warning(
            'pty-chi returned %d slice spacing(s) for a %d-layer object; keeping the input '
            'spacing.',
            len(spacing_m),
            object_in.num_layers,
        )
        return list(object_in.layer_spacing_m)

    return spacing_m


def reconstruct_with_ptychi(
    parameters: ReconstructInput,
    task_options: PtychographyTaskOptions,
    num_sync_epochs: int,
    *,
    flat_field_floor: float = 1.0e-3,
) -> Iterator[ReconstructOutput]:
    """Instantiate ``PtychographyTask`` and yield a ``ReconstructOutput`` every
    ``num_sync_epochs`` epochs. The ``PtychographyTask`` import is deferred to
    call time so importing this module does not acquire a GPU context.

    A background and flat field the patterns carry uncorrected become pty-chi's detector
    response, ``intensity * gain + offset``; see :func:`_detector_response`, which
    *flat_field_floor* is passed to.

    With a `simulated_intensity_binning_factor` ``U`` above one, pty-chi's binned detector
    pixel lies ``(U - 1) / 2`` wave-grid samples off the beam axis
    (:func:`_get_binning_offset_px`). Under Fraunhofer and the Fresnel transform the probe
    crosses with the compensating phase ramp both ways, so it comes back without one.
    Under the angular spectrum the positions cross offset instead, which keeps the object
    registered to them, and the probe comes back translated by that offset."""
    from ptychi.api.task import PtychographyTask

    # A hand-built options object that skipped alignment. pty-chi neither validates
    # NaN nor warns -- both of its near-field guards test `< inf`, which NaN fails --
    # so the only other symptom would be a NaN loss on the first epoch.
    if math.isnan(task_options.data_options.free_space_propagation_distance_m):
        raise ValueError(
            'free_space_propagation_distance_m is NaN; call '
            'align_task_options_with_product() before reconstructing.'
        )

    verify_exit_wave_propagation(task_options, parameters)

    num_epochs = task_options.reconstructor_options.num_epochs
    product_in = parameters.product
    object_in = product_in.object_
    object_geometry = object_in.get_geometry()

    # The probe crosses unscaled both ways: ptychodus and pty-chi both hold it in photons
    # per pixel, and pty-chi's propagators preserve that sum, so the probe-power target is
    # the probe photon count alignment wrote.
    response_map, valid_pixel_mask = _detector_response(
        parameters, flat_field_floor=flat_field_floor
    )

    # pty-chi stores probe positions in object pixel units; ptychodus stores
    # them in meters. The output path below applies the inverse mapping.
    binning_position_offset_px = _get_binning_position_offset_px(task_options)
    position_x_px, position_y_px = _to_ptychi_positions_px(
        object_geometry.map_probe_positions_to_object_x_px(product_in.probe_positions),
        object_geometry.map_probe_positions_to_object_y_px(product_in.probe_positions),
        product_in.probes,
        binning_offset_px=binning_position_offset_px,
    )

    probe_data = product_in.probes.get_array()
    binning_phase_ramp = _get_binning_phase_ramp(task_options, *probe_data.shape[-2:])

    if binning_phase_ramp is not None:
        probe_data = probe_data * binning_phase_ramp

    # Task data goes in as keyword arguments; passing it through the *Options
    # objects still works but is deprecated and warns per field.
    task = PtychographyTask(
        task_options,
        diffraction_data=parameters.diffraction_patterns,
        object_data=object_in.get_array(),
        probe_data=probe_data,
        probe_position_x_px=position_x_px,
        probe_position_y_px=position_y_px,
        opr_mode_weights_data=_initial_opr_mode_weights(product_in.probes),
        valid_pixel_mask=valid_pixel_mask,
        detector_response_map=response_map,
    )

    with task:
        epoch = 0

        task_reconstructor = task.reconstructor

        if task_reconstructor is None:
            raise RuntimeError('Task reconstructor is None!')

        loss_tracker = task_reconstructor.loss_tracker

        while epoch < num_epochs:
            step_epochs = min(num_sync_epochs, num_epochs - epoch)
            task.run(step_epochs)

            losses: list[LossValue] = list()
            epoch_array = loss_tracker.table['epoch'].to_numpy()
            loss_array = loss_tracker.table['loss'].to_numpy()

            for e, loss in zip(epoch_array.flat, loss_array.flat):
                losses.append(LossValue(epoch=e, value=loss.item()))

            object_out = Object(
                array=numpy.array(task.get_data_to_cpu('object', as_numpy=True)),
                layer_spacing_m=_recover_layer_spacing_m(task, object_in),
                pixel_geometry=object_in.get_pixel_geometry(),
                center=object_in.get_center(),
            )
            probe_array: ComplexArrayType = numpy.array(
                task.get_data_to_cpu('probe', as_numpy=True), dtype=complex
            )

            if binning_phase_ramp is not None:
                probe_array *= numpy.conj(binning_phase_ramp)

            probe_out = ProbeEnsemble(
                array=probe_array,
                opr_weights=numpy.array(task.get_data_to_cpu('opr_mode_weights', as_numpy=True)),
                pixel_geometry=product_in.probes.get_pixel_geometry(),
            )

            corrected_position_x_px, corrected_position_y_px = _from_ptychi_positions_px(
                numpy.asarray(task.get_probe_positions_x(as_numpy=True), dtype=numpy.float64),
                numpy.asarray(task.get_probe_positions_y(as_numpy=True), dtype=numpy.float64),
                product_in.probes,
                binning_offset_px=binning_position_offset_px,
            )
            corrected_probe_positions: list[ProbePosition] = list()

            for uncorrected_point, pos_x_px, pos_y_px in zip(
                product_in.probe_positions, corrected_position_x_px, corrected_position_y_px
            ):
                object_point = ObjectPosition(
                    index=uncorrected_point.index,
                    x_px=float(pos_x_px),
                    y_px=float(pos_y_px),
                )
                probe_position = object_geometry.map_coordinates_object_to_probe(object_point)
                corrected_probe_positions.append(probe_position)

            product = Product(
                metadata=product_in.metadata,
                probe_positions=ProbePositionSequence(corrected_probe_positions),
                probes=probe_out,
                object_=object_out,
                losses=losses,
            )

            epoch += step_epochs

            yield ReconstructOutput(product=product, progress=epoch, progress_goal=num_epochs)
