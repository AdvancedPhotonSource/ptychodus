"""The ptychographic forward model on an object canvas, and how well an object fits the data.

``S_jk`` places incoherent mode ``k`` of the probe at position ``j``, multiplies it into
the object's patch and propagates it to the detector with ``D``. :class:`ForwardModel`
holds the placements, the detector corrections and ``D`` with its adjoint for patterns
already paired with positions; :class:`ShiftedProbeStack` supplies the placed probe
modes, and :class:`FoldedFresnelTransform` or :class:`PropagatorPair` the products with
``D``. :func:`measure_amplitude_fit` measures how well an object predicts the measured
amplitudes with the probe as given, and :func:`fit_object_scale` the scale of an object
that predicts them best.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from functools import partial
import logging
import math

import numpy
from scipy.fft import fft2, fftshift, ifft2, ifftshift, set_workers

from .assemble import AssembledDiffractionData, DetectorCorrections
from .diffraction import DiffractionPatterns
from .geometry import ImageExtent
from .object import Object, ObjectGeometry
from .patch import (
    compute_patch_pixel_indexes,
    resolve_probe_patch_bounds_on,
    shift_probe_onto_patches,
)
from .probe import PatchBounds, ProbeEnsemble, pair_opr_weights
from .probe_positions import ProbePosition, ProbePositionSequence, pair_positions_with_indexes
from .propagate import (
    AngularSpectrumPropagator,
    ExitWavePropagation,
    FresnelTransformPropagator,
    Propagator,
    PropagatorParameters,
    build_exit_wave_propagator,
)
from .typing import BooleanArrayType, ComplexArrayType, IntegerArrayType, RealArrayType

__all__ = [
    'AmplitudeFit',
    'ForwardModel',
    'FoldedFresnelTransform',
    'PairedScan',
    'PropagatorPair',
    'ShiftedProbeStack',
    'compute_probe_consistency',
    'fit_object_scale',
    'measure_amplitude_fit',
    'measure_corrected_intensities',
    'pair_with_patterns',
    'prepare_forward_model',
    'split_into_chunks',
    'warn_if_probe_inconsistent',
]

logger = logging.getLogger(__name__)


def measure_corrected_intensities(
    chunk: slice,
    *,
    patterns: DiffractionPatterns,
    pattern_rows: IntegerArrayType,
    corrections: DetectorCorrections,
) -> RealArrayType:
    """The paired patterns of *chunk*, corrected for the detector maps, in double precision."""
    return numpy.asarray(corrections.apply(patterns[pattern_rows[chunk]]), dtype=numpy.float64)


class PropagatorPair:
    """The detector propagator ``D`` and its adjoint, for any regime.

    Applies ``D^H diag(w) D`` for a weighted product, and predicts ``sum_k |D w_k|^2``,
    through the two propagators as they are.
    """

    def __init__(self, forward: Propagator, backward: Propagator) -> None:
        self._forward = forward
        self._backward = backward

    def prepare_probes(self, shifted: ComplexArrayType) -> ComplexArrayType:
        return shifted

    def prepare_weights(self, weights: RealArrayType) -> RealArrayType:
        return weights

    def apply(self, exit_waves: ComplexArrayType, weights: RealArrayType) -> ComplexArrayType:
        return self._backward.propagate(weights * self._forward.propagate(exit_waves))

    def predict_intensities(self, exit_waves: ComplexArrayType) -> RealArrayType:
        """``sum_k |D w_k|^2`` of prepared exit waves ``(n, modes, height, width)``."""
        return numpy.sum(numpy.square(numpy.abs(self._forward.propagate(exit_waves))), axis=1)


class FoldedFresnelTransform:
    """A Fresnel-transform ``D`` as one FFT pair per wave, its phases folded away.

    Applies ``D^H diag(w) D`` for a weighted product, and predicts ``sum_k |D w_k|^2``.
    The output-plane phase cancels against the real weights and the shifts commute with
    the convolution left between them, so only the input-plane phase ``B`` remains: it
    is folded into the probes once, as the weights are into FFT order.
    """

    def __init__(self, propagator: FresnelTransformPropagator) -> None:
        self._input_plane_phase = propagator.get_input_plane_phase()

    def prepare_probes(self, shifted: ComplexArrayType) -> ComplexArrayType:
        return shifted * self._input_plane_phase

    def prepare_weights(self, weights: RealArrayType) -> RealArrayType:
        return ifftshift(weights, axes=(-2, -1))

    def apply(self, exit_waves: ComplexArrayType, weights: RealArrayType) -> ComplexArrayType:
        return ifft2(weights * fft2(exit_waves))

    def predict_intensities(self, exit_waves: ComplexArrayType) -> RealArrayType:
        """``sum_k |D w_k|^2`` of prepared exit waves ``(n, modes, height, width)``: the
        output-plane phase and the transform's centering are unit modulus, so only the
        input-plane phase the probes carry, the order and the unitary normalization
        remain."""
        height, width = exit_waves.shape[-2:]
        intensities = numpy.sum(numpy.square(numpy.abs(fft2(exit_waves))), axis=1)
        return fftshift(intensities, axes=(-2, -1)) / (height * width)


class ShiftedProbeStack:
    """The probe shifted onto every placement, computed once and kept or per request.

    *probes* holds one probe for every placement, or, with OPR weights, one weight row per
    placement, in placement order, mixing the dominant incoherent mode of each as
    :meth:`~ptychodus.api.probe.ProbeEnsemble.get_probe` mixes it. Chunks bound the
    working memory of the shift either way. *prepare* maps every shifted stack before it
    is kept or returned, in single precision, which costs eight bytes a pixel and mode for
    every placement kept and halves the cost of every wave computed from it.
    """

    def __init__(
        self,
        probes: ProbeEnsemble,
        bounds: Sequence[PatchBounds],
        chunks: Sequence[slice],
        *,
        prepare: Callable[[ComplexArrayType], ComplexArrayType],
        cached: bool,
    ) -> None:
        self._modes = probes.get_array()[0]
        self._basis = probes.get_opr_basis()
        self._weights = probes.get_opr_weights_or_none()
        self._bounds = bounds
        self._prepare = prepare
        self._cached = (
            numpy.concatenate([self._shift(chunk) for chunk in chunks]) if cached else None
        )

    def _place(self, chunk: slice) -> ComplexArrayType:
        if self._weights is None:
            return self._modes

        placed = numpy.repeat(self._modes[numpy.newaxis], len(self._weights[chunk]), axis=0)
        placed[:, 0] = numpy.tensordot(self._weights[chunk], self._basis, axes=1)
        return placed

    def _shift(self, chunk: slice) -> ComplexArrayType:
        shifted = shift_probe_onto_patches(self._place(chunk), self._bounds[chunk])
        return self._prepare(shifted).astype(numpy.complex64)

    def get(self, chunk: slice) -> ComplexArrayType:
        """The shifted modes of the placements in *chunk*, ``(n, modes, height, width)``."""
        if self._cached is None:
            return self._shift(chunk)
        else:
            return self._cached[chunk]


@dataclass(frozen=True)
class AmplitudeFit:
    """How well an object predicts the measured amplitudes, and the scale that fits best."""

    residual: float
    """``1 - (sum a m)^2 / (sum a^2 sum m^2)`` over the predicted amplitudes ``a`` and the
    measured ``m``: the misfit left after the best scale, relative to the data's power.
    Infinite when either the prediction or the data holds no signal."""
    scale: float
    """``sum a m / sum a^2``, the factor on the object that minimizes ``sum ||m - s a||^2``
    with the probe as given. Not a number when either holds no signal."""


def measure_amplitude_fit(
    estimate: ComplexArrayType,
    *,
    intensities: Callable[[slice], RealArrayType],
    chunks: Sequence[slice],
    bounds: Sequence[PatchBounds],
    geometry: ObjectGeometry,
    probes: ShiftedProbeStack,
    propagation: PropagatorPair | FoldedFresnelTransform,
    good_pixels: BooleanArrayType,
) -> AmplitudeFit:
    """Fit the amplitudes the canvas *estimate* predicts to the measured ones, over the good pixels.

    ``|S_j O|`` is the amplitude *estimate* predicts at placement ``j``, summed over the
    modes in quadrature, through the detector propagator the *propagation* applies;
    ``sqrt(y_j)`` is the measured amplitude of the corrected intensities. The fitted scale
    is in the units the probe is in, since the propagator is unitary.
    """
    canvas = numpy.ravel(estimate)
    bad_pixels = numpy.logical_not(good_pixels)
    cross = model_power = data_power = 0.0

    for chunk in chunks:
        pixel_indexes = compute_patch_pixel_indexes(bounds[chunk], geometry)
        values = canvas[pixel_indexes].astype(numpy.complex64)
        exit_waves = probes.get(chunk) * values[:, numpy.newaxis]
        predicted = numpy.sqrt(
            propagation.predict_intensities(exit_waves)[:, ~bad_pixels], dtype=numpy.float64
        )
        measured = numpy.sqrt(
            numpy.maximum(intensities(chunk)[:, ~bad_pixels], 0.0), dtype=numpy.float64
        )
        cross += float(numpy.sum(predicted * measured))
        model_power += float(numpy.sum(numpy.square(predicted)))
        data_power += float(numpy.sum(numpy.square(measured)))

    if not (model_power > 0.0 and data_power > 0.0):
        return AmplitudeFit(residual=math.inf, scale=math.nan)

    # With s = cross / model_power fitted, the misfit is data_power - cross^2 / model_power.
    return AmplitudeFit(
        residual=max(1.0 - cross * cross / (model_power * data_power), 0.0),
        scale=cross / model_power,
    )


def _build_propagator_pair(
    parameters: PropagatorParameters, *, exit_wave_propagation: ExitWavePropagation
) -> tuple[Propagator, Propagator]:
    """The detector propagator of the multislice forward model, and its adjoint.

    The forward propagator is the one the declaration names
    (:func:`ptychodus.api.propagate.build_exit_wave_propagator`): the Fresnel transform onto
    the reciprocal grid, or the angular spectrum on the object grid. The adjoint is the
    same propagator over the negated distance: the exact inverse of a single-FFT
    propagator, which is unitary, and the conjugate transfer function of the angular
    spectrum, which is its adjoint with or without the evanescent cutoff.
    """
    backward_parameters = replace(
        parameters, propagation_distance_m=-parameters.propagation_distance_m
    )
    forward = build_exit_wave_propagator(exit_wave_propagation, parameters)

    if isinstance(forward, AngularSpectrumPropagator):
        return forward, AngularSpectrumPropagator(backward_parameters)

    return forward, FresnelTransformPropagator(backward_parameters)


@dataclass(frozen=True)
class ForwardModel:
    """The patterns' forward model on an object canvas: the paired placements, the detector
    corrections, and the detector propagator with its adjoint."""

    bounds: Sequence[PatchBounds]
    """Each paired position's patch on the canvas, in pattern order."""
    corrections: DetectorCorrections
    """The background and flat field the patterns still carry, both applied."""
    good_pixels: BooleanArrayType
    """The detector pixels that take part: not bad, and usable under the corrections."""
    forward: Propagator
    """The detector propagator the declaration names."""
    backward: Propagator
    """Its adjoint, the same propagator over the negated distance."""

    def build_propagation(self) -> PropagatorPair | FoldedFresnelTransform:
        """``D^H diag(w) D`` and ``sum_k |D w_k|^2`` for this propagator: the folded
        Fresnel transform, one FFT pair per wave, or the propagator and its adjoint."""
        if isinstance(self.forward, FresnelTransformPropagator):
            return FoldedFresnelTransform(self.forward)

        return PropagatorPair(self.forward, self.backward)


def prepare_forward_model(
    geometry: ObjectGeometry,
    paired_positions: Sequence[ProbePosition],
    paired_probes: ProbeEnsemble,
    *,
    bad_pixels: BooleanArrayType,
    background: RealArrayType | None,
    flat_field: RealArrayType | None,
    pattern_extent: ImageExtent,
    photon_wavelength_m: float,
    propagation_distance_m: float,
    exit_wave_propagation: ExitWavePropagation,
) -> ForwardModel:
    """The forward model of patterns already paired row for row with *paired_positions*.

    The positions, and the OPR weight rows of *paired_probes* when it has them, are in the
    patterns' order; nothing is paired here.

    Raises:
        ValueError: if Fresnel-transform propagation has no distance, the probe's pixels
            differ from the object's or its extent from the patterns', the OPR weights do
            not have one row per position, or a patch leaves the canvas.
    """
    if not exit_wave_propagation.is_near_field and propagation_distance_m == 0.0:
        raise ValueError('Fresnel-transform propagation requires a nonzero distance!')

    pixel_geometry = geometry.get_pixel_geometry()
    probe_pixel_geometry = paired_probes.get_pixel_geometry()

    if not (
        math.isclose(probe_pixel_geometry.width_m, pixel_geometry.width_m, rel_tol=1e-6)
        and math.isclose(probe_pixel_geometry.height_m, pixel_geometry.height_m, rel_tol=1e-6)
    ):
        raise ValueError(
            f'Probe pixels ({probe_pixel_geometry}) differ from object pixels'
            f' ({pixel_geometry}); resample the probe onto the object grid first.'
        )

    probe_geometry = paired_probes.get_geometry()
    probe_extent_px = (probe_geometry.height_px, probe_geometry.width_px)
    pattern_extent_px = (pattern_extent.height_px, pattern_extent.width_px)

    if pattern_extent_px != probe_extent_px:
        raise ValueError(
            f'Patterns of shape {pattern_extent_px} do not match the {probe_extent_px} probe!'
        )

    num_opr_positions = paired_probes.num_opr_positions

    if num_opr_positions is not None and num_opr_positions != len(paired_positions):
        raise ValueError(
            f'The probe carries OPR weights for {num_opr_positions} probe position(s)'
            f' but {len(paired_positions)} pair with the patterns!'
        )

    corrections = DetectorCorrections(
        background=background,
        flat_field=flat_field,
        subtract_background=True,
        divide_flat_field=True,
    )
    forward, backward = _build_propagator_pair(
        PropagatorParameters(
            wavelength_m=photon_wavelength_m,
            width_px=probe_geometry.width_px,
            height_px=probe_geometry.height_px,
            pixel_width_m=probe_pixel_geometry.width_m,
            pixel_height_m=probe_pixel_geometry.height_m,
            propagation_distance_m=propagation_distance_m,
        ),
        exit_wave_propagation=exit_wave_propagation,
    )
    return ForwardModel(
        bounds=resolve_probe_patch_bounds_on(probe_geometry, paired_positions, geometry),
        corrections=corrections,
        good_pixels=numpy.logical_not(corrections.apply_to_bad_pixels(bad_pixels)),
        forward=forward,
        backward=backward,
    )


@dataclass(frozen=True)
class PairedScan:
    """The patterns that pair with probe positions, their positions, and the probe paired
    with them, all row for row."""

    pattern_rows: IntegerArrayType
    """The rows of the pattern stack that pair, in order."""
    positions: ProbePositionSequence
    """Each paired pattern's position."""
    probes: ProbeEnsemble
    """The probe, its OPR weight rows, when it has them, paired as the positions are."""


def pair_with_patterns(
    indexes: IntegerArrayType, probe_positions: Iterable[ProbePosition], probes: ProbeEnsemble
) -> PairedScan:
    """Pair the patterns of *indexes* with probe positions and the probe's OPR weights.

    Positions pair by index as :func:`~ptychodus.api.probe_positions.pair_positions_with_indexes`
    pairs them, and OPR weight rows as :func:`~ptychodus.api.probe.pair_opr_weights` pairs
    them, so a pattern outside the range of position indexes is left out of both.

    Raises:
        ValueError: when no position pairs with any pattern, or the OPR weights do not have
            one row per position.
    """
    position_sequence = ProbePositionSequence(list(probe_positions))
    paired, positions = pair_positions_with_indexes(
        indexes, position_sequence, what='diffraction pattern'
    )
    return PairedScan(
        pattern_rows=numpy.flatnonzero(paired),
        positions=positions,
        probes=pair_opr_weights(probes, position_sequence.get_indexes(), indexes),
    )


def split_into_chunks(num_rows: int, max_rows_per_chunk: int) -> list[slice]:
    """Consecutive slices of at most *max_rows_per_chunk* rows covering *num_rows*."""
    return [
        slice(begin, min(begin + max_rows_per_chunk, num_rows))
        for begin in range(0, num_rows, max_rows_per_chunk)
    ]


def _correlate(a: RealArrayType, b: RealArrayType) -> float:
    """Pearson's correlation of *a* and *b*; zero when either is constant."""
    a = a - numpy.mean(a)
    b = b - numpy.mean(b)
    denominator = float(numpy.linalg.norm(a) * numpy.linalg.norm(b))
    return float(numpy.sum(a * b)) / denominator if denominator > 0.0 else 0.0


def compute_probe_consistency(
    mean_pattern: RealArrayType, predicted: RealArrayType, good_pixels: BooleanArrayType
) -> float:
    """Pearson's correlation over the good pixels between the mean corrected pattern and
    the far-field intensity the probe alone predicts; zero when either is constant."""
    return _correlate(mean_pattern[good_pixels], predicted[good_pixels])


def warn_if_probe_inconsistent(
    consistency: float, *, minimum: float, logger: logging.Logger = logger
) -> None:
    """Log the probe's consistency with the mean pattern, and warn below *minimum*, through
    *logger*, by default this module's."""
    logger.debug(f'The probe predicts the mean pattern with correlation {consistency:.3f}.')

    if consistency < minimum:
        logger.warning(
            f'The probe predicts the mean diffraction pattern poorly (correlation'
            f' {consistency:.2f}), so the spectral refinement follows its errors; an'
            ' average-pattern probe at the measured defocus reproduces it.'
        )


def fit_object_scale(
    object_: Object,
    assembled_data: AssembledDiffractionData,
    probe_positions: Iterable[ProbePosition],
    *,
    probes: ProbeEnsemble,
    photon_wavelength_m: float,
    propagation_distance_m: float,
    exit_wave_propagation: ExitWavePropagation,
    max_patterns_per_chunk: int = 64,
    workers: int = -1,
) -> AmplitudeFit:
    """Fit the scale of *object_* that best predicts the measured amplitudes with *probes* as given.

    The fitted :attr:`AmplitudeFit.scale` ``s`` minimizes
    ``sum_j ||sqrt(y_j) - |S_j (s O)|||^2`` over the good pixels of every pattern, where
    ``S_j`` places the probe at position ``j``, multiplies it into the object's flattened
    layers and propagates it to the detector, and ``y_j`` is the pattern corrected for any
    background or flat field it still carries. Patterns pair with positions by index, and
    OPR weights with them as the positions do. Multiplying a single-layer object by ``s``
    makes it consistent with the probe's photon count, as a warm start from it needs. One
    forward pass over every pattern, batched over `max_patterns_per_chunk` at once, with
    `workers` FFT threads as :func:`scipy.fft.set_workers` takes them.

    Raises:
        ValueError: if `max_patterns_per_chunk` is below one, no position pairs with any
            pattern, :func:`prepare_forward_model` refuses the geometry, or the
            object or the data predicts no signal.
    """
    if max_patterns_per_chunk < 1:
        raise ValueError('Chunks must hold at least one pattern!')

    geometry = object_.get_geometry()
    patterns = assembled_data.get_patterns()
    scan = pair_with_patterns(numpy.asarray(assembled_data.get_indexes()), probe_positions, probes)
    height_px, width_px = patterns.shape[-2:]
    forward_model = prepare_forward_model(
        geometry,
        scan.positions,
        scan.probes,
        bad_pixels=assembled_data.get_bad_pixels(),
        background=assembled_data.get_background(),
        flat_field=assembled_data.get_flat_field(),
        pattern_extent=ImageExtent(width_px=width_px, height_px=height_px),
        photon_wavelength_m=photon_wavelength_m,
        propagation_distance_m=propagation_distance_m,
        exit_wave_propagation=exit_wave_propagation,
    )
    propagation = forward_model.build_propagation()
    chunks = split_into_chunks(scan.pattern_rows.size, max_patterns_per_chunk)

    with set_workers(workers):
        fit = measure_amplitude_fit(
            object_.get_layers_flattened(),
            intensities=partial(
                measure_corrected_intensities,
                patterns=patterns,
                pattern_rows=scan.pattern_rows,
                corrections=forward_model.corrections,
            ),
            chunks=chunks,
            bounds=forward_model.bounds,
            geometry=geometry,
            probes=ShiftedProbeStack(
                scan.probes,
                forward_model.bounds,
                chunks,
                prepare=propagation.prepare_probes,
                cached=False,
            ),
            propagation=propagation,
            good_pixels=forward_model.good_pixels,
        )

    if not math.isfinite(fit.scale):
        raise ValueError('The object or the data predicts no signal to fit a scale to!')

    return fit
