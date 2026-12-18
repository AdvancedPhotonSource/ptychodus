"""The spectral object refinement: its operator, its iterations, and what it recovers.

Recovery is checked on data simulated by the multislice forward model, with Poisson
noise and detector gaps, so the operator is pinned against the model that produced the
data rather than against itself.
"""

from collections.abc import Callable, Sequence
from functools import cache, partial
from typing import Any
import re

import numpy
import numpy.testing
import pytest
from scipy.ndimage import gaussian_filter

from ptychodus.api.accumulate import DiffractionMoments, compute_diffraction_moments
from ptychodus.api.assemble import AssembledDiffractionData, DetectorCorrections
from ptychodus.api.constants import TWO_PI_J, energy_eV_to_wavelength_m
from ptychodus.api.geometry import GeometryNotDefinedError, PixelGeometry
from ptychodus.api.object import Object, ObjectCenter, ObjectGeometry, ObjectGeometryProvider
from ptychodus.api.patch import (
    accumulate_probe_intensity_on,
    iter_probe_patches_on,
    resolve_probe_patch_bounds_on,
)
from ptychodus.api.probe import Probe, ProbeEnsemble
from ptychodus.api.probe_positions import ProbePosition, ProbePositionSequence
from ptychodus.api.product import Product, ProductMetadata
from ptychodus.api.propagate import (
    ExitWavePropagation,
    FresnelTransformPropagator,
    PropagatorParameters,
)
from ptychodus.api.simulate.diffraction import generate_diffraction_data
from ptychodus.api.forward_model import (
    AmplitudeFit,
    FoldedFresnelTransform,
    PropagatorPair,
    ShiftedProbeStack,
    _build_propagator_pair,
    fit_object_scale,
    measure_corrected_intensities,
)
from ptychodus.api.spectral import (
    SpectralCovariance,
    SpectralPreprocessing,
    _compute_spectral_weights,
)
from ptychodus.api.simulate.object import (
    SpectralModulus,
    compute_stxm_dpc_signals,
    generate_spectral_object,
    generate_stxm_dpc_object,
)
from ptychodus.api.simulate.probe import propagate_probe
from ptychodus.plugins.object.phase_retrieval import (
    SpectralObjectGenerator,
    SpectralOptions,
    SpectralStart,
)

_PHOTON_ENERGY_EV = 10_000.0
_WAVELENGTH_M = energy_eV_to_wavelength_m(_PHOTON_ENERGY_EV)
_PIXEL_SIZE_M = 50e-9
_PIXEL_GEOMETRY = PixelGeometry(width_m=_PIXEL_SIZE_M, height_m=_PIXEL_SIZE_M)
_FAR_FIELD_DISTANCE_M = 2.0
_NEAR_FIELD_DISTANCE_M = 1.0e-3
_OBJECT_PX = 64
_PROBE_PX = 32
_INTERIOR = (slice(20, 44), slice(20, 44))


def _geometry(extent_px: int = _OBJECT_PX) -> ObjectGeometry:
    return ObjectGeometry(
        width_px=extent_px,
        height_px=extent_px,
        pixel_width_m=_PIXEL_SIZE_M,
        pixel_height_m=_PIXEL_SIZE_M,
        center_x_m=0.0,
        center_y_m=0.0,
    )


def _grid_positions(half_span_px: int, step_px: int, *, seed: int = 1) -> list[ProbePosition]:
    rng = numpy.random.default_rng(seed)
    positions: list[ProbePosition] = []

    for iy in range(-half_span_px, half_span_px + 1, step_px):
        for ix in range(-half_span_px, half_span_px + 1, step_px):
            positions.append(
                ProbePosition(
                    index=len(positions),
                    x_m=(ix + rng.uniform(-0.5, 0.5)) * _PIXEL_SIZE_M,
                    y_m=(iy + rng.uniform(-0.5, 0.5)) * _PIXEL_SIZE_M,
                )
            )

    return positions


def _radius_px(extent_px: int) -> numpy.ndarray:
    yy, xx = numpy.indices((extent_px, extent_px)) - (extent_px - 1) / 2
    return numpy.hypot(xx, yy)


def _defocused_disk_probe(*, extent_px: int = _PROBE_PX, amplitude: float = 30.0) -> Probe:
    """A disk carried a little past focus: the illumination of a zone plate or pinhole."""
    disk = (_radius_px(extent_px) < extent_px / 5) * amplitude
    focused = Probe(array=disk.astype(complex), pixel_geometry=_PIXEL_GEOMETRY)
    return propagate_probe(focused, photon_wavelength_m=_WAVELENGTH_M, propagation_distance_m=20e-6)


def _diffuser_probe(*, amplitude: float = 10.0) -> Probe:
    """A disk through a random phase screen: the structured illumination of near field."""
    rng = numpy.random.default_rng(7)
    screen = gaussian_filter(rng.standard_normal((_PROBE_PX, _PROBE_PX)), 1.5)
    phase = 2.0 * screen / screen.std()
    array = (_radius_px(_PROBE_PX) < 0.3 * _PROBE_PX) * amplitude * numpy.exp(1j * phase)
    return Probe(array=array.astype(complex), pixel_geometry=_PIXEL_GEOMETRY)


@cache
def _truth() -> numpy.ndarray:
    """A weakly absorbing object of smooth random phase, one radian rms."""
    rng = numpy.random.default_rng(0)
    phase = gaussian_filter(rng.standard_normal((_OBJECT_PX, _OBJECT_PX)), 3)
    absorber = gaussian_filter((rng.uniform(size=(_OBJECT_PX, _OBJECT_PX)) > 0.5) * 1.0, 2)
    return (1.0 - 0.2 * absorber) * numpy.exp(1j * phase / phase.std())


def _simulate(
    probe: Probe,
    positions: Sequence[ProbePosition],
    *,
    exit_wave_propagation: ExitWavePropagation = ExitWavePropagation.FRAUNHOFER,
    with_noise: bool = True,
    truth: numpy.ndarray | None = None,
) -> AssembledDiffractionData:
    metadata = ProductMetadata(
        name='spectral',
        comments='',
        detector_distance_m=_NEAR_FIELD_DISTANCE_M
        if exit_wave_propagation.is_near_field
        else _FAR_FIELD_DISTANCE_M,
        photon_energy_eV=_PHOTON_ENERGY_EV,
        probe_photon_count=1.0,
        exposure_time_s=1.0,
        mass_attenuation_m2_per_kg=0.0,
        tomography_angle_deg=0.0,
        exit_wave_propagation=exit_wave_propagation,
    )
    product = Product(
        metadata=metadata,
        probe_positions=ProbePositionSequence(list(positions)),
        probes=ProbeEnsemble(
            array=probe.get_array()[numpy.newaxis], opr_weights=None, pixel_geometry=_PIXEL_GEOMETRY
        ),
        object_=Object(
            array=(_truth() if truth is None else truth)[numpy.newaxis],
            pixel_geometry=_PIXEL_GEOMETRY,
            center=ObjectCenter(x_m=0.0, y_m=0.0),
        ),
        losses=[],
    )
    data = generate_diffraction_data(product, numpy.random.default_rng(1) if with_noise else None)
    # Module gaps, reading zero as a photon-counting detector's do.
    bad_pixels = numpy.zeros((_PROBE_PX, _PROBE_PX), dtype=bool)
    bad_pixels[:, 21:23] = True
    bad_pixels[11, :] = True
    patterns = numpy.array(data.get_patterns())
    patterns[:, bad_pixels] = 0.0
    return _with(data, patterns=patterns, bad_pixels=bad_pixels)


def _with(data: AssembledDiffractionData, **changes: Any) -> AssembledDiffractionData:
    arguments: dict[str, Any] = dict(
        indexes=numpy.array(data.get_indexes()),
        patterns=numpy.array(data.get_patterns()),
        pixel_geometry=data.get_pixel_geometry(),
        bad_pixels=numpy.array(data.get_bad_pixels()),
        background=data.get_background(),
        flat_field=data.get_flat_field(),
    )
    arguments.update(changes)
    return AssembledDiffractionData(**arguments)


@cache
def _far_field_case() -> tuple[Probe, list[ProbePosition], AssembledDiffractionData]:
    probe = _defocused_disk_probe()
    positions = _grid_positions(14, 4)
    return probe, positions, _simulate(probe, positions)


def _ensemble(probe: Probe | ProbeEnsemble) -> ProbeEnsemble:
    return probe if isinstance(probe, ProbeEnsemble) else ProbeEnsemble.from_probe(probe)


def _estimate(
    data: AssembledDiffractionData,
    positions: Sequence[ProbePosition],
    probe: Probe | ProbeEnsemble,
    *,
    exit_wave_propagation: ExitWavePropagation = ExitWavePropagation.FRAUNHOFER,
    geometry: ObjectGeometry | None = None,
    **kwargs: Any,
) -> numpy.ndarray:
    object_ = generate_spectral_object(
        _geometry() if geometry is None else geometry,
        data,
        positions,
        probes=_ensemble(probe),
        photon_wavelength_m=_WAVELENGTH_M,
        propagation_distance_m=_NEAR_FIELD_DISTANCE_M
        if exit_wave_propagation.is_near_field
        else _FAR_FIELD_DISTANCE_M,
        exit_wave_propagation=exit_wave_propagation,
        **kwargs,
    )
    assert object_.num_layers == 1
    return object_.get_array()[0]


def _correlation(estimate: numpy.ndarray, reference: numpy.ndarray) -> float:
    """``|<a, b>| / (|a| |b|)`` over the interior: one when equal up to a complex scale."""
    a = estimate[_INTERIOR].ravel()
    b = reference[_INTERIOR].ravel()
    return float(abs(numpy.vdot(a, b)) / numpy.linalg.norm(a) / numpy.linalg.norm(b))


def _support(probe: Probe, positions: Sequence[ProbePosition]) -> numpy.ndarray:
    illumination = accumulate_probe_intensity_on(
        ProbeEnsemble.from_probe(probe), positions, _geometry()
    )
    return illumination >= 0.05 * illumination.max()


# -- the preprocessing -----------------------------------------------------------------


def test_the_optimal_preprocessing_is_floored_without_dividing_by_zero() -> None:
    normalized = numpy.array([[0.0, 0.5, 2.0 / 3.0, 1.0, 4.0]])

    with numpy.errstate(all='raise'):
        weights = _compute_spectral_weights(
            normalized, preprocessing=SpectralPreprocessing.OPTIMAL, lower_bound=0.5, threshold=0.0
        )

    # The floor -0.5 holds at and below y = 1 / 1.5; above it the map is 1 - 1/y.
    numpy.testing.assert_allclose(weights, [[-0.5, -0.5, -0.5, 0.0, 0.75]])


def test_the_threshold_preprocessing_keeps_what_exceeds_the_cut() -> None:
    normalized = numpy.array([[0.5, 2.0, 3.0, 2.5]])

    weights = _compute_spectral_weights(
        normalized, preprocessing=SpectralPreprocessing.THRESHOLD, lower_bound=0.5, threshold=2.5
    )

    numpy.testing.assert_array_equal(weights, [[0.0, 0.0, 1.0, 0.0]])


def test_the_identity_preprocessing_returns_a_copy() -> None:
    normalized = numpy.array([[0.5, 2.0]])

    weights = _compute_spectral_weights(
        normalized, preprocessing=SpectralPreprocessing.IDENTITY, lower_bound=0.5, threshold=0.0
    )

    numpy.testing.assert_array_equal(weights, normalized)
    assert not numpy.shares_memory(weights, normalized)


# -- the operator ----------------------------------------------------------------------


@pytest.mark.parametrize(
    'exit_wave_propagation, distance_m, pixel_size_m',
    [
        (ExitWavePropagation.FRAUNHOFER, 2.0, 50e-9),  # Fresnel transform onto the reciprocal grid
        (ExitWavePropagation.ANGULAR_SPECTRUM, 1.0e-3, 1.0e-6),  # angular spectrum
        (
            ExitWavePropagation.FRESNEL_TRANSFORM,
            0.5,
            1.0e-7,
        ),  # Fresnel transform past the crossover
    ],
)
def test_the_adjoint_is_the_adjoint(
    exit_wave_propagation: ExitWavePropagation, distance_m: float, pixel_size_m: float
) -> None:
    parameters = PropagatorParameters(
        wavelength_m=_WAVELENGTH_M,
        width_px=32,
        height_px=24,
        pixel_width_m=pixel_size_m,
        pixel_height_m=1.1 * pixel_size_m,
        propagation_distance_m=distance_m,
    )
    forward, backward = _build_propagator_pair(
        parameters, exit_wave_propagation=exit_wave_propagation
    )
    rng = numpy.random.default_rng(2)
    x = rng.standard_normal((3, 24, 32)) + 1j * rng.standard_normal((3, 24, 32))
    y = rng.standard_normal((3, 24, 32)) + 1j * rng.standard_normal((3, 24, 32))

    lhs = numpy.vdot(forward.propagate(x), y)
    rhs = numpy.vdot(x, backward.propagate(y))

    assert abs(lhs - rhs) <= 1e-12 * abs(lhs)


@pytest.mark.parametrize(
    'exit_wave_propagation, distance_m',
    [
        (
            ExitWavePropagation.FRAUNHOFER,
            _FAR_FIELD_DISTANCE_M,
        ),  # Fresnel transform, as one FFT pair
        (
            ExitWavePropagation.ANGULAR_SPECTRUM,
            _NEAR_FIELD_DISTANCE_M,
        ),  # angular spectrum, through the propagators
    ],
)
@pytest.mark.parametrize('with_opr', [False, True])
@pytest.mark.parametrize('probe_shape', [(8, 8), (7, 7), (8, 7)])
def test_the_refinement_is_repeated_products_of_the_dense_covariance(
    exit_wave_propagation: ExitWavePropagation,
    distance_m: float,
    probe_shape: tuple[int, int],
    with_opr: bool,
) -> None:
    """On a canvas small enough to write ``Z`` down, the estimate is ``(Z + sigma I)^n`` of
    the start, ``sigma`` the floor of the optimal weights times the peak illumination;
    for odd and mixed extents too, and with OPR weights placing each position's own probe."""
    extent_px, num_iterations = 16, 3
    probe_height_px, probe_width_px = probe_shape
    geometry = _geometry(extent_px)
    yy, xx = numpy.indices(probe_shape) - (numpy.array(probe_shape)[:, None, None] - 1) / 2
    disk = (numpy.hypot(xx, yy) < min(probe_shape) / 4) * 30.0
    mode = propagate_probe(
        Probe(array=disk.astype(complex), pixel_geometry=_PIXEL_GEOMETRY),
        photon_wavelength_m=_WAVELENGTH_M,
        propagation_distance_m=20e-6,
    ).get_array()[0]
    positions = [
        ProbePosition(index=index, x_m=x_px * _PIXEL_SIZE_M, y_m=y_px * _PIXEL_SIZE_M)
        for index, (x_px, y_px) in enumerate(
            [(-3.2, -2.9), (0.1, -3.0), (3.3, -3.1), (-2.8, 0.2), (0.0, 0.0), (3.1, 0.3)]
        )
    ]
    rng = numpy.random.default_rng(4)
    probe = (
        ProbeEnsemble(
            array=numpy.stack([mode, numpy.roll(mode, 1, axis=-1)])[:, numpy.newaxis],
            opr_weights=numpy.column_stack(
                [rng.uniform(0.6, 1.4, len(positions)), rng.uniform(-0.5, 0.5, len(positions))]
            ),
            pixel_geometry=_PIXEL_GEOMETRY,
        )
        if with_opr
        else ProbeEnsemble.from_probe(Probe(array=mode, pixel_geometry=_PIXEL_GEOMETRY))
    )
    patterns = rng.poisson(50.0 * rng.uniform(size=(len(positions), *probe_shape)))
    data = AssembledDiffractionData(
        numpy.arange(len(positions)),
        patterns.astype(float),
        _PIXEL_GEOMETRY,
        numpy.zeros(probe_shape, dtype=bool),
    )
    lower_bound = 0.25
    normalized = patterns / patterns.mean()
    with numpy.errstate(divide='ignore'):
        weights = numpy.maximum(1.0 - 1.0 / normalized, -lower_bound)

    forward, _ = _build_propagator_pair(
        PropagatorParameters(
            wavelength_m=_WAVELENGTH_M,
            width_px=probe_width_px,
            height_px=probe_height_px,
            pixel_width_m=_PIXEL_SIZE_M,
            pixel_height_m=_PIXEL_SIZE_M,
            propagation_distance_m=distance_m,
        ),
        exit_wave_propagation=exit_wave_propagation,
    )
    covariance = numpy.zeros((extent_px**2, extent_px**2), dtype=complex)
    patches = iter_probe_patches_on(probe, positions, geometry)

    for patch, weight in zip(patches, weights):
        sensing = numpy.zeros((probe_height_px * probe_width_px, extent_px**2), dtype=complex)

        for pixel in range(extent_px**2):
            canvas = numpy.zeros(extent_px**2, dtype=complex)
            canvas[pixel] = 1.0
            window = canvas.reshape(extent_px, extent_px)[
                patch.bounds.y_slice, patch.bounds.x_slice
            ]
            sensing[:, pixel] = forward.propagate(patch.modes[0] * window).ravel()

        covariance += sensing.conj().T @ (weight.ravel()[:, None] * sensing)

    illumination = accumulate_probe_intensity_on(probe, positions, geometry)
    support = illumination >= 0.05 * illumination.max()
    shifted = covariance + lower_bound * illumination.max() * numpy.eye(extent_px**2)
    # The shift bounds the spectrum below by zero.
    assert numpy.linalg.eigvalsh(shifted).min() > -1e-9 * numpy.linalg.eigvalsh(shifted).max()
    expected = numpy.linalg.matrix_power(shifted, num_iterations) @ support.ravel()
    expected = expected.reshape(extent_px, extent_px)

    estimate = _estimate(
        data,
        positions,
        probe,
        exit_wave_propagation=exit_wave_propagation,
        geometry=geometry,
        num_iterations=num_iterations,
        stop_when_residual_rises=False,
        preprocessing=SpectralPreprocessing.OPTIMAL,
        lower_bound=lower_bound,
        modulus=SpectralModulus.ESTIMATE,
    )

    a, b = estimate[support], expected[support]
    # Single-precision waves, double-precision accumulation.
    assert abs(numpy.vdot(a, b)) / numpy.linalg.norm(a) / numpy.linalg.norm(b) > 1 - 1e-6


def test_chunking_and_the_probe_cache_change_nothing() -> None:
    probe, positions, data = _far_field_case()
    reference = _estimate(data, positions, probe)

    estimate = _estimate(data, positions, probe, max_patterns_per_chunk=5, max_cached_bytes=0)

    # Each pattern's waves are single precision, so another chunking rounds differently.
    numpy.testing.assert_allclose(estimate, reference, atol=1e-5)


@pytest.mark.parametrize(
    'exit_wave_propagation, distance_m',
    [
        (
            ExitWavePropagation.FRAUNHOFER,
            _FAR_FIELD_DISTANCE_M,
        ),  # Fresnel transform, as one FFT pair
        (
            ExitWavePropagation.ANGULAR_SPECTRUM,
            _NEAR_FIELD_DISTANCE_M,
        ),  # angular spectrum, through the propagators
    ],
)
def test_the_amplitude_fit_is_the_least_squares_scale_of_the_predicted_amplitudes(
    exit_wave_propagation: ExitWavePropagation, distance_m: float
) -> None:
    extent_px, probe_px = 16, 8
    geometry = _geometry(extent_px)
    probe = _defocused_disk_probe(extent_px=probe_px)
    positions = [
        ProbePosition(index=index, x_m=x_px * _PIXEL_SIZE_M, y_m=y_px * _PIXEL_SIZE_M)
        for index, (x_px, y_px) in enumerate(
            [(-3.2, -2.9), (0.1, -3.0), (3.3, -3.1), (-2.8, 0.2), (0.0, 0.0), (3.1, 0.3)]
        )
    ]
    rng = numpy.random.default_rng(8)
    patterns = rng.poisson(50.0 * rng.uniform(size=(len(positions), probe_px, probe_px)))
    patterns = patterns.astype(float)
    bad_pixels = numpy.zeros((probe_px, probe_px), dtype=bool)
    bad_pixels[2, :] = True
    patterns[:, bad_pixels] = 1.0e6
    canvas = rng.uniform(0.5, 1.0, (extent_px, extent_px)) * numpy.exp(
        1j * rng.uniform(-1.0, 1.0, (extent_px, extent_px))
    )
    forward, backward = _build_propagator_pair(
        PropagatorParameters(
            wavelength_m=_WAVELENGTH_M,
            width_px=probe_px,
            height_px=probe_px,
            pixel_width_m=_PIXEL_SIZE_M,
            pixel_height_m=_PIXEL_SIZE_M,
            propagation_distance_m=distance_m,
        ),
        exit_wave_propagation=exit_wave_propagation,
    )
    ensemble = ProbeEnsemble.from_probe(probe)
    bounds = resolve_probe_patch_bounds_on(ensemble.get_geometry(), positions, geometry)
    chunks = [slice(0, 4), slice(4, len(positions))]
    propagation = (
        FoldedFresnelTransform(forward)
        if isinstance(forward, FresnelTransformPropagator)
        else PropagatorPair(forward, backward)
    )
    covariance = SpectralCovariance(
        intensities=partial(
            measure_corrected_intensities,
            patterns=patterns,
            pattern_rows=numpy.arange(len(positions)),
            corrections=DetectorCorrections(),
        ),
        chunks=chunks,
        bounds=bounds,
        geometry=geometry,
        probes=ShiftedProbeStack(
            ensemble, bounds, chunks, prepare=propagation.prepare_probes, cached=False
        ),
        propagation=propagation,
        good_pixels=~bad_pixels,
        preprocessing=SpectralPreprocessing.IDENTITY,
        lower_bound=0.0,
        threshold_fraction=1.0,
        cache_weights=False,
    )

    predicted = numpy.stack(
        [
            numpy.abs(
                forward.propagate(
                    patch.modes[0] * canvas[patch.bounds.y_slice, patch.bounds.x_slice]
                )
            )
            for patch in iter_probe_patches_on(ensemble, positions, geometry)
        ]
    )[:, ~bad_pixels]
    measured = numpy.sqrt(patterns[:, ~bad_pixels])
    scale = numpy.sum(predicted * measured) / numpy.sum(predicted**2)
    expected = numpy.sum((measured - scale * predicted) ** 2) / numpy.sum(measured**2)

    fit = covariance.measure_amplitude_fit(canvas)

    # Single-precision waves; the propagator is unitary, so the scale is in probe units.
    assert fit.residual == pytest.approx(expected, rel=1e-5)
    assert fit.scale == pytest.approx(scale, rel=1e-5)

    data = AssembledDiffractionData(
        numpy.arange(len(positions)), patterns, _PIXEL_GEOMETRY, bad_pixels
    )
    object_ = Object(
        array=canvas[numpy.newaxis], pixel_geometry=_PIXEL_GEOMETRY, center=geometry.get_center()
    )

    for max_patterns_per_chunk in (1, 4, 64):
        fitted = fit_object_scale(
            object_,
            data,
            positions,
            probes=ensemble,
            photon_wavelength_m=_WAVELENGTH_M,
            propagation_distance_m=distance_m,
            exit_wave_propagation=exit_wave_propagation,
            max_patterns_per_chunk=max_patterns_per_chunk,
        )
        assert fitted.residual == pytest.approx(expected, rel=1e-5)
        assert fitted.scale == pytest.approx(scale, rel=1e-5)


# -- recovery --------------------------------------------------------------------------


def _stxm_dpc(data: AssembledDiffractionData, positions: Sequence[ProbePosition]) -> Object:
    return generate_stxm_dpc_object(
        _geometry(),
        compute_stxm_dpc_signals(data),
        positions,
        detector_extent=data.get_image_extent(),
    )


def test_far_field_refinement_beats_its_stxm_dpc_start_and_a_flat_object() -> None:
    probe, positions, data = _far_field_case()
    stxm_dpc = _stxm_dpc(data, positions)
    flat = numpy.ones_like(_truth())

    spectral = _correlation(_estimate(data, positions, probe, start=stxm_dpc), _truth())

    # Measured 0.947 refined, 0.896 for STXM-DPC and 0.662 flat.
    assert spectral > _correlation(stxm_dpc.get_array()[0], _truth()) + 0.03
    assert spectral > _correlation(flat, _truth()) + 0.2


def _hotness(estimate: numpy.ndarray, support: numpy.ndarray) -> float:
    """p99 / p50 of the modulus smoothed over a few pixels: one for an even modulus."""
    smoothed = gaussian_filter(numpy.abs(estimate), 4.0)[support]
    return float(numpy.quantile(smoothed, 0.99) / numpy.median(smoothed))


def test_the_refinements_own_modulus_concentrates_as_it_nears_the_eigenvector() -> None:
    """The eigenvector's modulus measures scattering strength; the start's stays even."""
    probe, positions, data = _far_field_case()
    support = _support(probe, positions)
    stxm_dpc = _stxm_dpc(data, positions)
    hotness = {
        (modulus, num_iterations): _hotness(
            _estimate(
                data,
                positions,
                probe,
                start=stxm_dpc,
                num_iterations=num_iterations,
                stop_when_residual_rises=False,
                modulus=modulus,
            ),
            support,
        )
        for modulus in (SpectralModulus.START, SpectralModulus.ESTIMATE)
        for num_iterations in (3, 100)
    }

    # Measured 2.8 after three products and 4.2 after a hundred, against 1.01 for the
    # start's modulus at either.
    assert hotness[SpectralModulus.ESTIMATE, 100] > 1.3 * hotness[SpectralModulus.ESTIMATE, 3]
    assert hotness[SpectralModulus.START, 100] < 1.1


def test_near_field_recovery_with_structured_illumination() -> None:
    probe = _diffuser_probe()
    positions = _grid_positions(14, 4)
    data = _simulate(probe, positions, exit_wave_propagation=ExitWavePropagation.ANGULAR_SPECTRUM)
    flat = numpy.ones_like(_truth())

    spectral = _correlation(
        _estimate(
            data, positions, probe, exit_wave_propagation=ExitWavePropagation.ANGULAR_SPECTRUM
        ),
        _truth(),
    )

    # Measured 0.907 from the uniform start near field takes, 0.97 after ten products,
    # and 0.662 flat.
    assert spectral > _correlation(flat, _truth()) + 0.2


@pytest.mark.parametrize(
    'exit_wave_propagation, probe_factory',
    [
        (ExitWavePropagation.FRAUNHOFER, _defocused_disk_probe),
        (ExitWavePropagation.ANGULAR_SPECTRUM, _diffuser_probe),
    ],
)
def test_the_reference_modulus_of_an_empty_object_is_one(
    exit_wave_propagation: ExitWavePropagation, probe_factory: Callable[[], Probe]
) -> None:
    """The refinement of an empty object is its own reference, at subpixel positions."""
    probe = probe_factory()
    positions = _grid_positions(14, 4)
    empty = numpy.ones((_OBJECT_PX, _OBJECT_PX), dtype=complex)
    data = _simulate(
        probe, positions, exit_wave_propagation=exit_wave_propagation, with_noise=False, truth=empty
    )
    support = _support(probe, positions)

    estimate = _estimate(
        data,
        positions,
        probe,
        exit_wave_propagation=exit_wave_propagation,
        num_iterations=5,
        stop_when_residual_rises=False,
        modulus=SpectralModulus.REFERENCE,
    )

    # Single-precision waves; measured 3e-7 far field and 4e-6 near field.
    numpy.testing.assert_allclose(numpy.abs(estimate[support]), 1.0, atol=2e-5)


def test_the_reference_modulus_cancels_uneven_sampling_of_a_phase_object() -> None:
    probe = _defocused_disk_probe()
    positions = _grid_positions(14, 4, seed=3)
    data = _simulate(probe, positions, truth=numpy.exp(1j * numpy.angle(_truth())))
    support = _support(probe, positions)
    spread: dict[SpectralModulus, float] = {}

    for modulus in (SpectralModulus.ESTIMATE, SpectralModulus.REFERENCE):
        estimate = _estimate(
            data,
            positions,
            probe,
            num_iterations=3,
            stop_when_residual_rises=False,
            modulus=modulus,
        )
        spread[modulus] = float(numpy.std(numpy.abs(estimate[support])))

    # Measured 0.33 against 0.92, about unit mean modulus either way.
    assert spread[SpectralModulus.REFERENCE] < 0.5 * spread[SpectralModulus.ESTIMATE]


@pytest.mark.parametrize('preprocessing', list(SpectralPreprocessing))
def test_every_preprocessing_improves_on_a_flat_object(
    preprocessing: SpectralPreprocessing,
) -> None:
    probe = _diffuser_probe()
    positions = _grid_positions(14, 4)
    data = _simulate(probe, positions, exit_wave_propagation=ExitWavePropagation.ANGULAR_SPECTRUM)

    estimate = _estimate(
        data,
        positions,
        probe,
        exit_wave_propagation=ExitWavePropagation.ANGULAR_SPECTRUM,
        preprocessing=preprocessing,
    )

    assert _correlation(estimate, _truth()) > _correlation(numpy.ones_like(_truth()), _truth())


def test_a_multimode_probe_is_summed_over_its_modes() -> None:
    single = _defocused_disk_probe()
    mode = single.get_array()[0]
    modes = numpy.stack([mode, 0.5 * numpy.roll(mode, 2, axis=-1)])
    probe = Probe(array=modes, pixel_geometry=_PIXEL_GEOMETRY)
    positions = _grid_positions(14, 4)
    data = _simulate(probe, positions)

    estimate = _estimate(data, positions, probe)

    assert estimate.shape == (_OBJECT_PX, _OBJECT_PX)
    assert numpy.isfinite(estimate).all()
    assert _correlation(estimate, _truth()) > _correlation(numpy.ones_like(_truth()), _truth())


# -- stopping --------------------------------------------------------------------------


def _stopped_after(caplog: pytest.LogCaptureFixture) -> int:
    match = re.search(r'stopped after (\d+) of', caplog.text)
    assert match is not None
    return int(match.group(1))


def test_the_refinement_runs_to_the_cap_while_the_residual_falls(
    caplog: pytest.LogCaptureFixture,
) -> None:
    probe, positions, data = _far_field_case()
    start = _stxm_dpc(data, positions)

    with caplog.at_level('INFO', logger='ptychodus.api.simulate.object'):
        stopped = _estimate(
            data, positions, probe, start=start, num_iterations=6, stop_when_residual_rises=True
        )

    # Measured to fall through fourteen products.
    assert _stopped_after(caplog) == 6
    fixed = _estimate(
        data, positions, probe, start=start, num_iterations=6, stop_when_residual_rises=False
    )
    numpy.testing.assert_array_equal(stopped, fixed)


def test_the_refinement_stops_at_the_last_step_that_lowers_the_residual(
    caplog: pytest.LogCaptureFixture,
) -> None:
    _, positions, data = _far_field_case()
    start = _stxm_dpc(data, positions)
    # A disk twice the radius the data were simulated with.
    disk = (_radius_px(_PROBE_PX) < 2 * _PROBE_PX / 5) * 30.0
    too_wide = propagate_probe(
        Probe(array=disk.astype(complex), pixel_geometry=_PIXEL_GEOMETRY),
        photon_wavelength_m=_WAVELENGTH_M,
        propagation_distance_m=20e-6,
    )

    with caplog.at_level('INFO', logger='ptychodus.api.simulate.object'):
        stopped = _estimate(
            data, positions, too_wide, start=start, num_iterations=10, stop_when_residual_rises=True
        )

    # Measured to stop after five.
    num_iterations = _stopped_after(caplog)
    assert 1 <= num_iterations < 10
    fixed = _estimate(
        data,
        positions,
        too_wide,
        start=start,
        num_iterations=num_iterations,
        stop_when_residual_rises=False,
    )
    numpy.testing.assert_array_equal(stopped, fixed)


# -- normalization, pairing and detector corrections ----------------------------------


@pytest.mark.parametrize('modulus', list(SpectralModulus))
def test_the_support_has_unit_mean_modulus_and_zero_net_phase(modulus: SpectralModulus) -> None:
    probe, positions, data = _far_field_case()
    support = _support(probe, positions)

    estimate = _estimate(data, positions, probe, start=_stxm_dpc(data, positions), modulus=modulus)

    assert numpy.mean(numpy.abs(estimate[support])) == pytest.approx(1.0)
    assert abs(numpy.angle(numpy.sum(estimate[support]))) < 1e-9
    numpy.testing.assert_array_equal(estimate[~support], 1.0 + 0.0j)


def test_patterns_pair_with_positions_by_index_not_order() -> None:
    probe, positions, data = _far_field_case()
    reference = _estimate(data, positions, probe)
    order = numpy.random.default_rng(3).permutation(len(positions))
    shuffled = _with(
        data,
        indexes=numpy.array(data.get_indexes())[order],
        patterns=numpy.array(data.get_patterns())[order],
    )

    numpy.testing.assert_allclose(_estimate(shuffled, positions, probe), reference, atol=1e-6)


def test_a_pattern_without_a_position_is_left_out() -> None:
    probe, positions, data = _far_field_case()
    reference = _estimate(data, positions, probe)
    stray = numpy.random.default_rng(5).uniform(0.0, 1.0e6, size=(1, _PROBE_PX, _PROBE_PX))
    with_stray = _with(
        data,
        indexes=numpy.append(data.get_indexes(), 10_000),
        patterns=numpy.concatenate([data.get_patterns(), stray]),
    )

    numpy.testing.assert_allclose(_estimate(with_stray, positions, probe), reference, atol=1e-6)


def test_bad_pixels_carry_no_weight() -> None:
    probe, positions, data = _far_field_case()
    reference = _estimate(data, positions, probe)
    patterns = numpy.array(data.get_patterns())
    patterns[:, data.get_bad_pixels()] = 1.0e6

    numpy.testing.assert_allclose(
        _estimate(_with(data, patterns=patterns), positions, probe),
        reference,
        atol=1e-6,
    )


def _fit_truth(
    data: AssembledDiffractionData, positions: Sequence[ProbePosition], probes: ProbeEnsemble
) -> AmplitudeFit:
    return fit_object_scale(
        Object(
            array=_truth()[numpy.newaxis],
            pixel_geometry=_PIXEL_GEOMETRY,
            center=ObjectCenter(x_m=0.0, y_m=0.0),
        ),
        data,
        positions,
        probes=probes,
        photon_wavelength_m=_WAVELENGTH_M,
        propagation_distance_m=_FAR_FIELD_DISTANCE_M,
        exit_wave_propagation=ExitWavePropagation.FRAUNHOFER,
    )


def test_opr_weights_carry_a_beam_decay() -> None:
    """A beam that decays between positions is a probe that does: with OPR weights of
    ``sqrt(r_j)`` the forward model predicts the decayed data exactly, so the truth fits
    them as it fits the undecayed data, at unit scale."""
    probe = _defocused_disk_probe()
    positions = _grid_positions(14, 4)
    data = _simulate(probe, positions, with_noise=False)
    decay = numpy.linspace(1.0, 0.6, len(positions))
    decayed = _with(data, patterns=numpy.array(data.get_patterns()) * decay[:, None, None])
    decaying_probe = ProbeEnsemble(
        array=probe.get_array()[numpy.newaxis],
        opr_weights=numpy.sqrt(decay)[:, numpy.newaxis],
        pixel_geometry=_PIXEL_GEOMETRY,
    )

    for fit in (
        _fit_truth(data, positions, ProbeEnsemble.from_probe(probe)),
        _fit_truth(decayed, positions, decaying_probe),
    ):
        assert fit.residual < 1e-6
        assert fit.scale == pytest.approx(1.0, rel=1e-4)

    # Z weights each position by its decay, so the refinements differ, but only slightly.
    reference = _estimate(data, positions, probe)
    estimate = _estimate(decayed, positions, decaying_probe)
    assert _correlation(estimate, reference) > 0.99


def test_unit_opr_weights_are_the_probe_itself() -> None:
    probe, positions, data = _far_field_case()
    reference = _estimate(data, positions, probe)
    mode = probe.get_array()[0]
    basis = numpy.stack([mode, numpy.roll(mode, 3, axis=-1)])[:, numpy.newaxis]
    weights = numpy.zeros((len(positions), 2))
    weights[:, 0] = 1.0
    ensemble = ProbeEnsemble(array=basis, opr_weights=weights, pixel_geometry=_PIXEL_GEOMETRY)

    numpy.testing.assert_allclose(_estimate(data, positions, ensemble), reference, atol=1e-6)


def test_the_probe_scale_moves_into_the_fitted_object_scale() -> None:
    """``Z`` scales by ``c^2`` with the probe, which the power steps absorb, so the raw
    estimate stays put while the fitted scale takes ``1 / c``."""
    probe, positions, data = _far_field_case()
    brighter = Probe(array=3.0 * probe.get_array(), pixel_geometry=_PIXEL_GEOMETRY)

    numpy.testing.assert_allclose(
        _estimate(data, positions, brighter), _estimate(data, positions, probe), atol=1e-6
    )
    assert _fit_truth(data, positions, ProbeEnsemble.from_probe(brighter)).scale == pytest.approx(
        _fit_truth(data, positions, ProbeEnsemble.from_probe(probe)).scale / 3.0, rel=1e-6
    )


def test_carried_detector_maps_are_applied_as_the_moments_apply_them() -> None:
    """``(pattern - background) / flat_field`` clipped at zero, flat-field zeros made bad."""
    probe, positions, data = _far_field_case()
    rng = numpy.random.default_rng(6)
    background = rng.uniform(0.0, 2.0, size=(_PROBE_PX, _PROBE_PX))
    flat_field = rng.uniform(0.8, 1.2, size=(_PROBE_PX, _PROBE_PX))
    # Both below the floor a flat field is divided by, so both pixels turn bad.
    flat_field[3, 4] = 1.0e-4
    flat_field[25, 6] = 0.0
    corrected = numpy.array(data.get_patterns())
    raw = corrected * flat_field + background
    raw[:, 3, 4] = 1.0e6
    raw[:, 25, 6] = 1.0e6

    carried = _with(data, patterns=raw, background=background, flat_field=flat_field)
    unusable = numpy.array(data.get_bad_pixels())
    unusable[3, 4] = unusable[25, 6] = True
    moments = compute_diffraction_moments(
        carried.get_indexes(),
        carried.get_patterns(),
        bad_pixels=carried.get_bad_pixels(),
        background=background,
        flat_field=flat_field,
    )
    assert moments is not None
    numpy.testing.assert_array_equal(moments.bad_pixels, unusable)

    expected = _estimate(_with(data, bad_pixels=unusable), positions, probe)

    numpy.testing.assert_allclose(_estimate(carried, positions, probe), expected, atol=1e-6)


# -- refusals --------------------------------------------------------------------------


def test_probe_pixels_must_match_object_pixels() -> None:
    probe, positions, data = _far_field_case()
    other = Probe(
        array=probe.get_array(),
        pixel_geometry=PixelGeometry(width_m=2 * _PIXEL_SIZE_M, height_m=2 * _PIXEL_SIZE_M),
    )

    with pytest.raises(ValueError, match='differ from object pixels'):
        _estimate(data, positions, other)


def test_the_probe_must_span_the_patterns() -> None:
    _, positions, data = _far_field_case()

    with pytest.raises(ValueError, match='do not match'):
        _estimate(data, positions, _defocused_disk_probe(extent_px=16))


@pytest.mark.parametrize(
    'kwargs',
    [
        dict(lower_bound=-0.1),
        dict(lower_bound=1.1),
        dict(threshold_fraction=0.0),
        dict(threshold_fraction=1.5),
        dict(num_iterations=0),
        dict(support_fraction=0.0),
        dict(max_patterns_per_chunk=0),
        dict(max_cached_bytes=-1),
        dict(reference_floor=0.0),
        dict(reference_floor=1.0),
    ],
)
def test_out_of_range_tunables_are_refused(kwargs: dict[str, Any]) -> None:
    probe, positions, data = _far_field_case()

    with pytest.raises(ValueError):
        _estimate(data, positions, probe, **kwargs)


def test_a_probe_that_does_not_predict_the_mean_pattern_is_reported(
    caplog: pytest.LogCaptureFixture,
) -> None:
    probe, positions, data = _far_field_case()
    # A tilt moves the probe's far field eight pixels off the measured beam.
    tilt = numpy.exp(TWO_PI_J * 8.0 * numpy.arange(_PROBE_PX) / _PROBE_PX)
    tilted = Probe(array=probe.get_array() * tilt, pixel_geometry=_PIXEL_GEOMETRY)

    with caplog.at_level('WARNING', logger='ptychodus.api.simulate.object'):
        _estimate(data, positions, probe)
        assert 'predicts the mean diffraction pattern poorly' not in caplog.text
        _estimate(data, positions, tilted)

    assert 'predicts the mean diffraction pattern poorly' in caplog.text


def test_the_start_must_be_on_the_canvas() -> None:
    probe, positions, data = _far_field_case()
    start = Object(
        array=numpy.ones((1, _OBJECT_PX, _OBJECT_PX + 1), dtype=complex),
        pixel_geometry=_PIXEL_GEOMETRY,
        center=ObjectCenter(x_m=0.0, y_m=0.0),
    )

    with pytest.raises(ValueError, match='not on the'):
        _estimate(data, positions, probe, start=start)


def test_far_field_needs_a_distance() -> None:
    probe, positions, data = _far_field_case()

    with pytest.raises(ValueError, match='nonzero distance'):
        generate_spectral_object(
            _geometry(),
            data,
            positions,
            probes=ProbeEnsemble.from_probe(probe),
            photon_wavelength_m=_WAVELENGTH_M,
            propagation_distance_m=0.0,
            exit_wave_propagation=ExitWavePropagation.FRAUNHOFER,
        )


# -- the generator ---------------------------------------------------------------------


class _Provider(ObjectGeometryProvider):
    def __init__(
        self,
        data: AssembledDiffractionData | None,
        positions: Sequence[ProbePosition],
        *,
        with_moments: bool = True,
    ) -> None:
        self._data = data
        self._positions = positions
        self._moments = (
            compute_diffraction_moments(
                data.get_indexes(), data.get_patterns(), bad_pixels=data.get_bad_pixels()
            )
            if data is not None and with_moments
            else None
        )

    @property
    def photon_wavelength_m(self) -> float:
        return _WAVELENGTH_M

    @property
    def mean_amplitude_transmission(self) -> float:
        return 1.0

    @property
    def exit_wave_propagation_distance_m(self) -> float:
        return _FAR_FIELD_DISTANCE_M

    @property
    def exit_wave_propagation(self) -> ExitWavePropagation:
        return ExitWavePropagation.FRAUNHOFER

    def get_probe_positions(self) -> Sequence[ProbePosition]:
        return self._positions

    def get_object_geometry(self) -> ObjectGeometry:
        return _geometry()

    def get_assembled_data(self) -> AssembledDiffractionData | None:
        return self._data

    def get_diffraction_moments(self) -> DiffractionMoments | None:
        return self._moments


@pytest.mark.parametrize('shadow_correction', [True, False])
@pytest.mark.parametrize('start', list(SpectralStart))
def test_the_generator_matches_the_function(start: SpectralStart, shadow_correction: bool) -> None:
    probe, positions, data = _far_field_case()

    object_ = SpectralObjectGenerator().generate(
        SpectralOptions(start=start, shadow_correction=shadow_correction),
        _Provider(data, positions),
        rng=numpy.random.default_rng(0),
        probes=ProbeEnsemble.from_probe(probe),
    )

    expected = _estimate(
        data,
        positions,
        probe,
        start=(
            generate_stxm_dpc_object(
                _geometry(),
                compute_stxm_dpc_signals(data),
                positions,
                detector_extent=data.get_image_extent(),
                probe=probe,
                correct_shadow=shadow_correction,
            )
            if start is SpectralStart.STXM_DPC
            else None
        ),
    )
    numpy.testing.assert_allclose(object_.get_array()[0], expected, atol=1e-6)


def test_the_generator_waits_for_the_moments() -> None:
    probe, positions, data = _far_field_case()

    with pytest.raises(GeometryNotDefinedError):
        SpectralObjectGenerator().generate(
            SpectralOptions(),
            _Provider(data, positions, with_moments=False),
            rng=numpy.random.default_rng(0),
            probes=ProbeEnsemble.from_probe(probe),
        )


def test_the_generator_needs_a_probe() -> None:
    _, positions, data = _far_field_case()

    with pytest.raises(ValueError, match="needs the product's probe"):
        SpectralObjectGenerator().generate(
            SpectralOptions(),
            _Provider(data, positions),
            rng=numpy.random.default_rng(0),
            probes=None,
        )
