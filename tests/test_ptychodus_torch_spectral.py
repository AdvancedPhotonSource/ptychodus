"""The spectral reconstructor on PyTorch against the CPU refinement it ports.

Every yield is compared with :func:`generate_spectral_object` after the same number of
steps, scaled by its :func:`fit_object_scale`, which is what the reconstructor promises:
the CPU refinement times its fit. The comparisons run on CPU PyTorch, with eager kernels;
measured, the two agree to a correlation of 1 - 1e-14 and a scale and residual of 1e-7,
the single-precision spread, so the thresholds below leave three orders of margin.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any
import logging
import re

import numpy
import pytest

torch = pytest.importorskip('torch')

from ptychodus.api.assemble import AssembledDiffractionData  # noqa: E402
from ptychodus.api.forward_model import fit_object_scale  # noqa: E402
from ptychodus.api.geometry import PixelGeometry  # noqa: E402
from ptychodus.api.object import Object, ObjectCenter, ObjectGeometry  # noqa: E402
from ptychodus.api.plugins import PluginRegistry  # noqa: E402
from ptychodus.api.probe import Probe, ProbeEnsemble  # noqa: E402
from ptychodus.api.probe_positions import ProbePosition, ProbePositionSequence  # noqa: E402
from ptychodus.api.product import Product, ProductMetadata  # noqa: E402
from ptychodus.api.propagate import ExitWavePropagation  # noqa: E402
from ptychodus.api.reconstruct import ReconstructOutput, prepare_reconstruct_input  # noqa: E402
from ptychodus.api.simulate.object import SpectralModulus, generate_spectral_object  # noqa: E402
from ptychodus.api.simulate.probe import propagate_probe  # noqa: E402
from ptychodus.api.spectral import SpectralPreprocessing  # noqa: E402
from ptychodus.plugins.ptychodus_torch.options import (  # noqa: E402
    SpectralCompile,
    SpectralRefinementOptions,
)
from ptychodus.plugins.ptychodus_torch.reconstructor import SpectralReconstructor  # noqa: E402

from test_spectral_object import (  # noqa: E402
    _FAR_FIELD_DISTANCE_M,
    _NEAR_FIELD_DISTANCE_M,
    _PHOTON_ENERGY_EV,
    _PIXEL_GEOMETRY,
    _PIXEL_SIZE_M,
    _PROBE_PX,
    _WAVELENGTH_M,
    _defocused_disk_probe,
    _diffuser_probe,
    _far_field_case,
    _grid_positions,
    _radius_px,
    _simulate,
    _stxm_dpc,
    _with,
)

_CORRELATION_TOLERANCE = 1e-10
_RELATIVE_TOLERANCE = 1e-4


def _metadata(exit_wave_propagation: ExitWavePropagation, distance_m: float) -> ProductMetadata:
    return ProductMetadata(
        name='spectral',
        comments='',
        detector_distance_m=distance_m,
        photon_energy_eV=_PHOTON_ENERGY_EV,
        probe_photon_count=1.0,
        exposure_time_s=1.0,
        mass_attenuation_m2_per_kg=0.0,
        tomography_angle_deg=0.0,
        exit_wave_propagation=exit_wave_propagation,
    )


def _product(
    probes: ProbeEnsemble,
    positions: Sequence[ProbePosition],
    start: Object,
    *,
    exit_wave_propagation: ExitWavePropagation = ExitWavePropagation.FRAUNHOFER,
    distance_m: float = _FAR_FIELD_DISTANCE_M,
) -> Product:
    return Product(
        metadata=_metadata(exit_wave_propagation, distance_m),
        probe_positions=ProbePositionSequence(list(positions)),
        probes=probes,
        object_=start,
        losses=[],
    )


def _ensemble(probe: Probe | ProbeEnsemble) -> ProbeEnsemble:
    return probe if isinstance(probe, ProbeEnsemble) else ProbeEnsemble.from_probe(probe)


def _cpu_estimate(
    data: AssembledDiffractionData, product: Product, options: SpectralRefinementOptions
) -> tuple[numpy.ndarray, float]:
    """The CPU refinement scaled by its fit, and the fit's residual."""
    metadata = product.metadata
    distance_m = metadata.detector_distance_m
    keywords: dict[str, Any] = dict(
        probes=product.probes,
        photon_wavelength_m=metadata.photon_wavelength_m,
        propagation_distance_m=distance_m,
        exit_wave_propagation=metadata.exit_wave_propagation,
    )
    estimate = generate_spectral_object(
        product.object_.get_geometry(),
        data,
        product.probe_positions,
        start=product.object_,
        num_iterations=options.num_iterations,
        stop_when_residual_rises=options.stop_when_residual_rises,
        preprocessing=options.preprocessing,
        lower_bound=options.lower_bound,
        threshold_fraction=options.threshold_fraction,
        modulus=options.modulus,
        support_fraction=options.support_fraction,
        reference_floor=options.reference_floor,
        min_probe_consistency=options.min_probe_consistency,
        **keywords,
    )
    fit = fit_object_scale(estimate, data, product.probe_positions, **keywords)
    return estimate.get_array()[0] * fit.scale, fit.residual


def _refine(
    data: AssembledDiffractionData, product: Product, options: SpectralRefinementOptions
) -> list[ReconstructOutput]:
    return list(
        SpectralReconstructor().reconstruct(
            prepare_reconstruct_input(data, product), options=options
        )
    )


def _assert_matches(actual: numpy.ndarray, expected: numpy.ndarray) -> None:
    a, b = actual.ravel(), expected.ravel()
    correlation = abs(numpy.vdot(a, b)) / numpy.linalg.norm(a) / numpy.linalg.norm(b)
    assert correlation > 1.0 - _CORRELATION_TOLERANCE
    assert numpy.linalg.norm(a) == pytest.approx(numpy.linalg.norm(b), rel=_RELATIVE_TOLERANCE)


def _assert_every_step_matches(
    data: AssembledDiffractionData, product: Product, **options: Any
) -> None:
    declared = SpectralRefinementOptions(**options)
    outputs = _refine(data, product, declared)
    assert len(outputs) == declared.num_iterations

    for step, output in enumerate(outputs, start=1):
        expected, residual = _cpu_estimate(
            data, product, declared.model_copy(update={'num_iterations': step})
        )
        _assert_matches(output.product.object_.get_array()[0], expected)
        assert output.product.losses[-1].value == pytest.approx(residual, abs=1e-6)
        assert [loss.epoch for loss in output.product.losses] == list(range(1, step + 1))


def _far_field_product() -> tuple[AssembledDiffractionData, Product]:
    probe, positions, data = _far_field_case()
    return data, _product(_ensemble(probe), positions, _stxm_dpc(data, positions))


# -- parity over the options -------------------------------------------------------------


@pytest.mark.parametrize('modulus', list(SpectralModulus))
@pytest.mark.parametrize('preprocessing', list(SpectralPreprocessing))
def test_every_preprocessing_and_modulus_matches_the_cpu(
    preprocessing: SpectralPreprocessing, modulus: SpectralModulus
) -> None:
    data, product = _far_field_product()
    declared = SpectralRefinementOptions(preprocessing=preprocessing, modulus=modulus)

    outputs = _refine(data, product, declared)

    expected, residual = _cpu_estimate(data, product, declared)
    _assert_matches(outputs[-1].product.object_.get_array()[0], expected)
    assert outputs[-1].product.losses[-1].value == pytest.approx(residual, abs=1e-6)


def test_every_step_matches_the_cpu() -> None:
    data, product = _far_field_product()
    _assert_every_step_matches(data, product, num_iterations=3)


def test_a_multimode_probe_matches_the_cpu() -> None:
    mode = _defocused_disk_probe().get_array()[0]
    probe = Probe(
        array=numpy.stack([mode, 0.5 * numpy.roll(mode, 2, axis=-1)]),
        pixel_geometry=_PIXEL_GEOMETRY,
    )
    positions = _grid_positions(14, 4)
    data = _simulate(probe, positions)
    product = _product(_ensemble(probe), positions, _stxm_dpc(data, positions))

    _assert_every_step_matches(data, product, num_iterations=2)


def test_opr_weights_match_the_cpu() -> None:
    probe, positions, data = _far_field_case()
    mode = probe.get_array()[0]
    rng = numpy.random.default_rng(2)
    ensemble = ProbeEnsemble(
        array=numpy.stack([mode, numpy.roll(mode, 3, axis=-1)])[:, numpy.newaxis],
        opr_weights=numpy.column_stack(
            [rng.uniform(0.6, 1.4, len(positions)), rng.uniform(-0.3, 0.3, len(positions))]
        ),
        pixel_geometry=_PIXEL_GEOMETRY,
    )
    product = _product(ensemble, positions, _stxm_dpc(data, positions))

    _assert_every_step_matches(data, product, num_iterations=2)


def test_a_beam_decay_carried_by_opr_weights_matches_the_cpu() -> None:
    probe, positions, data = _far_field_case()
    decay = numpy.linspace(1.0, 0.6, len(positions))
    decayed = _with(data, patterns=numpy.array(data.get_patterns()) * decay[:, None, None])
    ensemble = ProbeEnsemble(
        array=probe.get_array()[numpy.newaxis],
        opr_weights=numpy.sqrt(decay)[:, numpy.newaxis],
        pixel_geometry=_PIXEL_GEOMETRY,
    )
    product = _product(ensemble, positions, _stxm_dpc(decayed, positions))

    _assert_every_step_matches(decayed, product, num_iterations=2)


def test_a_background_and_flat_field_match_the_cpu() -> None:
    probe, positions, data = _far_field_case()
    rng = numpy.random.default_rng(6)
    background = rng.uniform(0.0, 2.0, size=(_PROBE_PX, _PROBE_PX))
    flat_field = rng.uniform(0.8, 1.2, size=(_PROBE_PX, _PROBE_PX))
    flat_field[3, 4] = 1.0e-4
    raw = numpy.array(data.get_patterns()) * flat_field + background
    carried = _with(data, patterns=raw, background=background, flat_field=flat_field)
    product = _product(_ensemble(probe), positions, _stxm_dpc(data, positions))

    for preprocessing in SpectralPreprocessing:
        _assert_every_step_matches(carried, product, num_iterations=2, preprocessing=preprocessing)


def test_near_field_matches_the_cpu() -> None:
    probe = _diffuser_probe()
    positions = _grid_positions(14, 4)
    data = _simulate(probe, positions, exit_wave_propagation=ExitWavePropagation.ANGULAR_SPECTRUM)
    start = Object(
        array=numpy.ones((1, 64, 64), dtype=complex),
        pixel_geometry=_PIXEL_GEOMETRY,
        center=ObjectCenter(x_m=0.0, y_m=0.0),
    )
    product = _product(
        _ensemble(probe),
        positions,
        start,
        exit_wave_propagation=ExitWavePropagation.ANGULAR_SPECTRUM,
        distance_m=_NEAR_FIELD_DISTANCE_M,
    )

    _assert_every_step_matches(data, product, num_iterations=2)


def _small_case(
    probe_shape: tuple[int, int],
    exit_wave_propagation: ExitWavePropagation,
    distance_m: float,
    *,
    pixel_size_m: float = _PIXEL_SIZE_M,
) -> tuple[AssembledDiffractionData, Product]:
    """Integer Poisson patterns on a canvas small enough for any extent: a check of the
    operator, which needs no physical data."""
    pixel_geometry = PixelGeometry(width_m=pixel_size_m, height_m=pixel_size_m)
    yy, xx = numpy.indices(probe_shape) - (numpy.array(probe_shape)[:, None, None] - 1) / 2
    disk = (numpy.hypot(xx, yy) < min(probe_shape) / 4) * 30.0
    probe = propagate_probe(
        Probe(array=disk.astype(complex), pixel_geometry=pixel_geometry),
        photon_wavelength_m=_WAVELENGTH_M,
        propagation_distance_m=20e-6,
    )
    positions = [
        ProbePosition(index=index, x_m=x_px * pixel_size_m, y_m=y_px * pixel_size_m)
        for index, (x_px, y_px) in enumerate(
            [(-3.2, -2.9), (0.1, -3.0), (3.3, -3.1), (-2.8, 0.2), (0.0, 0.0), (3.1, 0.3)]
        )
    ]
    rng = numpy.random.default_rng(4)
    patterns = rng.poisson(50.0 * rng.uniform(size=(len(positions), *probe_shape)))
    data = AssembledDiffractionData(
        numpy.arange(len(positions)), patterns, pixel_geometry, numpy.zeros(probe_shape, dtype=bool)
    )
    geometry = ObjectGeometry(
        width_px=16,
        height_px=16,
        pixel_width_m=pixel_size_m,
        pixel_height_m=pixel_size_m,
        center_x_m=0.0,
        center_y_m=0.0,
    )
    start = Object(
        array=(
            rng.uniform(0.5, 1.0, (1, 16, 16)) * numpy.exp(1j * rng.uniform(-1, 1, (1, 16, 16)))
        ),
        pixel_geometry=pixel_geometry,
        center=geometry.get_center(),
    )
    product = _product(
        _ensemble(probe),
        positions,
        start,
        exit_wave_propagation=exit_wave_propagation,
        distance_m=distance_m,
    )
    return data, product


@pytest.mark.parametrize('probe_shape', [(8, 8), (7, 7), (8, 7)])
@pytest.mark.parametrize(
    'exit_wave_propagation, distance_m, pixel_size_m',
    [
        (ExitWavePropagation.FRAUNHOFER, _FAR_FIELD_DISTANCE_M, _PIXEL_SIZE_M),
        (ExitWavePropagation.FRESNEL_TRANSFORM, 0.5, 100e-9),
        (ExitWavePropagation.ANGULAR_SPECTRUM, _NEAR_FIELD_DISTANCE_M, 1e-6),
    ],
)
def test_every_extent_and_propagation_matches_the_cpu(
    probe_shape: tuple[int, int],
    exit_wave_propagation: ExitWavePropagation,
    distance_m: float,
    pixel_size_m: float,
) -> None:
    data, product = _small_case(
        probe_shape, exit_wave_propagation, distance_m, pixel_size_m=pixel_size_m
    )

    for preprocessing in SpectralPreprocessing:
        _assert_every_step_matches(
            data,
            product,
            num_iterations=2,
            preprocessing=preprocessing,
            modulus=SpectralModulus.ESTIMATE,
        )


def test_integer_counts_tied_at_the_threshold_weigh_as_on_the_cpu() -> None:
    """Poisson counts tie at the cut by the thousand; a cut one ulp off would flip them."""
    data, product = _small_case((8, 8), ExitWavePropagation.FRAUNHOFER, _FAR_FIELD_DISTANCE_M)
    patterns = numpy.asarray(data.get_patterns())
    cut = numpy.quantile(patterns.astype(numpy.float32).ravel(), 0.8)
    assert numpy.count_nonzero(patterns == cut) > 10

    _assert_every_step_matches(
        data,
        product,
        num_iterations=3,
        preprocessing=SpectralPreprocessing.THRESHOLD,
        modulus=SpectralModulus.ESTIMATE,
    )


def test_the_chunk_size_changes_nothing() -> None:
    data, product = _far_field_product()
    reference = _refine(data, product, SpectralRefinementOptions())[-1]

    chunked = _refine(data, product, SpectralRefinementOptions(max_patterns_per_chunk=5))[-1]

    numpy.testing.assert_allclose(
        chunked.product.object_.get_array(), reference.product.object_.get_array(), rtol=1e-4
    )


# -- the stopping rule and the outputs ---------------------------------------------------


def test_the_stopping_rule_stops_where_the_cpu_does(caplog: pytest.LogCaptureFixture) -> None:
    _, positions, data = _far_field_case()
    # A disk twice the radius the data were simulated with, which stops early.
    disk = (_radius_px(_PROBE_PX) < 2 * _PROBE_PX / 5) * 30.0
    too_wide = propagate_probe(
        Probe(array=disk.astype(complex), pixel_geometry=_PIXEL_GEOMETRY),
        photon_wavelength_m=_WAVELENGTH_M,
        propagation_distance_m=20e-6,
    )
    product = _product(_ensemble(too_wide), positions, _stxm_dpc(data, positions))
    declared = SpectralRefinementOptions(num_iterations=10, stop_when_residual_rises=True)

    with caplog.at_level(logging.INFO):
        expected, residual = _cpu_estimate(data, product, declared)
        outputs = _refine(data, product, declared)

    stopped = [int(step) for step in re.findall(r'stopped after (\d+) of', caplog.text)]
    assert len(stopped) == 2 and stopped[0] == stopped[1]
    assert 1 <= stopped[0] < 10
    assert len(outputs) == stopped[0]
    _assert_matches(outputs[-1].product.object_.get_array()[0], expected)
    assert outputs[-1].product.losses[-1].value == pytest.approx(residual, abs=1e-6)


def test_each_step_yields_the_refined_object_with_the_probe_and_positions_unchanged() -> None:
    data, product = _far_field_product()
    input_ = prepare_reconstruct_input(data, product)

    outputs = list(SpectralReconstructor().reconstruct(input_, options=SpectralRefinementOptions()))

    assert [(output.progress, output.progress_goal) for output in outputs] == [
        (1, 3),
        (2, 3),
        (3, 3),
    ]

    for output in outputs:
        assert output.product.probes is input_.product.probes
        assert output.product.probe_positions is input_.product.probe_positions
        assert output.product.object_.num_layers == 1
        assert output.product.object_.get_geometry() == product.object_.get_geometry()


# -- refusals ---------------------------------------------------------------------------


def test_a_patch_off_the_canvas_is_refused() -> None:
    probe, positions, data = _far_field_case()
    small = Object(
        array=numpy.ones((1, 40, 40), dtype=complex),
        pixel_geometry=_PIXEL_GEOMETRY,
        center=ObjectCenter(x_m=0.0, y_m=0.0),
    )

    with pytest.raises(ValueError, match='outside the object canvas'):
        _refine(data, _product(_ensemble(probe), positions, small), SpectralRefinementOptions())


def test_probe_pixels_must_match_object_pixels() -> None:
    probe, positions, data = _far_field_case()
    other = Probe(
        array=probe.get_array(),
        pixel_geometry=PixelGeometry(width_m=2 * _PIXEL_SIZE_M, height_m=2 * _PIXEL_SIZE_M),
    )
    product = _product(_ensemble(other), positions, _stxm_dpc(data, positions))

    with pytest.raises(ValueError, match='differ from object pixels'):
        _refine(data, product, SpectralRefinementOptions())


def test_a_multislice_object_is_refused() -> None:
    probe, positions, data = _far_field_case()
    layered = Object(
        array=numpy.ones((2, 64, 64), dtype=complex),
        pixel_geometry=_PIXEL_GEOMETRY,
        center=ObjectCenter(x_m=0.0, y_m=0.0),
        layer_spacing_m=[1e-6],
    )

    with pytest.raises(ValueError, match='single-layer'):
        _refine(data, _product(_ensemble(probe), positions, layered), SpectralRefinementOptions())


# -- registration and compilation --------------------------------------------------------


def test_the_library_offers_the_spectral_algorithm() -> None:
    plugin = PluginRegistry.load_plugins().reconstructor_libraries.find_plugin('ptychodus-torch')
    assert plugin is not None
    assert [reconstructor.name for reconstructor in plugin.strategy] == ['spectral']


@pytest.mark.skipif(not torch.cuda.is_available(), reason='compiles CUDA kernels')
@pytest.mark.parametrize('compile_mode', [SpectralCompile.STATIC, SpectralCompile.DYNAMIC])
def test_compiled_kernels_match_eager_ones(compile_mode: SpectralCompile) -> None:
    data, product = _far_field_product()
    eager = _refine(data, product, SpectralRefinementOptions())[-1]

    compiled = _refine(data, product, SpectralRefinementOptions(compile=compile_mode))[-1]

    _assert_matches(compiled.product.object_.get_array()[0], eager.product.object_.get_array()[0])
