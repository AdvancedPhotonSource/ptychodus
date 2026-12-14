"""Unit tests for generate_diffraction_data in ptychodus.api.simulate.diffraction.

Behaviors verified:
  - Output shapes, dtypes, and basic invariants (non-negativity, no bad pixels)
  - Detector pixel geometry formula (λz / probe_width)
  - Flat object at integer position reproduces |FresnelTransform(probe)|²
  - Subpixel Fourier shift alters the pattern for a non-symmetric probe
  - Incoherent modes accumulate as an intensity sum
  - Poisson noise: applied only when rng is provided, reproducible with fixed seed
  - Multislice: zero inter-layer spacing is the identity; non-zero spacing changes the pattern
"""

import dataclasses

import numpy
import numpy.testing
import pytest

from ptychodus.api.simulate.diffraction import generate_diffraction_data
from ptychodus.api.geometry import PixelGeometry
from ptychodus.api.object import Object, ObjectCenter
from ptychodus.api.probe import Probe, ProbeEnsemble
from ptychodus.api.simulate.probe import rescale_probe_intensity
from ptychodus.api.probe_positions import ProbePosition, ProbePositionSequence
from ptychodus.api.product import Product, ProductMetadata
from ptychodus.api.propagate import (
    AngularSpectrumPropagator,
    ExitWavePropagation,
    FresnelTransformPropagator,
    PropagatorParameters,
)


# ---------------------------------------------------------------------------
# Test constants
# ---------------------------------------------------------------------------

_PHOTON_ENERGY_EV = 10_000.0  # 10 keV X-rays
_DETECTOR_DISTANCE_M = 1.0  # 1 m
_PIXEL_SIZE_M = 75e-9  # 75 nm object/probe pixel
_PROBE_PX = 16  # 16×16 probe
_OBJECT_PX = 64  # 64×64 object (must exceed probe size)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _metadata() -> ProductMetadata:
    return ProductMetadata(
        name='test',
        comments='',
        detector_distance_m=_DETECTOR_DISTANCE_M,
        photon_energy_eV=_PHOTON_ENERGY_EV,
        probe_photon_count=1.0,
        exposure_time_s=1.0,
        mass_attenuation_m2_per_kg=0.0,
        tomography_angle_deg=0.0,
    )


def _pixel_geometry() -> PixelGeometry:
    return PixelGeometry(width_m=_PIXEL_SIZE_M, height_m=_PIXEL_SIZE_M)


def _make_probe_seq(array: numpy.ndarray) -> ProbeEnsemble:
    return ProbeEnsemble(array=array, opr_weights=None, pixel_geometry=_pixel_geometry())


def _random_probe(rng: numpy.random.Generator, num_modes: int = 1) -> numpy.ndarray:
    shape = (num_modes, _PROBE_PX, _PROBE_PX)
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(complex)


def _flat_object(num_layers: int = 1, layer_spacing_m: list[float] = []) -> Object:
    layer = numpy.ones((_OBJECT_PX, _OBJECT_PX), dtype=complex)
    array = numpy.stack([layer] * num_layers) if num_layers > 1 else layer
    return Object(
        array=array,
        pixel_geometry=_pixel_geometry(),
        center=ObjectCenter(x_m=0.0, y_m=0.0),
        layer_spacing_m=layer_spacing_m,
    )


def _make_object(array: numpy.ndarray, layer_spacing_m: list[float] = []) -> Object:
    return Object(
        array=array,
        pixel_geometry=_pixel_geometry(),
        center=ObjectCenter(x_m=0.0, y_m=0.0),
        layer_spacing_m=layer_spacing_m,
    )


def _make_product(
    positions: list[ProbePosition],
    probe_array: numpy.ndarray,
    object_: Object | None = None,
) -> Product:
    if object_ is None:
        object_ = _flat_object()
    return Product(
        metadata=_metadata(),
        probe_positions=ProbePositionSequence(positions),
        probes=_make_probe_seq(probe_array),
        object_=object_,
        losses=[],
    )


def _center_pos(index: int = 0) -> ProbePosition:
    """Probe axis on an exact integer object pixel (dx=dy=0).

    The even object's center sits between its two middle pixels, and the even probe's
    axis on pixel N // 2, so half a pixel past the center puts the axis on a pixel.
    """
    return ProbePosition(index=index, x_m=0.5 * _PIXEL_SIZE_M, y_m=0.5 * _PIXEL_SIZE_M)


def _far_field_intensity(probe_mode: numpy.ndarray, product: Product) -> numpy.ndarray:
    """Return |FresnelTransformPropagator.propagate(probe_mode)|² using the same parameters.

    The Fresnel transform rather than Fraunhofer: the two share an output grid, but
    Fraunhofer drops the input quadratic phase, which is only valid while
    ``N**2 * pixel_fresnel_number_x << 1``. That is 0.012 here, enough to move the
    intensities by about 10% in the corners.
    """
    metadata = product.metadata
    probe_geometry = product.probes.get_geometry()
    params = PropagatorParameters(
        wavelength_m=metadata.photon_wavelength_m,
        width_px=probe_geometry.width_px,
        height_px=probe_geometry.height_px,
        pixel_width_m=probe_geometry.pixel_width_m,
        pixel_height_m=probe_geometry.pixel_height_m,
        propagation_distance_m=metadata.detector_distance_m,
    )
    return numpy.square(numpy.abs(FresnelTransformPropagator(params).propagate(probe_mode)))


# ---------------------------------------------------------------------------
# Output shapes and basic invariants
# ---------------------------------------------------------------------------


class TestOutputProperties:
    def test_patterns_shape(self) -> None:
        probe = _random_probe(numpy.random.default_rng(0))
        result = generate_diffraction_data(_make_product([_center_pos()], probe))
        assert result.get_patterns_shape() == (1, _PROBE_PX, _PROBE_PX)

    def test_patterns_nonnegative(self) -> None:
        probe = _random_probe(numpy.random.default_rng(1))
        result = generate_diffraction_data(_make_product([_center_pos()], probe))
        assert numpy.all(result.get_pattern(0) >= 0.0)

    def test_bad_pixels_all_false(self) -> None:
        probe = _random_probe(numpy.random.default_rng(2))
        result = generate_diffraction_data(_make_product([_center_pos()], probe))
        assert not numpy.any(result.get_bad_pixels())

    def test_pixel_geometry_formula(self) -> None:
        """Detector pixel size equals λz / probe_extent (Fraunhofer reciprocal relation)."""
        probe = _random_probe(numpy.random.default_rng(3))
        product = _make_product([_center_pos()], probe)
        result = generate_diffraction_data(product)

        metadata = product.metadata
        probe_geometry = product.probes.get_geometry()
        lambda_z = metadata.photon_wavelength_m * metadata.detector_distance_m
        pg = result.get_pixel_geometry()

        assert pg.width_m == pytest.approx(lambda_z / probe_geometry.width_m)
        assert pg.height_m == pytest.approx(lambda_z / probe_geometry.height_m)

    @pytest.mark.parametrize('exit_wave_propagation', list(ExitWavePropagation))
    def test_round_trips_the_probe_photon_count(
        self, exit_wave_propagation: ExitWavePropagation
    ) -> None:
        """A probe normalized to ``probe_photon_count`` against a transparent object
        simulates patterns carrying exactly that many photons.

        The end-to-end statement of the scaling convention: a field array holds photons
        per pixel, so ``sum|P|^2`` is the photon count, propagation to the detector
        leaves it alone, and the detector sums the estimator reads back recover what
        went in. Parameterized over every exit-wave propagation because they take
        different propagators, and only the single-FFT one changes pitch.
        """
        photon_count = 1.0e6
        coord = numpy.arange(_PROBE_PX) - _PROBE_PX // 2
        disk = ((coord[:, None] ** 2 + coord[None, :] ** 2) < 12**2).astype(complex)
        probe = rescale_probe_intensity(
            Probe(array=disk, pixel_geometry=_pixel_geometry()), photon_count
        ).get_array()

        metadata = dataclasses.replace(_metadata(), exit_wave_propagation=exit_wave_propagation)
        product = dataclasses.replace(_make_product([_center_pos()], probe), metadata=metadata)

        result = generate_diffraction_data(product)

        assert result.get_patterns()[0].sum() == pytest.approx(photon_count, rel=1e-9)
        assert result.get_detector_sums().max() == pytest.approx(photon_count, rel=1e-6)


# ---------------------------------------------------------------------------
# Pattern values
# ---------------------------------------------------------------------------


class TestPatternValues:
    def test_flat_object_matches_far_field_propagation_of_probe(self) -> None:
        """For an all-ones object at the integer center, exit wave = probe, so the
        pattern must equal |FresnelTransform(probe)|²."""
        rng = numpy.random.default_rng(10)
        probe = _random_probe(rng)  # shape (1, H, W)
        product = _make_product([_center_pos()], probe, _flat_object())

        result = generate_diffraction_data(product)

        # probe[0] is the single incoherent mode; object patch is all ones → no effect
        expected = _far_field_intensity(probe[0], product)
        numpy.testing.assert_allclose(result.get_pattern(0), expected, rtol=1e-12)

    def test_subpixel_shift_changes_pattern(self) -> None:
        """A 0.5-pixel Fourier shift of the probe changes the pattern when the object is non-flat.

        For a flat object, shifting the probe only adds a phase ramp to its FT, leaving
        |FFT(shifted_probe)|² unchanged.  With a non-uniform object the exit wave
        (shifted_probe × object_patch) does differ, producing a distinct far-field pattern.
        """
        rng = numpy.random.default_rng(11)
        probe = _random_probe(rng)

        rng_obj = numpy.random.default_rng(111)
        obj_layer = (
            rng_obj.standard_normal((_OBJECT_PX, _OBJECT_PX))
            + 1j * rng_obj.standard_normal((_OBJECT_PX, _OBJECT_PX))
        ).astype(complex)
        object_ = _make_object(obj_layer)

        pos_int = ProbePosition(index=0, x_m=0.0, y_m=0.0)
        pos_half = ProbePosition(index=0, x_m=0.5 * _PIXEL_SIZE_M, y_m=0.0)

        result_int = generate_diffraction_data(_make_product([pos_int], probe, object_))
        result_half = generate_diffraction_data(_make_product([pos_half], probe, object_))

        assert not numpy.allclose(result_int.get_pattern(0), result_half.get_pattern(0))

    def test_incoherent_modes_accumulate_as_intensity_sum(self) -> None:
        """Pattern from two incoherent modes equals the sum of each mode's pattern."""
        rng = numpy.random.default_rng(12)
        probe_two = _random_probe(rng, num_modes=2)  # shape (2, H, W)
        object_ = _flat_object()
        pos = _center_pos()

        result_both = generate_diffraction_data(_make_product([pos], probe_two, object_))
        result_m0 = generate_diffraction_data(_make_product([pos], probe_two[0:1], object_))
        result_m1 = generate_diffraction_data(_make_product([pos], probe_two[1:2], object_))

        expected = result_m0.get_pattern(0) + result_m1.get_pattern(0)
        numpy.testing.assert_allclose(result_both.get_pattern(0), expected, rtol=1e-12)


# ---------------------------------------------------------------------------
# Poisson noise
# ---------------------------------------------------------------------------


class TestPoissonNoise:
    def test_no_rng_gives_deterministic_result(self) -> None:
        """Without an rng the function is deterministic: two calls return identical patterns."""
        probe = _random_probe(numpy.random.default_rng(20))
        product = _make_product([_center_pos()], probe)
        result_a = generate_diffraction_data(product)
        result_b = generate_diffraction_data(product)
        numpy.testing.assert_array_equal(result_a.get_pattern(0), result_b.get_pattern(0))

    def test_rng_produces_nonnegative_integer_valued_floats(self) -> None:
        """Poisson samples are non-negative and integer-valued (stored as float)."""
        rng = numpy.random.default_rng(21)
        probe = _random_probe(rng) * 1e4  # amplify so counts are meaningful
        result = generate_diffraction_data(
            _make_product([_center_pos()], probe),
            rng=numpy.random.default_rng(99),
        )
        pattern = result.get_pattern(0)
        assert numpy.all(pattern >= 0.0)
        numpy.testing.assert_array_equal(pattern, numpy.floor(pattern))

    def test_noise_reproducible_with_same_seed(self) -> None:
        """Identical rng seeds yield identical noisy patterns."""
        probe = _random_probe(numpy.random.default_rng(22)) * 1e4
        product = _make_product([_center_pos()], probe)
        result_a = generate_diffraction_data(product, rng=numpy.random.default_rng(42))
        result_b = generate_diffraction_data(product, rng=numpy.random.default_rng(42))
        numpy.testing.assert_array_equal(result_a.get_pattern(0), result_b.get_pattern(0))

    def test_noise_differs_from_noiseless(self) -> None:
        """Applying Poisson noise changes the pattern values."""
        probe = _random_probe(numpy.random.default_rng(23)) * 1e4
        product = _make_product([_center_pos()], probe)
        result_clean = generate_diffraction_data(product)
        result_noisy = generate_diffraction_data(product, rng=numpy.random.default_rng(0))
        assert not numpy.array_equal(result_clean.get_pattern(0), result_noisy.get_pattern(0))


# ---------------------------------------------------------------------------
# Multislice propagation
# ---------------------------------------------------------------------------


class TestMultislice:
    def test_zero_spacing_two_layers_matches_single_layer(self) -> None:
        """Two all-ones layers with zero inter-layer spacing is equivalent to one layer.

        At spacing=0 the AngularSpectrumPropagator transfer function is exp(0)=1,
        so propagation is the identity and the multislice reduces to the single-slice result.
        """
        rng = numpy.random.default_rng(30)
        probe = _random_probe(rng)
        pos = _center_pos()

        result_one = generate_diffraction_data(_make_product([pos], probe, _flat_object(1)))
        result_two = generate_diffraction_data(_make_product([pos], probe, _flat_object(2, [0.0])))

        numpy.testing.assert_allclose(
            result_one.get_pattern(0), result_two.get_pattern(0), rtol=1e-12
        )

    def test_nonzero_spacing_changes_pattern(self) -> None:
        """Non-zero inter-layer spacing modifies the wavefield and therefore the pattern."""
        rng_probe = numpy.random.default_rng(31)
        rng_obj = numpy.random.default_rng(32)
        probe = _random_probe(rng_probe)
        pos = _center_pos()

        layer = (
            rng_obj.standard_normal((_OBJECT_PX, _OBJECT_PX))
            + 1j * rng_obj.standard_normal((_OBJECT_PX, _OBJECT_PX))
        ).astype(complex)
        two_layer = numpy.stack([layer, layer])

        object_zero = _make_object(two_layer.copy(), layer_spacing_m=[0.0])
        object_nonzero = _make_object(two_layer.copy(), layer_spacing_m=[1e-3])

        result_zero = generate_diffraction_data(_make_product([pos], probe, object_zero))
        result_nonzero = generate_diffraction_data(_make_product([pos], probe, object_nonzero))

        assert not numpy.allclose(result_zero.get_pattern(0), result_nonzero.get_pattern(0))


# ---------------------------------------------------------------------------
# Multi-position iteration (regression: zip(positions, probes) silently
# truncated to a single position when OPR weights were absent)
# ---------------------------------------------------------------------------


class TestMultiPositionWithoutOpr:
    def test_all_positions_populated_without_opr_weights(self) -> None:
        """With multiple probe positions and no OPR weights, every output pattern
        must be populated — not just the first."""
        rng = numpy.random.default_rng(40)
        probe = _random_probe(rng)
        positions = [
            ProbePosition(index=0, x_m=-8 * _PIXEL_SIZE_M, y_m=0.0),
            ProbePosition(index=1, x_m=0.0, y_m=0.0),
            ProbePosition(index=2, x_m=+8 * _PIXEL_SIZE_M, y_m=0.0),
        ]
        # _make_probe_seq constructs a ProbeEnsemble with opr_weights=None.
        product = _make_product(positions, probe, _flat_object())

        result = generate_diffraction_data(product)
        assert result.get_patterns_shape() == (3, _PROBE_PX, _PROBE_PX)
        # The bug symptom was patterns[1:] all zero. Assert every position has signal.
        for i in range(3):
            assert numpy.sum(result.get_pattern(i)) > 0.0


# ---------------------------------------------------------------------------
# Near field
# ---------------------------------------------------------------------------


# Angular spectrum is the correctly-sampled choice while z <= N dx^2 / lambda, which is
# 0.73 mm for this 16 x 16 grid at 75 nm. These distances sit well inside that, so the
# geometry is genuinely near field rather than merely declared so.
_NEAR_FIELD_DISTANCE_M = 1e-4
_NEAR_FIELD_FOCUS_M = 1e-5
_NEAR_FIELD_MAGNIFICATION = 9.0  # |(1e-4 - 1e-5) / 1e-5|


def _near_field_product(
    probe_array: numpy.ndarray,
    *,
    focus_object_distance_m: float = 0.0,
    detector_distance_m: float = _NEAR_FIELD_DISTANCE_M,
) -> Product:
    """A product declaring near-field propagation, optionally through a cone."""
    return dataclasses.replace(
        _make_product([_center_pos()], probe_array, _flat_object()),
        metadata=dataclasses.replace(
            _metadata(),
            exit_wave_propagation=ExitWavePropagation.ANGULAR_SPECTRUM,
            focus_object_distance_m=focus_object_distance_m,
            detector_distance_m=detector_distance_m,
        ),
    )


class TestNearField:
    """A near-field product propagates in the equivalent parallel-beam geometry, then
    reports the detector pitch scaled back up by the magnification.
    """

    def test_parallel_beam_detector_pitch_equals_the_probe_pitch(self) -> None:
        """At M = 1 the object grid and the detector grid coincide; angular spectrum
        preserves pitch, so the reported detector pitch is the probe pitch."""
        probe = _random_probe(numpy.random.default_rng(50))

        result = generate_diffraction_data(_near_field_product(probe))

        assert result.get_pixel_geometry().width_m == pytest.approx(_PIXEL_SIZE_M)
        assert result.get_pixel_geometry().height_m == pytest.approx(_PIXEL_SIZE_M)

    def test_parallel_beam_does_not_report_the_far_field_pitch(self) -> None:
        probe = _random_probe(numpy.random.default_rng(51))
        far = dataclasses.replace(
            _near_field_product(probe),
            metadata=dataclasses.replace(
                _metadata(),
                exit_wave_propagation=ExitWavePropagation.FRAUNHOFER,
                detector_distance_m=_NEAR_FIELD_DISTANCE_M,
            ),
        )

        near_pitch = generate_diffraction_data(_near_field_product(probe)).get_pixel_geometry()
        far_pitch = generate_diffraction_data(far).get_pixel_geometry()

        assert near_pitch.width_m != pytest.approx(far_pitch.width_m)

    def test_cone_beam_detector_pitch_is_scaled_by_the_magnification(self) -> None:
        """The scaling theorem maps the equivalent plane back onto the real detector."""
        probe = _random_probe(numpy.random.default_rng(52))
        product = _near_field_product(probe, focus_object_distance_m=_NEAR_FIELD_FOCUS_M)

        result = generate_diffraction_data(product)

        assert result.get_pixel_geometry().width_m == pytest.approx(
            _PIXEL_SIZE_M * _NEAR_FIELD_MAGNIFICATION
        )

    def test_detector_at_the_focus_raises(self) -> None:
        probe = _random_probe(numpy.random.default_rng(53))
        product = _near_field_product(probe, focus_object_distance_m=_NEAR_FIELD_DISTANCE_M)

        with pytest.raises(ValueError, match='magnification'):
            generate_diffraction_data(product)

    def test_matches_a_directly_constructed_angular_spectrum_propagator(self) -> None:
        """The forward model must agree with the propagator applied by hand."""
        probe = _random_probe(numpy.random.default_rng(54))
        product = _near_field_product(probe)

        result = generate_diffraction_data(product)

        params = PropagatorParameters(
            wavelength_m=product.metadata.photon_wavelength_m,
            width_px=_PROBE_PX,
            height_px=_PROBE_PX,
            pixel_width_m=_PIXEL_SIZE_M,
            pixel_height_m=_PIXEL_SIZE_M,
            propagation_distance_m=_NEAR_FIELD_DISTANCE_M,
        )
        expected = numpy.square(numpy.abs(AngularSpectrumPropagator(params).propagate(probe[0])))

        numpy.testing.assert_allclose(result.get_pattern(0), expected, rtol=1e-12)

    def test_the_propagator_follows_the_declaration_and_warns_when_undersampled(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """An angular-spectrum product keeps the projected grid even where the geometry
        undersamples it, so its reported pitch stays the one the product declares."""
        probe = _random_probe(numpy.random.default_rng(56))
        # 1 m is three orders beyond the angular-spectrum crossover for this grid.
        product = _near_field_product(probe, detector_distance_m=_DETECTOR_DISTANCE_M)

        with caplog.at_level('WARNING', logger='ptychodus.api.propagate'):
            result = generate_diffraction_data(product)

        assert result.get_pixel_geometry().width_m == pytest.approx(_PIXEL_SIZE_M)
        assert 'undersamples' in caplog.text

    def test_a_fresnel_transform_cone_beam_reports_the_fraunhofer_pitch(self) -> None:
        """The Fresnel transform propagates the lab-frame distance onto the reciprocal
        grid, so the magnification never enters the reported pitch."""
        probe = _random_probe(numpy.random.default_rng(57))
        product = _near_field_product(
            probe,
            focus_object_distance_m=_NEAR_FIELD_FOCUS_M,
            detector_distance_m=_DETECTOR_DISTANCE_M,
        )
        product = dataclasses.replace(
            product,
            metadata=dataclasses.replace(
                product.metadata, exit_wave_propagation=ExitWavePropagation.FRESNEL_TRANSFORM
            ),
        )

        result = generate_diffraction_data(product)

        far_field_pitch_m = (
            product.metadata.photon_wavelength_m
            * _DETECTOR_DISTANCE_M
            / (_PROBE_PX * _PIXEL_SIZE_M)
        )
        assert result.get_pixel_geometry().width_m == pytest.approx(far_field_pitch_m)

    def test_far_field_product_is_unaffected_by_the_near_field_path(self) -> None:
        """The regime is read off the product, so a far-field one must be untouched."""
        probe = _random_probe(numpy.random.default_rng(55))
        product = _make_product([_center_pos()], probe, _flat_object())

        result = generate_diffraction_data(product)

        expected = _far_field_intensity(probe[0], product)
        numpy.testing.assert_allclose(result.get_pattern(0), expected, rtol=1e-12)


# ---------------------------------------------------------------------------
# Detector maps
# ---------------------------------------------------------------------------


class TestDetectorMaps:
    def test_flat_field_scales_and_background_adds_before_noise(self) -> None:
        probe = _random_probe(numpy.random.default_rng(10))
        product = _make_product([_center_pos()], probe)
        flat_field = numpy.linspace(0.5, 1.5, _PROBE_PX * _PROBE_PX).reshape(_PROBE_PX, _PROBE_PX)
        background = numpy.full((_PROBE_PX, _PROBE_PX), 2.5)

        ideal = generate_diffraction_data(product).get_pattern(0)
        detected = generate_diffraction_data(product, background=background, flat_field=flat_field)

        numpy.testing.assert_allclose(detected.get_pattern(0), flat_field * ideal + background)

    def test_the_maps_travel_with_the_simulated_data(self) -> None:
        probe = _random_probe(numpy.random.default_rng(11))
        background = numpy.full((_PROBE_PX, _PROBE_PX), 1.0)

        result = generate_diffraction_data(
            _make_product([_center_pos()], probe), background=background
        )

        numpy.testing.assert_array_equal(result.get_background(), background)
        assert result.get_flat_field() is None

    def test_a_map_off_the_pattern_grid_is_rejected(self) -> None:
        probe = _random_probe(numpy.random.default_rng(12))

        with pytest.raises(ValueError, match='Flat field shape'):
            generate_diffraction_data(
                _make_product([_center_pos()], probe), flat_field=numpy.ones((3, 3))
            )

    def test_noise_is_drawn_around_the_detected_intensity(self) -> None:
        probe = _random_probe(numpy.random.default_rng(13))
        product = _make_product([_center_pos()], probe)
        background = numpy.full((_PROBE_PX, _PROBE_PX), 50.0)
        expected = generate_diffraction_data(product, background=background).get_pattern(0)
        rng = numpy.random.default_rng(14)

        draws = numpy.stack(
            [
                generate_diffraction_data(product, rng, background=background).get_pattern(0)
                for _ in range(200)
            ]
        )

        # Poisson: the grand mean of 200 patterns of 256 pixels at about 52 counts has relative
        # standard error 1 / sqrt(52 * 200 * 256) = 6e-4, so the bound is about four of them.
        numpy.testing.assert_allclose(draws.mean(axis=0).mean(), expected.mean(), rtol=2.5e-3)
