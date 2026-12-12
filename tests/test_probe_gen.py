"""Unit tests for probe generation functions in ptychodus.api.simulate.probe."""

from typing import Any
import functools
import math

import numpy
import numpy.testing
import pytest
from pydantic import ValidationError

from ptychodus.api.accumulate import compute_diffraction_moments
from ptychodus.api.assemble import AssembledDiffractionData
from ptychodus.api.diffraction import DetectorBackground
from ptychodus.api.geometry import (
    HermiteMode,
    ImageExtent,
    LegendreMode,
    PixelGeometry,
    ZernikeMode,
)
from ptychodus.api.moments import compute_intensity_moments
from ptychodus.api.probe import Probe, ProbeGeometry
from ptychodus.api.simulate.probe import (
    apply_defocus_phase,
    propagate_probe,
    DEFAULT_INCOHERENT_MODE_STRATEGY,
    FresnelZonePlate,
    ProbeDerivativeStrategy,
    ProbeModeDecayType,
    ProbeMomentPolynomialStrategy,
    _annulus_coverage,
    _gram_schmidt,
    _interval_coverage,
    GaussianSchellStrategy,
    IncoherentModeStrategy,
    KirkpatrickBaezMirror,
    KirkpatrickBaezMirrorPair,
    generate_kb_mirror_probe,
    generate_mirror_figure_error,
    generate_average_pattern_probe,
    generate_coherent_probe_modes,
    generate_disk_probe,
    generate_fresnel_zone_plate_probe,
    generate_hermite_gauss_probe,
    RandomPhaseRampStrategy,
    generate_incoherent_probe_modes,
    generate_rectangular_probe,
    generate_zernike_probe,
    generate_super_gaussian_probe,
    remove_defocus_phase,
    to_reconstruction_frame,
)
from ptychodus.api.propagate import (
    AngularSpectrumPropagator,
    ExitWavePropagation,
    FresnelTransformPropagator,
    compute_far_field_pixel_geometry,
    PropagatorParameters,
    intensity,
)
from ptychodus.api.constants import PI


PIXEL_GEOMETRY = PixelGeometry(width_m=1e-8, height_m=1e-8)


def _make_single_mode_probe(height: int = 16, width: int = 16, seed: int = 0) -> Probe:
    rng = numpy.random.default_rng(seed)
    array = rng.standard_normal((1, height, width)) + 1j * rng.standard_normal((1, height, width))
    return Probe(array=array, pixel_geometry=PIXEL_GEOMETRY)


class TestGenerateIncoherentProbeModes:
    def test_orthogonalization_applied_when_expanding_from_one_mode(self) -> None:
        """Regression test: orthogonalization must run even when the input has only 1 mode.

        Before the fix, the guard was ``array_in.shape[-3] > 1`` which is always False
        when starting from a single-mode probe, so orthogonalization was silently skipped.
        """
        rng = numpy.random.default_rng(42)
        probe = _make_single_mode_probe()
        num_modes = 4

        result = generate_incoherent_probe_modes(
            probe, num_modes, strategy=RandomPhaseRampStrategy(rng), orthogonalize=True
        )

        array = result.get_array()
        assert array.shape[0] == num_modes

        # Flatten each mode to a row and check pairwise inner products ≈ 0
        modes = array.reshape(num_modes, -1)
        for i in range(num_modes):
            for j in range(i + 1, num_modes):
                dot = numpy.abs(numpy.vdot(modes[i], modes[j]))
                norm_i = numpy.linalg.norm(modes[i])
                norm_j = numpy.linalg.norm(modes[j])
                # Normalise so the tolerance is scale-independent
                assert dot / (norm_i * norm_j) < 1e-10, (
                    f'Modes {i} and {j} are not orthogonal (|<i|j>|/(||i||·||j||) = {dot / (norm_i * norm_j):.3e})'
                )

    def test_orthogonalization_skipped_when_disabled(self) -> None:
        """With orthogonalize=False the output modes need not be orthogonal."""
        rng = numpy.random.default_rng(0)
        probe = _make_single_mode_probe()

        result = generate_incoherent_probe_modes(
            probe, 3, strategy=RandomPhaseRampStrategy(rng), orthogonalize=False
        )

        # Just verify shape and no NaNs — orthogonality is NOT required here.
        array = result.get_array()
        assert array.shape[0] == 3
        assert not numpy.isnan(array).any()

    def test_single_output_mode_unchanged(self) -> None:
        """A single-element weight list should return a probe with one mode."""
        rng = numpy.random.default_rng(7)
        probe = _make_single_mode_probe()

        result = generate_incoherent_probe_modes(
            probe, 1, strategy=RandomPhaseRampStrategy(rng), orthogonalize=True
        )

        assert result.get_array().shape[0] == 1

    def test_intensity_weights_respected(self) -> None:
        """Output mode intensities should be proportional to the requested weights."""
        rng = numpy.random.default_rng(99)
        probe = _make_single_mode_probe()
        strategy = RandomPhaseRampStrategy(rng, decay_ratio=0.5)

        result = generate_incoherent_probe_modes(probe, 3, strategy=strategy, orthogonalize=True)

        array = result.get_array()
        intensities = numpy.array([numpy.sum(numpy.abs(array[m]) ** 2) for m in range(3)])
        ratios = intensities / intensities[0]
        expected = numpy.array([1.0, 0.5, 0.25])
        numpy.testing.assert_allclose(ratios, expected, rtol=1e-6)


class TestGenerateCoherentProbeModes:
    def _make_multimode_probe(self, num_imodes: int = 5, seed: int = 3) -> Probe:
        rng = numpy.random.default_rng(seed)
        single = _make_single_mode_probe(seed=seed)
        strategy = RandomPhaseRampStrategy(rng, decay_ratio=1.0)
        return generate_incoherent_probe_modes(
            single, num_imodes, strategy=strategy, orthogonalize=True
        )

    def test_eigenmode_incoherent_slots_are_all_nonzero(self) -> None:
        """Regression test: eigenmodes must fill every incoherent mode.

        Before the fix only incoherent slot 0 of each eigenmode was populated,
        leaving zero-power slots that trigger a 0/0 -> NaN in a downstream
        Gram-Schmidt orthogonalization (segfault/abort on a GPU backend).
        """
        rng = numpy.random.default_rng(11)
        num_imodes = 5
        num_cmodes = 2
        probe = self._make_multimode_probe(num_imodes=num_imodes)

        result = generate_coherent_probe_modes(rng, probe, num_cmodes=num_cmodes, num_positions=8)

        array = result.get_array()
        assert array.shape == (num_cmodes, num_imodes, probe.height_px, probe.width_px)
        assert not numpy.isnan(array).any()

        for cmode in range(1, num_cmodes):
            for imode in range(num_imodes):
                power = numpy.sum(intensity(array[cmode, imode]))
                assert power > 0.0, f'eigenmode ({cmode}, {imode}) has zero power'

    def test_opr_weights_shape_and_main_column(self) -> None:
        rng = numpy.random.default_rng(12)
        probe = self._make_multimode_probe(num_imodes=3)

        result = generate_coherent_probe_modes(rng, probe, num_cmodes=2, num_positions=8)

        weights = result.get_opr_weights()
        assert weights.shape == (8, 2)
        numpy.testing.assert_array_equal(weights[:, 0], numpy.ones(8))

    def test_single_coherent_mode_has_no_opr_weights(self) -> None:
        rng = numpy.random.default_rng(13)
        probe = self._make_multimode_probe(num_imodes=3)

        result = generate_coherent_probe_modes(rng, probe, num_cmodes=1, num_positions=8)

        assert result.get_array().shape[0] == 1
        assert result.get_opr_weights_or_none() is None


def _probe_geometry(height_px: int = 16, width_px: int = 16) -> ProbeGeometry:
    return ProbeGeometry(
        width_px=width_px,
        height_px=height_px,
        pixel_width_m=PIXEL_GEOMETRY.width_m,
        pixel_height_m=PIXEL_GEOMETRY.height_m,
    )


# A grid fine and wide enough that sampling error stays well below the tolerances below:
# both waists span many pixels, and three waists fit inside the half-width. Odd, so a
# pixel sits exactly on each axis and exactly one waist out.
_HG_GEOMETRY = ProbeGeometry(width_px=257, height_px=257, pixel_width_m=20e-9, pixel_height_m=20e-9)
_HG_WAIST_X_M = 25 * 20e-9
_HG_WAIST_Y_M = 15 * 20e-9
_HG_WAVELENGTH_M = 1.0e-10


def _hermite_gauss(modes: list[HermiteMode]) -> numpy.ndarray:
    return generate_hermite_gauss_probe(
        _HG_GEOMETRY,
        modes,
        beam_waist_x_m=_HG_WAIST_X_M,
        beam_waist_y_m=_HG_WAIST_Y_M,
        photon_wavelength_m=_HG_WAVELENGTH_M,
    ).get_array()[0]


def _power(array: numpy.ndarray) -> float:
    return float(numpy.sum(numpy.abs(array) ** 2)) * 20e-9 * 20e-9


class TestGenerateHermiteGaussProbe:
    def test_returns_probe_with_input_pixel_geometry(self) -> None:
        geometry = _probe_geometry()
        result = generate_hermite_gauss_probe(
            geometry,
            [HermiteMode(1.0, 0, 0)],
            beam_waist_x_m=1e-7,
            beam_waist_y_m=1e-7,
            photon_wavelength_m=_HG_WAVELENGTH_M,
        )
        assert result.get_pixel_geometry() == geometry.get_pixel_geometry()

    def test_returns_probe_with_geometry_shape(self) -> None:
        geometry = _probe_geometry(height_px=12, width_px=20)
        result = generate_hermite_gauss_probe(
            geometry,
            [HermiteMode(1.0, 1, 2)],
            beam_waist_x_m=1e-7,
            beam_waist_y_m=1e-7,
            photon_wavelength_m=_HG_WAVELENGTH_M,
        )
        array = result.get_array()
        # Probe packs incoherent modes in a leading dim: (num_modes, height, width).
        assert array.shape[-2:] == (geometry.height_px, geometry.width_px)
        assert numpy.iscomplexobj(array)

    def test_empty_modes_returns_zero_probe(self) -> None:
        geometry = _probe_geometry()
        result = generate_hermite_gauss_probe(
            geometry,
            [],
            beam_waist_x_m=1e-7,
            beam_waist_y_m=1e-7,
            photon_wavelength_m=_HG_WAVELENGTH_M,
        )
        array = result.get_array()
        assert array.shape[-2:] == (geometry.height_px, geometry.width_px)
        numpy.testing.assert_array_equal(array, numpy.zeros_like(array))

    def test_linearity_over_modes(self) -> None:
        """Sum of probes from individual modes equals the probe from the combined list."""
        modes = [HermiteMode(2.0 + 1j, 1, 0), HermiteMode(-0.5j, 0, 2), HermiteMode(0.7, 2, 1)]

        combined = _hermite_gauss(modes)
        separate = sum(_hermite_gauss([mode]) for mode in modes)

        numpy.testing.assert_allclose(combined, separate, atol=1e-12)

    def test_the_fundamental_mode_falls_to_one_over_e_squared_at_each_waist(self) -> None:
        intensity = numpy.abs(_hermite_gauss([HermiteMode(1.0, 0, 0)])) ** 2
        center = 128

        assert intensity[center, center + 25] / intensity[center, center] == pytest.approx(
            numpy.exp(-2.0)
        )
        assert intensity[center + 15, center] / intensity[center, center] == pytest.approx(
            numpy.exp(-2.0)
        )

    @pytest.mark.parametrize(
        ('order_x', 'order_y'), [(m, n) for m in range(4) for n in range(4 - m)]
    )
    def test_each_mode_is_confined_to_a_few_waists(self, order_x: int, order_y: int) -> None:
        """The envelope gives the probe a finite extent; bare polynomials filled the grid."""
        intensity = numpy.abs(_hermite_gauss([HermiteMode(1.0, order_x, order_y)])) ** 2
        coords = _HG_GEOMETRY.get_transverse_coordinates()
        inside = (numpy.abs(coords.x_m) <= 3.0 * _HG_WAIST_X_M) & (
            numpy.abs(coords.y_m) <= 3.0 * _HG_WAIST_Y_M
        )

        assert intensity[inside].sum() / intensity.sum() > 0.999

    def test_the_first_modes_are_orthonormal(self) -> None:
        orders = [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)]
        arrays = [_hermite_gauss([HermiteMode(1.0, m, n)]) for m, n in orders]
        gram = numpy.array([[numpy.vdot(a, b) * 20e-9 * 20e-9 for b in arrays] for a in arrays])

        # The pixel sum of a smooth mode that vanishes at the window edge converges
        # exponentially, so the sampled modes are orthonormal to roundoff.
        numpy.testing.assert_allclose(gram, numpy.eye(len(orders)), atol=1e-12)

    def test_a_coefficient_scales_its_mode_power_by_its_squared_magnitude(self) -> None:
        coefficient = 1.7 - 0.3j

        power = _power(_hermite_gauss([HermiteMode(coefficient, 2, 1)]))

        # Exact to roundoff, as the orthonormality above is.
        assert power == pytest.approx(abs(coefficient) ** 2, rel=1e-12)

    @pytest.mark.parametrize(('waist_x_m', 'waist_y_m'), [(0.0, 1e-7), (1e-7, -1e-7)])
    def test_a_non_positive_waist_is_refused(self, waist_x_m: float, waist_y_m: float) -> None:
        with pytest.raises(ValueError, match='waists must be positive'):
            generate_hermite_gauss_probe(
                _probe_geometry(),
                [HermiteMode(1.0, 0, 0)],
                beam_waist_x_m=waist_x_m,
                beam_waist_y_m=waist_y_m,
                photon_wavelength_m=_HG_WAVELENGTH_M,
            )


_HG_MIXED_MODES = [
    HermiteMode(1.0, 0, 0),
    HermiteMode(0.5j, 1, 0),
    HermiteMode(-0.3 + 0.2j, 0, 2),
    HermiteMode(0.4, 1, 1),
]


def _hermite_gauss_at(modes: list[HermiteMode], defocus_distance_m: float) -> numpy.ndarray:
    return generate_hermite_gauss_probe(
        _HG_GEOMETRY,
        modes,
        beam_waist_x_m=_HG_WAIST_X_M,
        beam_waist_y_m=_HG_WAIST_Y_M,
        photon_wavelength_m=_HG_WAVELENGTH_M,
        defocus_distance_m=defocus_distance_m,
    ).get_array()[0]


def _rayleigh_range_m(beam_waist_m: float) -> float:
    return PI * beam_waist_m**2 / _HG_WAVELENGTH_M


class TestHermiteGaussPastTheWaist:
    """The closed form a Hermite-Gauss superposition takes a defocus past its waist."""

    # About one Rayleigh range of the narrower axis, either side of the focus.
    @pytest.mark.parametrize('defocus_distance_m', [3.0e-3, -3.0e-3])
    def test_it_is_the_waist_field_propagated(self, defocus_distance_m: float) -> None:
        """Pins the curvature and the Gouy phase, signs included, on an astigmatic beam."""
        waist = Probe(
            array=_hermite_gauss_at(_HG_MIXED_MODES, 0.0),
            pixel_geometry=_HG_GEOMETRY.get_pixel_geometry(),
        )
        propagated = propagate_probe(
            waist,
            photon_wavelength_m=_HG_WAVELENGTH_M,
            propagation_distance_m=defocus_distance_m,
        ).get_array()[0]

        analytic = _hermite_gauss_at(_HG_MIXED_MODES, defocus_distance_m)

        # The angular spectrum carries a piston the closed form leaves out.
        overlap = numpy.vdot(analytic, propagated)
        propagated *= numpy.conj(overlap) / abs(overlap)
        # The paraxial error is about k theta**4 z / 8, some 1e-9 rad at these waists, and
        # the beam stays well inside the periodic grid; 1e-6 of the peak bounds both.
        numpy.testing.assert_allclose(
            analytic, propagated, rtol=0.0, atol=1e-6 * numpy.abs(analytic).max()
        )

    def test_the_fundamental_width_follows_the_rayleigh_range(self) -> None:
        defocus_distance_m = 3.0e-3
        intensity = numpy.abs(_hermite_gauss_at([HermiteMode(1.0, 0, 0)], defocus_distance_m)) ** 2
        moments = compute_intensity_moments(intensity)

        for variance_px2, waist_m in (
            (moments.covariance_xx_px2, _HG_WAIST_X_M),
            (moments.covariance_yy_px2, _HG_WAIST_Y_M),
        ):
            width_m = waist_m * math.hypot(1.0, defocus_distance_m / _rayleigh_range_m(waist_m))
            # The 1/e**2 radius is twice the intensity's standard deviation.
            assert 2.0 * math.sqrt(float(variance_px2)) * 20e-9 == pytest.approx(width_m, rel=1e-4)

    def test_every_mode_keeps_its_power(self) -> None:
        at_waist = _power(_hermite_gauss_at(_HG_MIXED_MODES, 0.0))

        assert _power(_hermite_gauss_at(_HG_MIXED_MODES, 3.0e-3)) == pytest.approx(
            at_waist, rel=1e-6
        )

    def test_a_curvature_the_grid_cannot_sample_warns(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A focus of half a pixel spreads faster than the probe pixels can follow."""
        waist_m = 10e-9
        geometry = ProbeGeometry(
            width_px=64, height_px=64, pixel_width_m=20e-9, pixel_height_m=20e-9
        )

        with caplog.at_level('WARNING', logger='ptychodus.api.simulate.probe'):
            generate_hermite_gauss_probe(
                geometry,
                [HermiteMode(1.0, 0, 0)],
                beam_waist_x_m=waist_m,
                beam_waist_y_m=waist_m,
                photon_wavelength_m=_HG_WAVELENGTH_M,
                defocus_distance_m=10.0 * PI * waist_m**2 / _HG_WAVELENGTH_M,
            )

        assert 'Defocus phase is aliased' in caplog.text
        # A Gaussian beam is exact at any Fresnel number, so that check does not run.
        assert 'Fresnel number' not in caplog.text


_PUPIL_SIZE_PX = 129
_PUPIL_CENTER_PX = _PUPIL_SIZE_PX // 2
_DECIMAL_PIXEL_M = 1e-8
_BINARY_PIXEL_M = 2.0**-27


def _pupil_geometry(pixel_m: float) -> ProbeGeometry:
    """Odd, so a flip is about the center pixel."""
    return ProbeGeometry(
        width_px=_PUPIL_SIZE_PX,
        height_px=_PUPIL_SIZE_PX,
        pixel_width_m=pixel_m,
        pixel_height_m=pixel_m,
    )


def _disk(pixel_m: float, radius_m: float, num_subsamples_per_axis: int = 4) -> numpy.ndarray:
    return generate_disk_probe(
        _pupil_geometry(pixel_m),
        radius_m=radius_m,
        num_subsamples_per_axis=num_subsamples_per_axis,
    ).get_array()[0]


def _high_frequency_fraction(array: numpy.ndarray) -> float:
    """The fraction of the power spectrum beyond half the Nyquist frequency on either axis."""
    power = numpy.abs(numpy.fft.fft2(array)) ** 2
    frequency = numpy.abs(numpy.fft.fftfreq(array.shape[-1]))
    is_high = numpy.maximum(frequency[:, numpy.newaxis], frequency[numpy.newaxis, :]) > 0.25
    return float(power[is_high].sum() / power.sum())


class TestAntialiasedPupils:
    """Hard-edged pupils are box filtered, so an edge pixel transmits its open fraction."""

    @pytest.mark.parametrize(
        ('position_px', 'expected'), [(0.0, 1.0), (4.0, 0.5), (3.75, 0.75), (4.5, 0.0), (6.0, 0.0)]
    )
    def test_an_interval_covers_each_pixel_by_its_overlap(
        self, position_px: float, expected: float
    ) -> None:
        coverage = _interval_coverage(
            numpy.array([position_px, -position_px]), half_width_m=4.0, pixel_size_m=1.0
        )

        numpy.testing.assert_allclose(coverage, expected)

    def test_a_disk_transmits_its_area(self) -> None:
        radius_m = 50 * _BINARY_PIXEL_M

        area_m2 = _disk(_BINARY_PIXEL_M, radius_m).real.sum() * _BINARY_PIXEL_M**2

        # Measured 9.8e-5 at four subsamples per axis, against 1.1e-3 point sampled.
        assert area_m2 == pytest.approx(PI * radius_m**2, rel=2e-4)

    def test_a_rim_pixel_on_the_axis_is_half_open(self) -> None:
        """Its cell centers sit at odd eighths of a pixel, none on a whole-pixel circle."""
        array = _disk(_BINARY_PIXEL_M, 50 * _BINARY_PIXEL_M)

        assert array[_PUPIL_CENTER_PX, _PUPIL_CENTER_PX + 50] == 0.5
        assert array[_PUPIL_CENTER_PX - 50, _PUPIL_CENTER_PX] == 0.5

    def test_a_disk_is_symmetric_about_its_center_pixel(self) -> None:
        array = _disk(_DECIMAL_PIXEL_M, 4.37e-7)

        numpy.testing.assert_array_equal(array, array[::-1, :])
        numpy.testing.assert_array_equal(array, array[:, ::-1])
        numpy.testing.assert_array_equal(array, array.T)

    def test_an_annulus_is_the_outer_disk_less_the_inner(self) -> None:
        geometry = _pupil_geometry(_DECIMAL_PIXEL_M)
        coords = geometry.get_transverse_coordinates()
        coverage = functools.partial(
            _annulus_coverage,
            coords.x_m,
            coords.y_m,
            pixel_width_m=_DECIMAL_PIXEL_M,
            pixel_height_m=_DECIMAL_PIXEL_M,
            num_subsamples_per_axis=4,
        )

        annulus = coverage(outer_radius_m=5e-7, inner_radius_m=1.7e-7)
        outer = coverage(outer_radius_m=5e-7)
        inner = coverage(outer_radius_m=1.7e-7)

        # A cell center exactly on the inner rim belongs to both, which these radii avoid.
        numpy.testing.assert_allclose(annulus, outer - inner, atol=1e-12)

    def test_a_tiny_change_of_size_changes_the_edge_by_at_most_a_cell(self) -> None:
        """On the decimal sizes whose edge pixels the point-sampled mask dropped."""
        geometry = _pupil_geometry(_DECIMAL_PIXEL_M)
        disk_change = _disk(_DECIMAL_PIXEL_M, 5e-7 * (1 + 1e-12)) - _disk(_DECIMAL_PIXEL_M, 5e-7)
        rectangle_change = (
            generate_rectangular_probe(
                geometry, width_m=9.6e-7 * (1 + 1e-12), height_m=2.4e-7 * (1 + 1e-12)
            ).get_array()
            - generate_rectangular_probe(geometry, width_m=9.6e-7, height_m=2.4e-7).get_array()
        )

        assert numpy.abs(disk_change).max() <= 1 / 16
        assert numpy.abs(rectangle_change).max() <= 1e-9

    def test_one_subsample_is_the_point_sampled_disk(self) -> None:
        coords = _pupil_geometry(_DECIMAL_PIXEL_M).get_transverse_coordinates()

        array = _disk(_DECIMAL_PIXEL_M, 5e-7, num_subsamples_per_axis=1)

        numpy.testing.assert_array_equal(array, (coords.position_r_m <= 5e-7).astype(complex))

    def test_box_filtering_suppresses_high_frequencies(self) -> None:
        point_sampled = _high_frequency_fraction(_disk(_DECIMAL_PIXEL_M, 5e-7, 1))
        box_filtered = _high_frequency_fraction(_disk(_DECIMAL_PIXEL_M, 5e-7, 4))

        # Measured 2.43e-3 against 6.45e-3; the rest is the disk's own spectrum.
        assert box_filtered < 0.4 * point_sampled

    @pytest.mark.parametrize(
        'pixel_m', [_DECIMAL_PIXEL_M, _BINARY_PIXEL_M], ids=['decimal', 'binary']
    )
    def test_a_unit_zernike_expansion_is_the_disk(self, pixel_m: float) -> None:
        geometry = _pupil_geometry(pixel_m)
        radius_m = 5e-7 if pixel_m == _DECIMAL_PIXEL_M else 50 * pixel_m

        zernike = generate_zernike_probe(geometry, [ZernikeMode(1.0, 0, 0)], radius_m=radius_m)
        disk = generate_disk_probe(geometry, radius_m=radius_m)

        numpy.testing.assert_array_equal(zernike.get_array(), disk.get_array())

    def test_a_zero_subsample_count_is_refused(self) -> None:
        with pytest.raises(ValueError, match='at least one'):
            _disk(_DECIMAL_PIXEL_M, 5e-7, num_subsamples_per_axis=0)


# ---------------------------------------------------------------------------
# generate_average_pattern_probe
# ---------------------------------------------------------------------------

_BACKPROP_NUM_PX = 64
_BACKPROP_WAVELENGTH_M = 1.24e-10
_BACKPROP_DISTANCE_M = 1.0
_BACKPROP_DETECTOR_PITCH_M = 75e-6
_BACKPROP_SAMPLE_PITCH_M = (
    _BACKPROP_WAVELENGTH_M * _BACKPROP_DISTANCE_M / (_BACKPROP_NUM_PX * _BACKPROP_DETECTOR_PITCH_M)
)


def _assembled_data(
    patterns: numpy.ndarray,
    *,
    background: numpy.ndarray | None = None,
    flat_field: numpy.ndarray | None = None,
) -> AssembledDiffractionData:
    num_patterns, height_px, width_px = patterns.shape
    return AssembledDiffractionData(
        indexes=numpy.arange(num_patterns),
        patterns=patterns,
        pixel_geometry=PixelGeometry(
            width_m=_BACKPROP_DETECTOR_PITCH_M, height_m=_BACKPROP_DETECTOR_PITCH_M
        ),
        bad_pixels=numpy.zeros((height_px, width_px), dtype=bool),
        background=background,
        flat_field=flat_field,
    )


def _average_pattern_probe(
    geometry: ProbeGeometry, data: AssembledDiffractionData, **kwargs: Any
) -> Probe:
    """Estimate from assembled data, carrying its unapplied maps, as the builder does."""
    return generate_average_pattern_probe(
        geometry,
        data.get_mean_pattern(),
        detector_pixel_geometry=data.get_pixel_geometry(),
        bad_pixels=data.get_bad_pixels(),
        background=data.get_background(),
        flat_field=data.get_flat_field(),
        **kwargs,
    )


def _sample_plane_geometry() -> ProbeGeometry:
    return ProbeGeometry(
        width_px=_BACKPROP_NUM_PX,
        height_px=_BACKPROP_NUM_PX,
        pixel_width_m=_BACKPROP_SAMPLE_PITCH_M,
        pixel_height_m=_BACKPROP_SAMPLE_PITCH_M,
    )


def _round_trip_probe(probe: Probe, defocus_distance_m: float) -> Probe:
    """The probe estimated from the far-field intensity of *probe* by the house model."""
    forward = FresnelTransformPropagator(
        PropagatorParameters(
            wavelength_m=_BACKPROP_WAVELENGTH_M,
            width_px=_BACKPROP_NUM_PX,
            height_px=_BACKPROP_NUM_PX,
            pixel_width_m=_BACKPROP_SAMPLE_PITCH_M,
            pixel_height_m=_BACKPROP_SAMPLE_PITCH_M,
            propagation_distance_m=_BACKPROP_DISTANCE_M,
        )
    )
    patterns = intensity(forward.propagate(probe.get_array()[0]))[numpy.newaxis]
    return _average_pattern_probe(
        _sample_plane_geometry(),
        _assembled_data(patterns),
        photon_wavelength_m=_BACKPROP_WAVELENGTH_M,
        detector_distance_m=_BACKPROP_DISTANCE_M,
        defocus_distance_m=defocus_distance_m,
    )


def _gaussian_waist() -> Probe:
    coord = numpy.arange(_BACKPROP_NUM_PX) - _BACKPROP_NUM_PX // 2
    array = numpy.exp(-(coord[:, None] ** 2 + coord[None, :] ** 2) / 50).astype(complex)
    return Probe(
        array=array,
        pixel_geometry=PixelGeometry(
            width_m=_BACKPROP_SAMPLE_PITCH_M, height_m=_BACKPROP_SAMPLE_PITCH_M
        ),
    )


def _probe_overlap(estimate: Probe, truth: Probe) -> float:
    a = estimate.get_array()[0].ravel()
    b = truth.get_array()[0].ravel()
    return float(abs(numpy.vdot(a, b)) / (numpy.linalg.norm(a) * numpy.linalg.norm(b)))


class TestGenerateAveragePatternProbe:
    def test_conserves_the_photon_count_between_the_two_planes(self) -> None:
        """``sum|out|^2 == sum|in|^2``: the bare sum is the photon count the field
        carries, and a pitch change must leave it alone.

        Field arrays hold photons per pixel, not intensity per unit area, so neither
        plane is weighted by its own pixel area -- the same contract
        :func:`resample_probe_ensemble` states for the other way of changing pitch.
        Because the propagators now preserve this sum whatever their pitch, the
        parameterization itself is pinned by
        :meth:`test_matches_an_explicit_back_propagation_on_the_sample_grid` rather
        than by a scale error showing up here.
        """
        geometry = _sample_plane_geometry()
        rng = numpy.random.default_rng(0)
        coord = numpy.arange(_BACKPROP_NUM_PX) - _BACKPROP_NUM_PX // 2
        envelope = numpy.exp(-(coord[:, None] ** 2 + coord[None, :] ** 2) / 100)
        patterns = (envelope * rng.uniform(0.5, 1.5, envelope.shape))[numpy.newaxis]

        result = _average_pattern_probe(
            geometry,
            _assembled_data(patterns),
            photon_wavelength_m=_BACKPROP_WAVELENGTH_M,
            detector_distance_m=_BACKPROP_DISTANCE_M,
        )

        detector_counts = patterns[0].sum()
        sample_counts = intensity(result.get_array()[0]).sum()
        assert sample_counts == pytest.approx(detector_counts, rel=1e-12)

    def test_a_flat_phase_waist_returns_through_the_forward_model(self) -> None:
        """The root of a waist's far field is its flat-phase spectrum, which transforms
        back to the waist. Undoing the Fresnel transform's detector-plane phase as well
        -- which the intensity never recorded -- carries it the whole detector distance
        out of focus instead: an overlap near 0.07 rather than 1."""
        waist = _gaussian_waist()

        assert _probe_overlap(_round_trip_probe(waist, 0.0), waist) > 0.999

    @pytest.mark.parametrize('defocus_m', [2.0e-3, -2.0e-3])
    def test_a_defocused_probe_returns_with_its_curvature(self, defocus_m: float) -> None:
        def defocused(distance_m: float) -> Probe:
            return propagate_probe(
                _gaussian_waist(),
                photon_wavelength_m=_BACKPROP_WAVELENGTH_M,
                propagation_distance_m=distance_m,
            )

        estimate = _round_trip_probe(defocused(defocus_m), defocus_m)

        assert _probe_overlap(estimate, defocused(defocus_m)) > 0.999
        # The intensities agree at either sign; the curvature tells them apart.
        assert _probe_overlap(estimate, defocused(-defocus_m)) < 0.9

    def test_recovers_the_forward_models_amplitude_scale(self) -> None:
        """Round-trip through the house forward model (sample -> detector at +z) and
        back: the recovered probe must carry the same total power as the original --
        which is false by four orders of magnitude on the wrong grid.
        """
        geometry = _sample_plane_geometry()
        coord = numpy.arange(_BACKPROP_NUM_PX) - _BACKPROP_NUM_PX // 2
        probe = numpy.exp(-(coord[:, None] ** 2 + coord[None, :] ** 2) / 50).astype(complex)

        forward = FresnelTransformPropagator(
            PropagatorParameters(
                wavelength_m=_BACKPROP_WAVELENGTH_M,
                width_px=_BACKPROP_NUM_PX,
                height_px=_BACKPROP_NUM_PX,
                pixel_width_m=_BACKPROP_SAMPLE_PITCH_M,
                pixel_height_m=_BACKPROP_SAMPLE_PITCH_M,
                propagation_distance_m=_BACKPROP_DISTANCE_M,
            )
        )
        patterns = intensity(forward.propagate(probe))[numpy.newaxis]

        result = _average_pattern_probe(
            geometry,
            _assembled_data(patterns),
            photon_wavelength_m=_BACKPROP_WAVELENGTH_M,
            detector_distance_m=_BACKPROP_DISTANCE_M,
        )

        expected_power = intensity(probe).sum()
        recovered_power = intensity(result.get_array()[0]).sum()
        assert recovered_power == pytest.approx(expected_power, rel=1e-9)

    def test_returns_the_declared_sample_plane_geometry(self) -> None:
        geometry = _sample_plane_geometry()
        patterns = numpy.ones((2, _BACKPROP_NUM_PX, _BACKPROP_NUM_PX))
        result = _average_pattern_probe(
            geometry,
            _assembled_data(patterns),
            photon_wavelength_m=_BACKPROP_WAVELENGTH_M,
            detector_distance_m=_BACKPROP_DISTANCE_M,
        )
        assert result.get_pixel_geometry() == geometry.get_pixel_geometry()
        assert result.get_array().shape[-2:] == (_BACKPROP_NUM_PX, _BACKPROP_NUM_PX)

    def _envelope_patterns(self) -> numpy.ndarray:
        coord = numpy.arange(_BACKPROP_NUM_PX) - _BACKPROP_NUM_PX // 2
        envelope = numpy.exp(-(coord[:, None] ** 2 + coord[None, :] ** 2) / 100)
        return numpy.stack([envelope, 2.0 * envelope])

    def _estimate(self, patterns: numpy.ndarray, **maps: numpy.ndarray) -> numpy.ndarray:
        result = _average_pattern_probe(
            _sample_plane_geometry(),
            _assembled_data(patterns, **maps),
            photon_wavelength_m=_BACKPROP_WAVELENGTH_M,
            detector_distance_m=_BACKPROP_DISTANCE_M,
        )
        return result.get_array()[0]

    def test_a_carried_background_is_subtracted(self) -> None:
        """A flat background left in the mean would back-propagate into a central spike."""
        patterns = self._envelope_patterns()
        background = numpy.full(patterns.shape[-2:], 3.0)

        numpy.testing.assert_allclose(
            self._estimate(patterns + background, background=background),
            self._estimate(patterns),
            atol=1e-12,
        )

    def test_a_carried_flat_field_is_divided_out(self) -> None:
        patterns = self._envelope_patterns()
        rng = numpy.random.default_rng(3)
        flat_field = rng.uniform(0.5, 1.5, patterns.shape[-2:])

        numpy.testing.assert_allclose(
            self._estimate(patterns * flat_field, flat_field=flat_field),
            self._estimate(patterns),
            atol=1e-12,
        )

    def test_a_pixel_with_an_unusable_flat_field_is_inpainted(self) -> None:
        """A response at or below the floor marks the pixel bad, and its value is filled
        from its neighbours rather than zeroed, which would punch a hole that rings."""
        patterns = numpy.ones((1, _BACKPROP_NUM_PX, _BACKPROP_NUM_PX))
        flat_field = numpy.ones(patterns.shape[-2:])
        flat_field[5, 7] = 0.0
        corrupted = patterns.copy()
        corrupted[:, 5, 7] = 1.0e6

        numpy.testing.assert_allclose(
            self._estimate(corrupted, flat_field=flat_field),
            self._estimate(patterns),
            atol=1e-9,
        )

    def test_a_defocus_propagates_the_waist_by_that_distance(self) -> None:
        patterns = self._envelope_patterns()
        geometry = _sample_plane_geometry()
        kwargs: dict[str, Any] = dict(
            photon_wavelength_m=_BACKPROP_WAVELENGTH_M, detector_distance_m=_BACKPROP_DISTANCE_M
        )
        waist = _average_pattern_probe(geometry, _assembled_data(patterns), **kwargs)

        defocused = _average_pattern_probe(
            geometry, _assembled_data(patterns), defocus_distance_m=2.0e-6, **kwargs
        )
        unchanged = _average_pattern_probe(
            geometry, _assembled_data(patterns), defocus_distance_m=0.0, **kwargs
        )

        expected = propagate_probe(
            waist, photon_wavelength_m=_BACKPROP_WAVELENGTH_M, propagation_distance_m=2.0e-6
        )
        numpy.testing.assert_allclose(defocused.get_array(), expected.get_array(), atol=1e-12)
        numpy.testing.assert_array_equal(unchanged.get_array(), waist.get_array())

    def test_the_bright_field_threshold_removes_a_pedestal(self) -> None:
        """An offset no background map accounts for is removed with the noise around the
        bright field, which is what keeps it out of the back-propagated probe."""
        coord = numpy.arange(_BACKPROP_NUM_PX) - _BACKPROP_NUM_PX // 2
        bright_field = 1000.0 * (numpy.hypot(coord[:, None], coord[None, :]) <= 12)
        rng = numpy.random.default_rng(8)
        noisy = rng.poisson(bright_field + 0.1, size=(20, *bright_field.shape)).astype(float)
        offset = noisy + 25.0

        with_pedestal = self._estimate(offset)
        thresholded = _average_pattern_probe(
            _sample_plane_geometry(),
            _assembled_data(offset),
            photon_wavelength_m=_BACKPROP_WAVELENGTH_M,
            detector_distance_m=_BACKPROP_DISTANCE_M,
            bright_field_mad_threshold=4.5,
        ).get_array()[0]
        reference = self._estimate(bright_field[numpy.newaxis])

        def error(probe: numpy.ndarray) -> float:
            return float(numpy.linalg.norm(probe - reference) / numpy.linalg.norm(reference))

        assert error(thresholded) < 0.05
        assert error(with_pedestal) > 4 * error(thresholded)

    def test_accumulated_moments_give_the_same_probe_as_the_assembled_maps(self) -> None:
        patterns = self._envelope_patterns() * 100.0
        background: DetectorBackground = numpy.full((_BACKPROP_NUM_PX, _BACKPROP_NUM_PX), 3.0)
        raw = patterns + background
        data = _assembled_data(raw, background=background)
        moments = compute_diffraction_moments(
            data.get_indexes(),
            raw,
            bad_pixels=data.get_bad_pixels(),
            background=background,
        )
        assert moments is not None

        from_moments = generate_average_pattern_probe(
            _sample_plane_geometry(),
            moments.mean_pattern,
            detector_pixel_geometry=data.get_pixel_geometry(),
            bad_pixels=moments.bad_pixels,
            photon_wavelength_m=_BACKPROP_WAVELENGTH_M,
            detector_distance_m=_BACKPROP_DISTANCE_M,
        )
        from_maps = _average_pattern_probe(
            _sample_plane_geometry(),
            data,
            photon_wavelength_m=_BACKPROP_WAVELENGTH_M,
            detector_distance_m=_BACKPROP_DISTANCE_M,
        )

        numpy.testing.assert_allclose(from_moments.get_array(), from_maps.get_array(), atol=1e-9)

    def test_zero_detector_distance_raises(self) -> None:
        """Previously returned an all-NaN probe in silence: at z=0 the implied and
        declared pitches are both 0, so the existing isclose() guard passed."""
        patterns = numpy.ones((1, _BACKPROP_NUM_PX, _BACKPROP_NUM_PX))
        with pytest.raises(ValueError, match='Detector distance must be nonzero'):
            _average_pattern_probe(
                _sample_plane_geometry(),
                _assembled_data(patterns),
                photon_wavelength_m=_BACKPROP_WAVELENGTH_M,
                detector_distance_m=0.0,
            )

    def test_a_mean_without_signal_raises(self) -> None:
        """A crop that misses the beam would otherwise give an all-zero probe."""
        patterns = numpy.zeros((2, _BACKPROP_NUM_PX, _BACKPROP_NUM_PX))
        with pytest.raises(ValueError, match='holds no signal'):
            _average_pattern_probe(
                _sample_plane_geometry(),
                _assembled_data(patterns),
                photon_wavelength_m=_BACKPROP_WAVELENGTH_M,
                detector_distance_m=_BACKPROP_DISTANCE_M,
            )


# A near-field product samples the object on the detector grid itself, so the
# "sample pitch" is the detector pitch demagnified rather than the reciprocal relation.
_NEAR_FIELD_MAGNIFICATION = 4.0
_NEAR_FIELD_SAMPLE_PITCH_M = _BACKPROP_DETECTOR_PITCH_M / _NEAR_FIELD_MAGNIFICATION


def _near_field_sample_geometry(magnification: float = _NEAR_FIELD_MAGNIFICATION) -> ProbeGeometry:
    pitch_m = _BACKPROP_DETECTOR_PITCH_M / magnification
    return ProbeGeometry(
        width_px=_BACKPROP_NUM_PX,
        height_px=_BACKPROP_NUM_PX,
        pixel_width_m=pitch_m,
        pixel_height_m=pitch_m,
    )


class TestGenerateAveragePatternProbeWithoutDetectorPitch:
    """In far field one detector pixel is a frequency step of the probe grid, so the
    detector pitch only cross-checks the grid; near field needs it for the magnification."""

    def test_far_field_without_the_pitch_matches_far_field_with_a_consistent_one(self) -> None:
        rng = numpy.random.default_rng(7)
        mean_pattern = rng.uniform(0.0, 100.0, size=(_BACKPROP_NUM_PX, _BACKPROP_NUM_PX))
        common: dict[str, Any] = dict(
            bad_pixels=numpy.zeros(mean_pattern.shape, dtype=bool),
            photon_wavelength_m=_BACKPROP_WAVELENGTH_M,
            detector_distance_m=_BACKPROP_DISTANCE_M,
            defocus_distance_m=1.0e-4,
        )

        checked = generate_average_pattern_probe(
            _sample_plane_geometry(),
            mean_pattern,
            detector_pixel_geometry=PixelGeometry(
                width_m=_BACKPROP_DETECTOR_PITCH_M, height_m=_BACKPROP_DETECTOR_PITCH_M
            ),
            **common,
        )
        unchecked = generate_average_pattern_probe(_sample_plane_geometry(), mean_pattern, **common)

        numpy.testing.assert_array_equal(unchecked.get_array(), checked.get_array())
        assert unchecked.get_pixel_geometry() == checked.get_pixel_geometry()

    def test_near_field_without_the_pitch_is_rejected(self) -> None:
        with pytest.raises(ValueError, match='detector pitch'):
            generate_average_pattern_probe(
                _near_field_sample_geometry(),
                numpy.ones((_BACKPROP_NUM_PX, _BACKPROP_NUM_PX)),
                bad_pixels=numpy.zeros((_BACKPROP_NUM_PX, _BACKPROP_NUM_PX), dtype=bool),
                photon_wavelength_m=_BACKPROP_WAVELENGTH_M,
                detector_distance_m=_BACKPROP_DISTANCE_M,
                exit_wave_propagation=ExitWavePropagation.ANGULAR_SPECTRUM,
            )


class TestGenerateAveragePatternProbeNearField:
    """Near field back-propagates with the angular spectrum, which preserves pitch, so
    the probe lands on the grid the caller already declared and there is no output
    pitch to reconcile.
    """

    def test_returns_the_declared_sample_pitch(self) -> None:
        patterns = numpy.ones((1, _BACKPROP_NUM_PX, _BACKPROP_NUM_PX))
        geometry = _near_field_sample_geometry()

        result = _average_pattern_probe(
            geometry,
            _assembled_data(patterns),
            photon_wavelength_m=_BACKPROP_WAVELENGTH_M,
            detector_distance_m=_BACKPROP_DISTANCE_M,
            exit_wave_propagation=ExitWavePropagation.ANGULAR_SPECTRUM,
        )

        assert result.get_pixel_geometry() == geometry.get_pixel_geometry()
        assert result.get_array().shape[-2:] == (_BACKPROP_NUM_PX, _BACKPROP_NUM_PX)

    def test_the_far_field_pitch_check_does_not_fire(self) -> None:
        """A near-field grid disagrees with the Fraunhofer relation by orders of
        magnitude; before near field was supported this raised, which left the
        estimator unusable on exactly the products it suits best.
        """
        patterns = numpy.ones((1, _BACKPROP_NUM_PX, _BACKPROP_NUM_PX))

        assert _NEAR_FIELD_SAMPLE_PITCH_M != pytest.approx(_BACKPROP_SAMPLE_PITCH_M)
        _average_pattern_probe(
            _near_field_sample_geometry(),
            _assembled_data(patterns),
            photon_wavelength_m=_BACKPROP_WAVELENGTH_M,
            detector_distance_m=_BACKPROP_DISTANCE_M,
            exit_wave_propagation=ExitWavePropagation.ANGULAR_SPECTRUM,
        )

    def test_matches_a_directly_constructed_angular_spectrum_propagator(self) -> None:
        """The magnification is read off the pitch ratio, which fixes the equivalent
        parallel-beam distance at z_d / M."""
        rng = numpy.random.default_rng(7)
        patterns = rng.random((3, _BACKPROP_NUM_PX, _BACKPROP_NUM_PX))
        geometry = _near_field_sample_geometry()

        result = _average_pattern_probe(
            geometry,
            _assembled_data(patterns),
            photon_wavelength_m=_BACKPROP_WAVELENGTH_M,
            detector_distance_m=_BACKPROP_DISTANCE_M,
            exit_wave_propagation=ExitWavePropagation.ANGULAR_SPECTRUM,
        )

        params = PropagatorParameters(
            wavelength_m=_BACKPROP_WAVELENGTH_M,
            width_px=_BACKPROP_NUM_PX,
            height_px=_BACKPROP_NUM_PX,
            pixel_width_m=_NEAR_FIELD_SAMPLE_PITCH_M,
            pixel_height_m=_NEAR_FIELD_SAMPLE_PITCH_M,
            propagation_distance_m=-_BACKPROP_DISTANCE_M / _NEAR_FIELD_MAGNIFICATION,
        )
        expected = AngularSpectrumPropagator(params).propagate(
            numpy.sqrt(numpy.mean(patterns, axis=0)).astype(complex)
        )

        # get_array normalizes the single mode to a (1, H, W) stack.
        numpy.testing.assert_allclose(result.get_array()[0], expected, rtol=1e-12)

    def test_the_far_field_path_is_unchanged_by_default(self) -> None:
        """Fraunhofer is the default, so existing callers keep the Fourier-pitch check."""
        patterns = numpy.ones((1, _BACKPROP_NUM_PX, _BACKPROP_NUM_PX))

        with pytest.raises(ValueError, match='does not match'):
            _average_pattern_probe(
                _near_field_sample_geometry(),
                _assembled_data(patterns),
                photon_wavelength_m=_BACKPROP_WAVELENGTH_M,
                detector_distance_m=_BACKPROP_DISTANCE_M,
            )

    def test_the_fresnel_transform_takes_the_fourier_path(self) -> None:
        """The Fresnel transform's quadratic phases belong to the propagator rather than
        the probe, so its estimate is Fraunhofer's, pitch check included."""
        rng = numpy.random.default_rng(8)
        patterns = rng.random((3, _BACKPROP_NUM_PX, _BACKPROP_NUM_PX))
        fraunhofer, fresnel = (
            _average_pattern_probe(
                _sample_plane_geometry(),
                _assembled_data(patterns),
                photon_wavelength_m=_BACKPROP_WAVELENGTH_M,
                detector_distance_m=_BACKPROP_DISTANCE_M,
                exit_wave_propagation=exit_wave_propagation,
            )
            for exit_wave_propagation in (
                ExitWavePropagation.FRAUNHOFER,
                ExitWavePropagation.FRESNEL_TRANSFORM,
            )
        )

        numpy.testing.assert_array_equal(fresnel.get_array(), fraunhofer.get_array())


def _binned_geometry(geometry: ProbeGeometry, pitch_divisor: int) -> ProbeGeometry:
    """The wave grid of a binning factor of 2 over *geometry*."""
    return ProbeGeometry(
        width_px=2 * geometry.width_px,
        height_px=2 * geometry.height_px,
        pixel_width_m=geometry.pixel_width_m / pitch_divisor,
        pixel_height_m=geometry.pixel_height_m / pitch_divisor,
    )


class TestGenerateAveragePatternProbeOnABinnedGrid:
    """A probe grid twice the patterns: the wave grid of a forward model that bins the
    simulated intensity, the patterns keeping their size."""

    def _patterns(self) -> numpy.ndarray:
        coord = numpy.arange(_BACKPROP_NUM_PX) - _BACKPROP_NUM_PX // 2
        envelope = numpy.exp(-(coord[:, None] ** 2 + coord[None, :] ** 2) / 100)
        return envelope[numpy.newaxis]

    def test_far_field_at_focus_is_the_pattern_grid_probe_zero_padded(self) -> None:
        """Same pitch, a window twice as wide: the waist is unchanged, with no light added."""
        data = _assembled_data(self._patterns())
        common: dict[str, Any] = dict(
            photon_wavelength_m=_BACKPROP_WAVELENGTH_M, detector_distance_m=_BACKPROP_DISTANCE_M
        )
        native = _average_pattern_probe(_sample_plane_geometry(), data, **common)
        binned_geometry = _binned_geometry(_sample_plane_geometry(), pitch_divisor=1)

        binned = _average_pattern_probe(binned_geometry, data, **common)

        quarter = _BACKPROP_NUM_PX // 2
        expected = numpy.pad(native.get_array(), ((0, 0), (quarter, quarter), (quarter, quarter)))
        numpy.testing.assert_array_equal(binned.get_array(), expected)
        assert binned.get_pixel_geometry() == binned_geometry.get_pixel_geometry()

    def test_far_field_defocus_conserves_the_photon_count_on_the_wide_grid(self) -> None:
        patterns = self._patterns()

        binned = _average_pattern_probe(
            _binned_geometry(_sample_plane_geometry(), pitch_divisor=1),
            _assembled_data(patterns),
            photon_wavelength_m=_BACKPROP_WAVELENGTH_M,
            detector_distance_m=_BACKPROP_DISTANCE_M,
            defocus_distance_m=2.0e-3,
        )

        assert binned.get_array().shape[-2:] == (2 * _BACKPROP_NUM_PX, 2 * _BACKPROP_NUM_PX)
        assert intensity(binned.get_array()[0]).sum() == pytest.approx(patterns[0].sum(), rel=1e-9)

    def test_angular_spectrum_lands_on_the_finer_pitch(self) -> None:
        patterns = self._patterns()
        binned_geometry = _binned_geometry(_near_field_sample_geometry(), pitch_divisor=2)

        binned = _average_pattern_probe(
            binned_geometry,
            _assembled_data(patterns),
            photon_wavelength_m=_BACKPROP_WAVELENGTH_M,
            detector_distance_m=_BACKPROP_DISTANCE_M,
            exit_wave_propagation=ExitWavePropagation.ANGULAR_SPECTRUM,
        )

        assert binned.get_array().shape[-2:] == (2 * _BACKPROP_NUM_PX, 2 * _BACKPROP_NUM_PX)
        assert binned.get_pixel_geometry() == binned_geometry.get_pixel_geometry()
        # Spline resampling of a smooth field: the photon count to interpolation error.
        assert intensity(binned.get_array()[0]).sum() == pytest.approx(patterns[0].sum(), rel=1e-3)

    def test_a_grid_that_is_not_a_whole_multiple_raises(self) -> None:
        geometry = _sample_plane_geometry()
        uneven = ProbeGeometry(
            width_px=_BACKPROP_NUM_PX * 3 // 2,
            height_px=_BACKPROP_NUM_PX * 3 // 2,
            pixel_width_m=geometry.pixel_width_m,
            pixel_height_m=geometry.pixel_height_m,
        )

        with pytest.raises(ValueError, match='same whole factor'):
            _average_pattern_probe(
                uneven,
                _assembled_data(self._patterns()),
                photon_wavelength_m=_BACKPROP_WAVELENGTH_M,
                detector_distance_m=_BACKPROP_DISTANCE_M,
            )


_FZP_NUM_PX = 64
_FZP_WAVELENGTH_M = 1.24e-10
_FZP_PROBE_PITCH_M = 8e-9
_FZP_ZONE_PLATE = FresnelZonePlate(
    zone_plate_diameter_m=180e-6,
    outermost_zone_width_m=50e-9,
    central_beamstop_diameter_m=60e-6,
)
_FZP_FOCAL_LENGTH_M = _FZP_ZONE_PLATE.get_focal_length_m(_FZP_WAVELENGTH_M)


def _fzp_probe_geometry() -> ProbeGeometry:
    return ProbeGeometry(
        width_px=_FZP_NUM_PX,
        height_px=_FZP_NUM_PX,
        pixel_width_m=_FZP_PROBE_PITCH_M,
        pixel_height_m=_FZP_PROBE_PITCH_M,
    )


def _fzp_plane_pixel_geometry() -> PixelGeometry:
    """Pitch of the zone-plate plane, conjugate to the probe plane across ``|z| = f``.

    Both the forward (``defocus = 0``) and backward (``defocus = -2f``) cases run over the
    same ``|z| = f``, so they share this grid.
    """
    return compute_far_field_pixel_geometry(
        PixelGeometry(width_m=_FZP_PROBE_PITCH_M, height_m=_FZP_PROBE_PITCH_M),
        ImageExtent(width_px=_FZP_NUM_PX, height_px=_FZP_NUM_PX),
        wavelength_m=_FZP_WAVELENGTH_M,
        propagation_distance_m=_FZP_FOCAL_LENGTH_M,
    )


def _zone_plate_annulus() -> numpy.ndarray:
    """The zone plate's open area on the FZP-plane grid, box-filtered as the generator does.

    Each pixel is the fraction of its 4 x 4 cell centers inside the annulus, so edge pixels
    are partly open; built here independently of the generator's own helper.
    """
    fzp_pixel_geometry = _fzp_plane_pixel_geometry()
    coord = numpy.arange(_FZP_NUM_PX) - _FZP_NUM_PX // 2
    offsets = (numpy.arange(4) + 0.5) / 4 - 0.5
    coverage = numpy.zeros((_FZP_NUM_PX, _FZP_NUM_PX))

    for dy in offsets:
        for dx in offsets:
            radius_m = numpy.hypot(
                fzp_pixel_geometry.width_m * (coord[numpy.newaxis, :] + dx),
                fzp_pixel_geometry.height_m * (coord[:, numpy.newaxis] + dy),
            )
            coverage += (radius_m <= _FZP_ZONE_PLATE.zone_plate_diameter_m / 2) & (
                radius_m >= _FZP_ZONE_PLATE.central_beamstop_diameter_m / 2
            )

    return coverage / 16


def _invert_onto_the_zone_plate_plane(
    probe_plane_array: numpy.ndarray, *, defocus_distance_m: float
) -> numpy.ndarray:
    """Undo the propagation the generator applied, returning the field to the FZP plane.

    The generator applies ``P(z, dx_upstream)`` where ``z = f + defocus`` and the upstream
    plane is the FZP for ``z > 0`` and the probe plane for ``z < 0``. The inverse of
    ``P(z, dx)`` is ``P(-z, dx)`` -- same pitch, negated distance -- which is exactly the
    direction semantics under test.
    """
    propagation_distance_m = _FZP_FOCAL_LENGTH_M + defocus_distance_m
    upstream_pixel_geometry = (
        _fzp_plane_pixel_geometry()
        if propagation_distance_m > 0.0
        else PixelGeometry(width_m=_FZP_PROBE_PITCH_M, height_m=_FZP_PROBE_PITCH_M)
    )
    propagator = FresnelTransformPropagator(
        PropagatorParameters(
            wavelength_m=_FZP_WAVELENGTH_M,
            width_px=_FZP_NUM_PX,
            height_px=_FZP_NUM_PX,
            pixel_width_m=upstream_pixel_geometry.width_m,
            pixel_height_m=upstream_pixel_geometry.height_m,
            propagation_distance_m=-propagation_distance_m,
        )
    )
    return propagator.propagate(probe_plane_array)


class TestFresnelZonePlate:
    """The zone plate carried no validation at all before it became a model."""

    def _sound(self) -> dict:
        return dict(
            zone_plate_diameter_m=180e-6,
            outermost_zone_width_m=50e-9,
            central_beamstop_diameter_m=60e-6,
        )

    @pytest.mark.parametrize(
        'override',
        [
            {'zone_plate_diameter_m': 0.0},
            {'zone_plate_diameter_m': -1e-6},
            {'zone_plate_diameter_m': math.inf},
            {'outermost_zone_width_m': 0.0},
            {'outermost_zone_width_m': -1e-9},
            {'central_beamstop_diameter_m': -1e-6},
        ],
    )
    def test_rejects_a_size_that_is_not_a_size(self, override: dict) -> None:
        kwargs = self._sound()
        kwargs.update(override)

        with pytest.raises(ValidationError, match=next(iter(override))):
            FresnelZonePlate(**kwargs)

    def test_a_zero_beamstop_means_no_central_stop(self) -> None:
        """Zero is a legitimate value: the pupil is then the full disk."""
        zone_plate = FresnelZonePlate(**{**self._sound(), 'central_beamstop_diameter_m': 0.0})

        assert zone_plate.central_beamstop_diameter_m == 0.0

    @pytest.mark.parametrize('beamstop_m', [180e-6, 200e-6])
    def test_rejects_a_beamstop_that_swallows_the_aperture(self, beamstop_m: float) -> None:
        """The pupil is the annulus between stop and rim, so a stop that reaches the rim
        leaves nothing; that used to produce a silently black probe."""
        kwargs = {**self._sound(), 'central_beamstop_diameter_m': beamstop_m}

        with pytest.raises(ValidationError, match='smaller than the zone plate diameter'):
            FresnelZonePlate(**kwargs)

    def test_rejects_an_unknown_field(self) -> None:
        """A preset is a bare literal call, so a misspelled field must not pass silently."""
        with pytest.raises(ValidationError, match='zoneplate_diameter_m'):
            # Misspelled on purpose; mypy agreeing the field is unknown is the point.
            FresnelZonePlate(**self._sound(), zoneplate_diameter_m=1.0)  # type: ignore[call-arg]

    def test_numerical_aperture_reduces_to_the_outermost_zone_width(self) -> None:
        """``D / (2 f)`` collapses to ``lambda / (2 dr_N)``, independent of the diameter."""
        zone_plate = FresnelZonePlate(**self._sound())
        wavelength_m = 1.2398e-10

        numerical_aperture = zone_plate.get_numerical_aperture(wavelength_m)

        assert numerical_aperture == pytest.approx(
            0.5 * wavelength_m / zone_plate.outermost_zone_width_m, rel=1e-12
        )

    def test_numerical_aperture_is_independent_of_the_diameter(self) -> None:
        wavelength_m = 1.2398e-10
        narrow = FresnelZonePlate(**{**self._sound(), 'zone_plate_diameter_m': 90e-6})
        wide = FresnelZonePlate(**self._sound())

        assert narrow.get_numerical_aperture(wavelength_m) == pytest.approx(
            wide.get_numerical_aperture(wavelength_m), rel=1e-12
        )


class TestGenerateFresnelZonePlateProbe:
    """The sign of ``focal_length + defocus`` selects the propagation direction.

    ``defocus = 0`` puts the probe one focal length downstream of the zone plate (forward,
    ``z = +f``); ``defocus = -2f`` puts it one focal length upstream (backward, ``z = -f``).
    Both run over the same ``|z|``, so they share a zone-plate-plane grid and differ only
    in direction -- which is what makes them comparable.
    """

    @pytest.mark.parametrize('defocus_distance_m', [0.0, -2 * _FZP_FOCAL_LENGTH_M])
    def test_declares_the_probe_plane_geometry_in_both_directions(
        self, defocus_distance_m: float
    ) -> None:
        geometry = _fzp_probe_geometry()

        probe = generate_fresnel_zone_plate_probe(
            geometry,
            _FZP_ZONE_PLATE,
            photon_wavelength_m=_FZP_WAVELENGTH_M,
            defocus_distance_m=defocus_distance_m,
        )

        assert probe.get_array().shape == (1, _FZP_NUM_PX, _FZP_NUM_PX)
        assert probe.get_pixel_geometry() == geometry.get_pixel_geometry()
        assert numpy.all(numpy.isfinite(probe.get_array()))

    def test_both_directions_invert_to_the_same_transmission_function(self) -> None:
        """The end-to-end statement of the sign convention.

        Forward and backward apply different operators to the *same* zone-plate
        transmission function. Undoing each with its own inverse must therefore land on
        one field -- the transmission function itself. On the shipped tree the backward
        branch was parameterized with the zone-plate pitch (and an unsigned distance), so
        its inverse lands somewhere else entirely.
        """
        geometry = _fzp_probe_geometry()
        recovered = [
            _invert_onto_the_zone_plate_plane(
                generate_fresnel_zone_plate_probe(
                    geometry,
                    _FZP_ZONE_PLATE,
                    photon_wavelength_m=_FZP_WAVELENGTH_M,
                    defocus_distance_m=defocus_distance_m,
                ).get_array()[0],
                defocus_distance_m=defocus_distance_m,
            )
            for defocus_distance_m in (0.0, -2 * _FZP_FOCAL_LENGTH_M)
        ]

        numpy.testing.assert_allclose(recovered[1], recovered[0], atol=1e-12)

        # Guard against both inversions agreeing on something that is not the zone plate:
        # the recovered modulus must be the box-filtered annulus on the FZP grid.
        annulus = _zone_plate_annulus()
        assert (
            (annulus == 0).any() and (annulus == 1).any() and ((annulus > 0) & (annulus < 1)).any()
        ), 'Test precondition: grid straddles the optic, edges included'
        numpy.testing.assert_allclose(numpy.abs(recovered[0]), annulus, atol=1e-12)

    @pytest.mark.parametrize('defocus_distance_m', [0.0, -2 * _FZP_FOCAL_LENGTH_M])
    def test_conserves_energy_between_the_zone_plate_and_probe_planes(
        self, defocus_distance_m: float
    ) -> None:
        """The probe carries the photon count the zone plate transmits.

        The transmission function's modulus is the box-filtered annulus, so its bare
        intensity sum is the sum of that coverage squared, and propagation to the probe
        plane must preserve it: field arrays hold photons per pixel, so a pitch change
        leaves the plain sum alone. Which grid each direction outputs on is pinned by
        :meth:`test_both_directions_invert_to_the_same_transmission_function`, whose
        inverse only lands back on a clean annulus for the right parameterization.
        """
        geometry = _fzp_probe_geometry()

        probe = generate_fresnel_zone_plate_probe(
            geometry,
            _FZP_ZONE_PLATE,
            photon_wavelength_m=_FZP_WAVELENGTH_M,
            defocus_distance_m=defocus_distance_m,
        )

        transmitted_counts = numpy.square(_zone_plate_annulus()).sum()
        probe_counts = intensity(probe.get_array()[0]).sum()
        assert probe_counts == pytest.approx(transmitted_counts, rel=1e-9)

    @pytest.mark.parametrize(
        ('defocus_distance_m', 'is_aliased'),
        # At the rim the residual chirp turns 0, 0.12 and 1.21 cycles per zone-plate sample,
        # while the zone phase alone turns some 176.
        [(0.0, False), (50e-6, False), (500e-6, True)],
    )
    def test_only_an_aliased_defocus_chirp_warns(
        self, defocus_distance_m: float, is_aliased: bool, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level('WARNING', logger='ptychodus.api.simulate.probe'):
            generate_fresnel_zone_plate_probe(
                _fzp_probe_geometry(),
                _FZP_ZONE_PLATE,
                photon_wavelength_m=_FZP_WAVELENGTH_M,
                defocus_distance_m=defocus_distance_m,
            )

        assert ('defocus chirp aliases' in caplog.text) is is_aliased

    def test_zero_total_distance_raises(self) -> None:
        """``defocus = -f`` collapses the conjugate grid; it must not return NaNs."""
        with pytest.raises(ValueError, match='nonzero'):
            generate_fresnel_zone_plate_probe(
                _fzp_probe_geometry(),
                _FZP_ZONE_PLATE,
                photon_wavelength_m=_FZP_WAVELENGTH_M,
                defocus_distance_m=-_FZP_FOCAL_LENGTH_M,
            )


class TestPropagateProbe:
    """propagate_probe (renamed from defocus_probe) over the angular spectrum."""

    @staticmethod
    def _probe(num_modes: int) -> Probe:
        rng = numpy.random.default_rng(11)
        y, x = numpy.mgrid[0:32, 0:32] - 16
        envelope = numpy.exp(-(x**2 + y**2) / 60.0)
        array = numpy.stack(
            [envelope * numpy.exp(1j * rng.uniform(0.0, 0.2, (32, 32))) for _ in range(num_modes)]
        )
        return Probe(
            array=array.astype(complex),
            pixel_geometry=PixelGeometry(width_m=1e-8, height_m=1e-8),
        )

    def test_zero_distance_is_an_identity(self) -> None:
        probe = self._probe(1)
        propagated = propagate_probe(probe, photon_wavelength_m=1e-10, propagation_distance_m=0.0)

        numpy.testing.assert_allclose(propagated.get_array(), probe.get_array(), atol=1e-12)

    def test_every_mode_propagates_independently(self) -> None:
        """The propagator ffts the last two axes, so the mode axis must ride through
        untouched -- propagating a stack must equal propagating each mode alone."""
        probe = self._probe(3)
        together = propagate_probe(
            probe, photon_wavelength_m=1e-10, propagation_distance_m=5e-5
        ).get_array()

        for index in range(3):
            alone = propagate_probe(
                Probe(
                    array=probe.get_array()[index : index + 1],
                    pixel_geometry=probe.get_pixel_geometry(),
                ),
                photon_wavelength_m=1e-10,
                propagation_distance_m=5e-5,
            ).get_array()
            numpy.testing.assert_allclose(together[index], alone[0], atol=1e-12)

    def test_propagation_is_reversible(self) -> None:
        probe = self._probe(2)
        forward = propagate_probe(probe, photon_wavelength_m=1e-10, propagation_distance_m=5e-5)
        back = propagate_probe(forward, photon_wavelength_m=1e-10, propagation_distance_m=-5e-5)

        numpy.testing.assert_allclose(back.get_array(), probe.get_array(), atol=1e-9)


_DEFOCUS_WAVELENGTH_M = 1.0e-10
# A 0.5 um disk on a 256 x 10 nm grid at 0.2 mm: unaliased, with Fresnel number 12.5,
# so its focus is well resolved without wrapping the grid.
_DEFOCUS_NUM_PX = 256
_DEFOCUS_PITCH_M = 1.0e-8
_DEFOCUS_DISK_RADIUS_M = 5.0e-7
_DEFOCUS_DISTANCE_M = 2.0e-4


def _defocus_geometry(
    width_px: int = _DEFOCUS_NUM_PX,
    height_px: int = _DEFOCUS_NUM_PX,
    *,
    pixel_width_m: float = _DEFOCUS_PITCH_M,
    pixel_height_m: float = _DEFOCUS_PITCH_M,
) -> ProbeGeometry:
    return ProbeGeometry(
        width_px=width_px,
        height_px=height_px,
        pixel_width_m=pixel_width_m,
        pixel_height_m=pixel_height_m,
    )


def _peak_and_rms_width(probe: Probe) -> tuple[float, float]:
    """Peak intensity and second-moment radius about the grid center."""
    pixel_geometry = probe.get_pixel_geometry()
    coords = _defocus_geometry(
        probe.width_px,
        probe.height_px,
        pixel_width_m=pixel_geometry.width_m,
        pixel_height_m=pixel_geometry.height_m,
    ).get_transverse_coordinates()
    image = numpy.sum(intensity(probe.get_array()), axis=0)
    rms_width_m = numpy.sqrt(numpy.sum(image * numpy.square(coords.position_r_m)) / image.sum())
    return float(image.max()), float(rms_width_m)


def _fit_phase_curvature(probe: Probe, is_bright: numpy.ndarray) -> float:
    """Fit ``a`` in ``phase = a r^2 + bx x + by y + c`` over the bright pixels, r in pixels.

    Neighbour products give the wrapped phase gradient, which is the unwrapped one
    wherever the phase is sampled finely enough; the fit is then linear in the
    gradients, and the tilt terms absorb any offset of the curvature's center.
    """
    array = probe.get_array()[0]
    height_px, width_px = array.shape
    x_px = numpy.arange(width_px) - (width_px - 1) / 2
    y_px = numpy.arange(height_px) - (height_px - 1) / 2

    gradient_x = numpy.angle(array[:, 1:] * numpy.conj(array[:, :-1]))
    gradient_y = numpy.angle(array[1:, :] * numpy.conj(array[:-1, :]))
    is_bright_x = is_bright[:, 1:] & is_bright[:, :-1]
    is_bright_y = is_bright[1:, :] & is_bright[:-1, :]
    midpoint_x = numpy.broadcast_to(0.5 * (x_px[1:] + x_px[:-1]), gradient_x.shape)[is_bright_x]
    midpoint_y = numpy.broadcast_to(
        0.5 * (y_px[1:, numpy.newaxis] + y_px[:-1, numpy.newaxis]), gradient_y.shape
    )[is_bright_y]

    design = numpy.zeros((midpoint_x.size + midpoint_y.size, 3))
    design[: midpoint_x.size, 0] = 2.0 * midpoint_x
    design[: midpoint_x.size, 1] = 1.0
    design[midpoint_x.size :, 0] = 2.0 * midpoint_y
    design[midpoint_x.size :, 2] = 1.0
    gradients = numpy.concatenate([gradient_x[is_bright_x], gradient_y[is_bright_y]])
    solution, *_ = numpy.linalg.lstsq(design, gradients, rcond=None)
    return float(solution[0])


class TestApplyDefocusPhase:
    """A probe sampled a signed distance z past its focus carries exp(+i pi r^2 / (lambda z)).

    The sign is pinned against the codebase's own propagators rather than derived:
    curvature that claims a focus behind the probe must focus there when propagated
    back, and must match the curvature a zone plate produces past its focus.
    """

    @pytest.mark.parametrize('defocus_distance_m', [_DEFOCUS_DISTANCE_M, -_DEFOCUS_DISTANCE_M])
    def test_propagating_back_by_the_defocus_reaches_the_focus(
        self, defocus_distance_m: float, caplog: pytest.LogCaptureFixture
    ) -> None:
        disk = generate_disk_probe(_defocus_geometry(), radius_m=_DEFOCUS_DISK_RADIUS_M)

        with caplog.at_level('WARNING', logger='ptychodus.api.simulate.probe'):
            defocused = apply_defocus_phase(
                disk,
                photon_wavelength_m=_DEFOCUS_WAVELENGTH_M,
                defocus_distance_m=defocus_distance_m,
            )

        assert caplog.text == ''

        aperture_peak, aperture_width_m = _peak_and_rms_width(defocused)
        toward_peak, toward_width_m = _peak_and_rms_width(
            propagate_probe(
                defocused,
                photon_wavelength_m=_DEFOCUS_WAVELENGTH_M,
                propagation_distance_m=-defocus_distance_m,
            )
        )
        away_peak, away_width_m = _peak_and_rms_width(
            propagate_probe(
                defocused,
                photon_wavelength_m=_DEFOCUS_WAVELENGTH_M,
                propagation_distance_m=+defocus_distance_m,
            )
        )

        assert toward_peak > 100.0 * aperture_peak
        assert toward_width_m < 0.5 * aperture_width_m
        assert away_peak < aperture_peak
        assert away_width_m > 1.5 * aperture_width_m

    @pytest.mark.parametrize('defocus_distance_m', [1.0e-4, -1.0e-4])
    def test_matches_the_curvature_of_a_zone_plate_past_its_focus(
        self, defocus_distance_m: float
    ) -> None:
        geometry = _fzp_probe_geometry()
        zone_plate_probe = generate_fresnel_zone_plate_probe(
            geometry,
            _FZP_ZONE_PLATE,
            photon_wavelength_m=_FZP_WAVELENGTH_M,
            defocus_distance_m=defocus_distance_m,
        )
        # The geometric cone of the zone plate at this defocus.
        cone_radius_m = _FZP_ZONE_PLATE.get_numerical_aperture(_FZP_WAVELENGTH_M) * abs(
            defocus_distance_m
        )
        disk_probe = apply_defocus_phase(
            generate_disk_probe(geometry, radius_m=cone_radius_m),
            photon_wavelength_m=_FZP_WAVELENGTH_M,
            defocus_distance_m=defocus_distance_m,
        )

        zone_plate_amplitude = numpy.abs(zone_plate_probe.get_array()[0])
        zone_plate_curvature = _fit_phase_curvature(
            zone_plate_probe, zone_plate_amplitude > 0.3 * zone_plate_amplitude.max()
        )
        disk_curvature = _fit_phase_curvature(
            disk_probe, numpy.abs(disk_probe.get_array()[0]) > 0.5
        )

        assert numpy.sign(zone_plate_curvature) == numpy.sign(defocus_distance_m)
        assert numpy.sign(disk_curvature) == numpy.sign(defocus_distance_m)

    def test_zero_defocus_returns_the_probe_unchanged(self) -> None:
        probe = _make_single_mode_probe()

        assert (
            apply_defocus_phase(
                probe, photon_wavelength_m=_DEFOCUS_WAVELENGTH_M, defocus_distance_m=0.0
            )
            is probe
        )

    def test_every_mode_takes_the_same_phase_and_keeps_its_power(self) -> None:
        rng = numpy.random.default_rng(3)
        array = rng.normal(size=(3, 32, 32)) + 1j * rng.normal(size=(3, 32, 32))
        probe = Probe(array=array, pixel_geometry=PIXEL_GEOMETRY)

        defocused = apply_defocus_phase(
            probe, photon_wavelength_m=_DEFOCUS_WAVELENGTH_M, defocus_distance_m=1.0e-3
        ).get_array()

        numpy.testing.assert_allclose(
            numpy.sum(intensity(defocused), axis=(-2, -1)),
            numpy.sum(intensity(array), axis=(-2, -1)),
        )
        factor = defocused / array
        numpy.testing.assert_allclose(factor[1], factor[0])
        numpy.testing.assert_allclose(factor[2], factor[0])

    def test_honors_a_non_square_pixel_on_a_non_square_grid(self) -> None:
        width_px, height_px = 32, 24
        pixel_width_m, pixel_height_m = 1.0e-8, 2.0e-8
        geometry = _defocus_geometry(
            width_px, height_px, pixel_width_m=pixel_width_m, pixel_height_m=pixel_height_m
        )
        flat = Probe(
            array=numpy.ones((height_px, width_px), dtype=complex),
            pixel_geometry=geometry.get_pixel_geometry(),
        )

        defocused = apply_defocus_phase(
            flat, photon_wavelength_m=_DEFOCUS_WAVELENGTH_M, defocus_distance_m=1.0e-3
        ).get_array()[0]

        x_m = (numpy.arange(width_px) - width_px // 2) * pixel_width_m
        y_m = (numpy.arange(height_px) - height_px // 2) * pixel_height_m
        r2_m2 = numpy.square(x_m[numpy.newaxis, :]) + numpy.square(y_m[:, numpy.newaxis])
        expected = numpy.exp(1j * PI * r2_m2 / (_DEFOCUS_WAVELENGTH_M * 1.0e-3))
        numpy.testing.assert_allclose(defocused, expected, atol=1e-12)

    def test_centers_the_curvature_on_the_beam_axis(self) -> None:
        """Centered on pixel N // 2, the curvature is point-symmetric about that pixel:
        a reflection about it, which leaves the first row and column in place, leaves
        the phase unchanged. Centered anywhere else it would add a tilt."""
        flat = Probe(
            array=numpy.ones((16, 20), dtype=complex),
            pixel_geometry=PixelGeometry(width_m=1.0e-8, height_m=1.5e-8),
        )

        defocused = apply_defocus_phase(
            flat, photon_wavelength_m=_DEFOCUS_WAVELENGTH_M, defocus_distance_m=1.0e-3
        ).get_array()
        reflected = numpy.roll(defocused[..., ::-1, ::-1], shift=(1, 1), axis=(-2, -1))

        numpy.testing.assert_allclose(defocused, reflected, rtol=1e-12)

    @staticmethod
    def _defocus_rectangle(
        caplog: pytest.LogCaptureFixture, *, width_m: float, height_m: float
    ) -> str:
        """Defocus a rectangle 20 um downstream on a 64 x 10 nm grid; return the log."""
        rectangle = generate_rectangular_probe(
            _defocus_geometry(64, 64), width_m=width_m, height_m=height_m
        )

        with caplog.at_level('WARNING', logger='ptychodus.api.simulate.probe'):
            apply_defocus_phase(
                rectangle, photon_wavelength_m=_DEFOCUS_WAVELENGTH_M, defocus_distance_m=2.0e-5
            )

        return caplog.text

    def test_warns_about_aliasing_along_x_alone(self, caplog: pytest.LogCaptureFixture) -> None:
        # Nyquist is 5e7/m; the 0.5 um edge reaches 1.2e8/m and the 50 nm edge 1.2e7/m.
        text = self._defocus_rectangle(caplog, width_m=5.0e-7, height_m=5.0e-8)

        assert 'aliased along x' in text
        assert 'aliased along y' not in text

    def test_warns_about_aliasing_along_y_alone(self, caplog: pytest.LogCaptureFixture) -> None:
        text = self._defocus_rectangle(caplog, width_m=5.0e-8, height_m=5.0e-7)

        assert 'aliased along y' in text
        assert 'aliased along x' not in text

    def test_warns_about_a_small_fresnel_number(self, caplog: pytest.LogCaptureFixture) -> None:
        # R^2 / (lambda z) = (100 nm)^2 / (1e-10 m * 1 mm) = 0.1
        disk = generate_disk_probe(_defocus_geometry(64, 64), radius_m=1.0e-7)

        with caplog.at_level('WARNING', logger='ptychodus.api.simulate.probe'):
            apply_defocus_phase(
                disk, photon_wavelength_m=_DEFOCUS_WAVELENGTH_M, defocus_distance_m=-1.0e-3
            )

        assert 'Fresnel number' in caplog.text
        assert 'aliased' not in caplog.text

    def test_fresnel_number_threshold_is_caller_adjustable(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        disk = generate_disk_probe(_defocus_geometry(), radius_m=_DEFOCUS_DISK_RADIUS_M)

        with caplog.at_level('WARNING', logger='ptychodus.api.simulate.probe'):
            apply_defocus_phase(
                disk,
                photon_wavelength_m=_DEFOCUS_WAVELENGTH_M,
                defocus_distance_m=_DEFOCUS_DISTANCE_M,
                min_fresnel_number=100.0,
            )

        assert 'Fresnel number' in caplog.text

    def test_significance_threshold_decides_which_pixels_must_be_sampled(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A faint pixel far out aliases, but only counts once the threshold admits it."""
        disk = generate_disk_probe(_defocus_geometry(128, 128), radius_m=1.0e-7)
        array = disk.get_array().copy()
        array[0, 64, 0] = 1.0e-3  # x = -0.635 um: 1.3e8/m at 50 um, beyond the 5e7/m limit
        probe = Probe(array=array, pixel_geometry=disk.get_pixel_geometry())

        with caplog.at_level('WARNING', logger='ptychodus.api.simulate.probe'):
            apply_defocus_phase(
                probe, photon_wavelength_m=_DEFOCUS_WAVELENGTH_M, defocus_distance_m=5.0e-5
            )

        assert caplog.text == ''

        with caplog.at_level('WARNING', logger='ptychodus.api.simulate.probe'):
            apply_defocus_phase(
                probe,
                photon_wavelength_m=_DEFOCUS_WAVELENGTH_M,
                defocus_distance_m=5.0e-5,
                significant_amplitude_ratio=1.0e-4,
            )

        assert 'aliased along x' in caplog.text


_KB_NUM_PX = 256
_KB_WAVELENGTH_M = 1.24e-10
_KB_PROBE_PITCH_M = 4e-9
_KB_GRAZING_ANGLE_RAD = 3e-3
_KB_FOCUS_DISTANCE_M = 0.05
_SINC_FWHM_FACTOR = 0.886


def _kb_probe_geometry() -> ProbeGeometry:
    return ProbeGeometry(
        width_px=_KB_NUM_PX,
        height_px=_KB_NUM_PX,
        pixel_width_m=_KB_PROBE_PITCH_M,
        pixel_height_m=_KB_PROBE_PITCH_M,
    )


def _kb_mirrors(
    numerical_aperture_x: float = 1.5e-3, numerical_aperture_y: float = 1.5e-3
) -> KirkpatrickBaezMirrorPair:
    return KirkpatrickBaezMirrorPair(
        horizontal=KirkpatrickBaezMirror.from_numerical_aperture(
            numerical_aperture_x,
            focus_distance_m=_KB_FOCUS_DISTANCE_M,
            grazing_angle_rad=_KB_GRAZING_ANGLE_RAD,
        ),
        vertical=KirkpatrickBaezMirror.from_numerical_aperture(
            numerical_aperture_y,
            focus_distance_m=_KB_FOCUS_DISTANCE_M,
            grazing_angle_rad=_KB_GRAZING_ANGLE_RAD,
        ),
    )


def _kb_pupil_mask(mirrors: KirkpatrickBaezMirrorPair, defocus_distance_m: float) -> numpy.ndarray:
    """Rebuild the pupil the generator forms, for an energy-conservation reference.

    Each pixel is the exact fraction of its area inside the projected aperture, built here
    independently of the generator's own helper.
    """
    reference_distance_m = mirrors.get_reference_distance_m()
    pupil_pixel_geometry = compute_far_field_pixel_geometry(
        _kb_probe_geometry().get_pixel_geometry(),
        ImageExtent(width_px=_KB_NUM_PX, height_px=_KB_NUM_PX),
        wavelength_m=_KB_WAVELENGTH_M,
        propagation_distance_m=reference_distance_m + defocus_distance_m,
    )
    lx = pupil_pixel_geometry.width_m * (numpy.arange(_KB_NUM_PX) - _KB_NUM_PX // 2)
    ly = pupil_pixel_geometry.height_m * (numpy.arange(_KB_NUM_PX) - _KB_NUM_PX // 2)
    half_x_m = mirrors.horizontal.get_numerical_aperture() * reference_distance_m
    half_y_m = mirrors.vertical.get_numerical_aperture() * reference_distance_m
    dx_m = pupil_pixel_geometry.width_m
    dy_m = pupil_pixel_geometry.height_m
    open_x = numpy.clip(
        (numpy.minimum(lx + dx_m / 2, half_x_m) - numpy.maximum(lx - dx_m / 2, -half_x_m)) / dx_m,
        0.0,
        1.0,
    )
    open_y = numpy.clip(
        (numpy.minimum(ly + dy_m / 2, half_y_m) - numpy.maximum(ly - dy_m / 2, -half_y_m)) / dy_m,
        0.0,
        1.0,
    )
    return open_y[:, numpy.newaxis] * open_x[numpy.newaxis, :]


def _interpolated_fwhm(profile: numpy.ndarray, pitch_m: float) -> float:
    """FWHM of a 1D profile with linear interpolation of the two half-maximum crossings.

    A profile still above half maximum at an array edge is reported out to that edge, so a
    beam wider than the window reads as the window rather than raising.
    """
    normalized = profile / profile.max()
    above = numpy.flatnonzero(normalized >= 0.5)
    lower, upper = int(above[0]), int(above[-1])

    if lower > 0:
        left = lower - (0.5 - normalized[lower - 1]) / (normalized[lower] - normalized[lower - 1])
    else:
        left = 0.0

    if upper < len(normalized) - 1:
        right = upper + (normalized[upper] - 0.5) / (normalized[upper] - normalized[upper + 1])
    else:
        right = float(len(normalized) - 1)

    return float((right - left) * pitch_m)


def _kb_central_cuts(probe: Probe) -> tuple[numpy.ndarray, numpy.ndarray]:
    probe_intensity = intensity(probe.get_array()[0])
    return probe_intensity[_KB_NUM_PX // 2, :], probe_intensity[:, _KB_NUM_PX // 2]


def _kb_peak_position_m(profile: numpy.ndarray) -> float:
    """Sub-pixel peak position relative to the array center, by parabolic refinement."""
    peak = int(numpy.argmax(profile))
    before, at, after = profile[peak - 1], profile[peak], profile[peak + 1]
    offset = 0.5 * (before - after) / (before - 2 * at + after)
    return float((peak + offset - (_KB_NUM_PX - 1) / 2) * _KB_PROBE_PITCH_M)


class TestKirkpatrickBaezMirror:
    def test_projected_aperture_is_the_grazing_projection(self) -> None:
        mirror = KirkpatrickBaezMirror(
            acceptance_length_m=0.1, grazing_angle_rad=3e-3, focus_distance_m=0.05
        )

        assert mirror.get_projected_aperture_m() == pytest.approx(0.1 * numpy.sin(3e-3), rel=1e-12)

    def test_numerical_aperture_inverts_the_alternate_constructor(self) -> None:
        """from_numerical_aperture must be the exact inverse of get_numerical_aperture."""
        mirror = KirkpatrickBaezMirror.from_numerical_aperture(
            1.25e-3, focus_distance_m=0.04, grazing_angle_rad=2.5e-3
        )

        assert mirror.get_numerical_aperture() == pytest.approx(1.25e-3, rel=1e-12)
        assert mirror.focus_distance_m == 0.04
        assert mirror.grazing_angle_rad == 2.5e-3

    def test_collimated_input_makes_the_focal_length_the_focus_distance(self) -> None:
        """A zero source distance denotes a collimated beam, where p q / (p + q) degenerates."""
        mirror = KirkpatrickBaezMirror(
            acceptance_length_m=0.1, grazing_angle_rad=3e-3, focus_distance_m=0.05
        )

        assert mirror.get_focal_length_m() == pytest.approx(0.05, rel=1e-12)

    def test_finite_source_distance_uses_the_thin_lens_formula(self) -> None:
        mirror = KirkpatrickBaezMirror(
            acceptance_length_m=0.1,
            grazing_angle_rad=3e-3,
            focus_distance_m=0.05,
            source_distance_m=45.0,
        )

        assert mirror.get_focal_length_m() == pytest.approx(45.0 * 0.05 / 45.05, rel=1e-12)

    @pytest.mark.parametrize(
        'override',
        [
            {'acceptance_length_m': 0.0},
            {'acceptance_length_m': -0.1},
            {'acceptance_length_m': math.inf},
            {'grazing_angle_rad': 0.0},
            {'grazing_angle_rad': 0.5 * PI},
            {'grazing_angle_rad': 2.0},
            {'focus_distance_m': 0.0},
            {'focus_distance_m': math.nan},
            {'focus_distance_m': math.inf},
            {'source_distance_m': -1.0},
        ],
    )
    def test_rejects_geometry_that_is_not_a_mirror(self, override: dict) -> None:
        """Rejected at construction, and the error names the field that is wrong.

        A zero focus distance would otherwise surface as a ZeroDivisionError from inside
        the numerical-aperture accessor, several frames from the value that caused it.
        Infinity needs saying separately: a bare positivity constraint admits it, since
        ``inf > 0`` holds.
        """
        kwargs = dict(acceptance_length_m=0.1, grazing_angle_rad=3e-3, focus_distance_m=0.05)
        kwargs.update(override)
        offending_field = next(iter(override))

        with pytest.raises(ValidationError, match=offending_field):
            KirkpatrickBaezMirror(**kwargs)

    def test_rejects_an_unknown_field(self) -> None:
        """A preset is a bare literal call, so a misspelled field must not pass silently."""
        with pytest.raises(ValidationError, match='grazing_angle'):
            # Misspelled on purpose; mypy agreeing the field is unknown is the point.
            KirkpatrickBaezMirror(  # type: ignore[call-arg]
                acceptance_length_m=0.1,
                grazing_angle=3e-3,
                focus_distance_m=0.05,
            )

    def test_a_pair_reports_which_mirror_is_wrong(self) -> None:
        """A nested mirror is validated as part of the pair, and the error locates it."""
        sound = dict(acceptance_length_m=0.1, grazing_angle_rad=3e-3, focus_distance_m=0.05)

        with pytest.raises(ValidationError, match='horizontal'):
            # Pydantic coerces each mapping into a KirkpatrickBaezMirror; that
            # coercion is what the nested-validation message under test comes from.
            KirkpatrickBaezMirrorPair(
                horizontal={**sound, 'focus_distance_m': 0.0},
                vertical=sound,
            )

    def test_reference_distance_is_the_mean_of_the_two_mirrors(self) -> None:
        pair = KirkpatrickBaezMirrorPair(
            horizontal=KirkpatrickBaezMirror(
                acceptance_length_m=0.1, grazing_angle_rad=3e-3, focus_distance_m=0.04
            ),
            vertical=KirkpatrickBaezMirror(
                acceptance_length_m=0.1, grazing_angle_rad=3e-3, focus_distance_m=0.06
            ),
        )

        assert pair.get_reference_distance_m() == pytest.approx(0.05, rel=1e-12)


class TestGenerateKbMirrorProbe:
    def test_declares_the_requested_geometry(self) -> None:
        geometry = _kb_probe_geometry()

        probe = generate_kb_mirror_probe(
            geometry, _kb_mirrors(), photon_wavelength_m=_KB_WAVELENGTH_M
        )

        assert probe.get_array().shape == (1, _KB_NUM_PX, _KB_NUM_PX)
        assert probe.get_pixel_geometry() == geometry.get_pixel_geometry()
        assert numpy.all(numpy.isfinite(probe.get_array()))

    @pytest.mark.parametrize(
        ('numerical_aperture_x', 'numerical_aperture_y'),
        [(1.5e-3, 1.5e-3), (1.5e-3, 7.5e-4), (1.0e-3, 2.0e-3)],
    )
    def test_focus_width_matches_the_uniform_slit_prediction(
        self, numerical_aperture_x: float, numerical_aperture_y: float
    ) -> None:
        """A uniformly filled slit of aperture NA focuses to 0.886 lambda / (2 NA) FWHM.

        Each axis takes the numerical aperture of its own mirror, so an anisotropic pair
        gives an anisotropic focus. The tolerance is loose because the FWHM is read off a
        grid whose pitch is a tenth of the focus.
        """
        mirrors = _kb_mirrors(numerical_aperture_x, numerical_aperture_y)

        probe = generate_kb_mirror_probe(
            _kb_probe_geometry(), mirrors, photon_wavelength_m=_KB_WAVELENGTH_M
        )

        cut_x, cut_y = _kb_central_cuts(probe)
        expected_x = _SINC_FWHM_FACTOR * _KB_WAVELENGTH_M / (2.0 * numerical_aperture_x)
        expected_y = _SINC_FWHM_FACTOR * _KB_WAVELENGTH_M / (2.0 * numerical_aperture_y)

        assert _interpolated_fwhm(cut_x, _KB_PROBE_PITCH_M) == pytest.approx(expected_x, rel=0.08)
        assert _interpolated_fwhm(cut_y, _KB_PROBE_PITCH_M) == pytest.approx(expected_y, rel=0.08)

    def test_astigmatism_puts_each_axis_waist_on_its_own_plane(self) -> None:
        """The x waist sits half the astigmatism upstream of the reference plane, y downstream.

        This is the property the single-propagation construction exists to deliver: a
        per-axis focus distance written into the pupil as residual curvature rather than
        as two separate propagations. Scanning defocus and locating each axis's narrowest
        plane tests the placement rather than merely that the two axes differ.
        """
        mirrors = _kb_mirrors()
        astigmatism_m = 200e-6
        defocus_distances_m = numpy.linspace(-1.5, 1.5, 7) * 0.5 * astigmatism_m

        widths_x = []
        widths_y = []

        for defocus_distance_m in defocus_distances_m:
            probe = generate_kb_mirror_probe(
                _kb_probe_geometry(),
                mirrors,
                photon_wavelength_m=_KB_WAVELENGTH_M,
                defocus_distance_m=float(defocus_distance_m),
                astigmatism_m=astigmatism_m,
            )
            cut_x, cut_y = _kb_central_cuts(probe)
            widths_x.append(_interpolated_fwhm(cut_x, _KB_PROBE_PITCH_M))
            widths_y.append(_interpolated_fwhm(cut_y, _KB_PROBE_PITCH_M))

        assert defocus_distances_m[int(numpy.argmin(widths_x))] == pytest.approx(
            -0.5 * astigmatism_m
        )
        assert defocus_distances_m[int(numpy.argmin(widths_y))] == pytest.approx(
            +0.5 * astigmatism_m
        )

        # At its own waist each axis reaches the uniform-slit limit for its aperture.
        expected_m = _SINC_FWHM_FACTOR * _KB_WAVELENGTH_M / (2.0 * 1.5e-3)

        # Read off a grid whose pitch is a tenth of the focus, the FWHM is a few % off.
        assert min(widths_x) == pytest.approx(expected_m, rel=0.08)
        assert min(widths_y) == pytest.approx(expected_m, rel=0.08)

    def test_probe_is_separable_without_figure_error(self) -> None:
        """A rectangular pupil with per-axis phase is a rank-one outer product."""
        probe = generate_kb_mirror_probe(
            _kb_probe_geometry(),
            _kb_mirrors(1.5e-3, 1.0e-3),
            photon_wavelength_m=_KB_WAVELENGTH_M,
            astigmatism_m=0.004,
        )

        array = probe.get_array()[0]

        assert numpy.linalg.matrix_rank(array, tol=1e-9 * numpy.abs(array).max()) == 1

    @pytest.mark.parametrize('defocus_distance_m', [0.0, -2 * _KB_FOCUS_DISTANCE_M])
    def test_conserves_energy_between_the_pupil_and_probe_planes(
        self, defocus_distance_m: float
    ) -> None:
        """The probe carries the photon count the pupil transmits.

        The pupil's modulus is each pixel's open fraction, so its bare intensity sum is the
        sum of those fractions squared, and propagation to the probe plane must preserve
        it: field arrays hold photons per pixel, so a pitch change leaves the plain sum
        alone. A
        slip in the pitch selection no longer shows up as a scale error here; it shows
        up in :meth:`test_focus_width_matches_the_uniform_slit_prediction`, whose focus
        width is a physical length and so depends on the grid.
        """
        mirrors = _kb_mirrors(1.5e-3, 1.0e-3)
        transmitted_counts = numpy.square(_kb_pupil_mask(mirrors, defocus_distance_m)).sum()

        probe = generate_kb_mirror_probe(
            _kb_probe_geometry(),
            mirrors,
            photon_wavelength_m=_KB_WAVELENGTH_M,
            defocus_distance_m=defocus_distance_m,
        )
        probe_counts = intensity(probe.get_array()[0]).sum()

        assert probe_counts == pytest.approx(transmitted_counts, rel=1e-9)

    def test_rejects_a_vanishing_propagation_distance(self) -> None:
        mirrors = _kb_mirrors()

        with pytest.raises(ValueError, match='nonzero'):
            generate_kb_mirror_probe(
                _kb_probe_geometry(),
                mirrors,
                photon_wavelength_m=_KB_WAVELENGTH_M,
                defocus_distance_m=-mirrors.get_reference_distance_m(),
            )

    def test_rejects_an_aperture_wider_than_the_pupil_window(self) -> None:
        """A coarse probe pitch shrinks the conjugate window until the NA no longer fits.

        Clipping it silently would quietly reduce the numerical aperture and so widen the
        focus, which is indistinguishable from having asked for a different optic.
        """
        coarse_geometry = ProbeGeometry(
            width_px=_KB_NUM_PX,
            height_px=_KB_NUM_PX,
            pixel_width_m=1e-7,
            pixel_height_m=1e-7,
        )

        with pytest.raises(ValueError, match='does not fit the pupil window'):
            generate_kb_mirror_probe(
                coarse_geometry, _kb_mirrors(), photon_wavelength_m=_KB_WAVELENGTH_M
            )

    def test_rejects_astigmatism_that_places_a_focus_at_the_pupil(self) -> None:
        mirrors = _kb_mirrors()

        with pytest.raises(ValueError, match='Astigmatism'):
            generate_kb_mirror_probe(
                _kb_probe_geometry(),
                mirrors,
                photon_wavelength_m=_KB_WAVELENGTH_M,
                astigmatism_m=2 * mirrors.get_reference_distance_m(),
            )

    def test_gaussian_truncation_suppresses_the_sinc_side_lobes(self) -> None:
        """Tapering the pupil trades focus width for side-lobe power, monotonically.

        A hard-edged pupil produces the sinc side lobes that a real KB focus does not
        have; this is the knob that removes them.
        """
        mirrors = _kb_mirrors()
        aperture_m = (
            2.0 * mirrors.horizontal.get_numerical_aperture() * (mirrors.get_reference_distance_m())
        )

        def first_side_lobe_ratio(incident_beam_fwhm_m: float) -> float:
            probe = generate_kb_mirror_probe(
                _kb_probe_geometry(),
                mirrors,
                photon_wavelength_m=_KB_WAVELENGTH_M,
                incident_beam_fwhm_x_m=incident_beam_fwhm_m,
            )
            cut = _kb_central_cuts(probe)[0]
            # Tapering widens the main lobe, so the wing has to start at the first
            # minimum past the peak rather than at a fixed pixel offset.
            half = cut[int(numpy.argmax(cut)) :]
            descending = numpy.flatnonzero(numpy.diff(half) >= 0.0)
            return float(half[int(descending[0]) + 1 :].max() / cut.max())

        uniform = first_side_lobe_ratio(0.0)
        tapered = first_side_lobe_ratio(0.6 * aperture_m)
        strongly_tapered = first_side_lobe_ratio(0.3 * aperture_m)

        assert tapered < uniform
        assert strongly_tapered < tapered

    def test_a_very_wide_incident_beam_recovers_the_uniform_pupil(self) -> None:
        mirrors = _kb_mirrors()
        aperture_m = (
            2.0 * mirrors.horizontal.get_numerical_aperture() * (mirrors.get_reference_distance_m())
        )

        uniform = generate_kb_mirror_probe(
            _kb_probe_geometry(), mirrors, photon_wavelength_m=_KB_WAVELENGTH_M
        )
        nearly_uniform = generate_kb_mirror_probe(
            _kb_probe_geometry(),
            mirrors,
            photon_wavelength_m=_KB_WAVELENGTH_M,
            incident_beam_fwhm_x_m=1e4 * aperture_m,
            incident_beam_fwhm_y_m=1e4 * aperture_m,
        )

        numpy.testing.assert_allclose(
            nearly_uniform.get_array(), uniform.get_array(), rtol=1e-6, atol=1e-12
        )

    def test_piston_figure_error_is_a_global_phase(self) -> None:
        """Legendre order zero adds a constant height, which cannot change the intensity."""
        geometry = _kb_probe_geometry()
        mirrors = _kb_mirrors()

        plain = generate_kb_mirror_probe(
            geometry, mirrors, photon_wavelength_m=_KB_WAVELENGTH_M
        ).get_array()
        with_piston = generate_kb_mirror_probe(
            geometry,
            mirrors,
            photon_wavelength_m=_KB_WAVELENGTH_M,
            figure_error_x=[LegendreMode(coefficient_m=3e-9, order=0)],
        ).get_array()

        numpy.testing.assert_allclose(intensity(with_piston), intensity(plain), rtol=1e-9)

    def test_second_order_figure_error_is_equivalent_to_a_defocus(self) -> None:
        """P_2 is a quadratic height error, so it adds pupil curvature like a defocus does.

        Matching the quadratic coefficients gives 1/z_eff = 1/z_ref + 6 sin(theta) c2 / a^2,
        with a the pupil half-aperture. The probe carrying the figure error at zero defocus
        must then be as sharp as a clean probe explicitly defocused to that plane.
        """
        geometry = _kb_probe_geometry()
        mirrors = _kb_mirrors()
        reference_distance_m = mirrors.get_reference_distance_m()
        half_aperture_m = mirrors.horizontal.get_numerical_aperture() * reference_distance_m
        coefficient_m = 2.0e-9

        effective_distance_m = 1.0 / (
            1.0 / reference_distance_m
            + 6.0 * numpy.sin(_KB_GRAZING_ANGLE_RAD) * coefficient_m / half_aperture_m**2
        )
        equivalent_defocus_m = effective_distance_m - reference_distance_m

        def sharpness(probe: Probe) -> float:
            cut = _kb_central_cuts(probe)[0]
            return float(numpy.square(cut).sum() / numpy.square(cut.sum()))

        from_figure_error = sharpness(
            generate_kb_mirror_probe(
                geometry,
                mirrors,
                photon_wavelength_m=_KB_WAVELENGTH_M,
                figure_error_x=[LegendreMode(coefficient_m=coefficient_m, order=2)],
            )
        )
        from_defocus = sharpness(
            generate_kb_mirror_probe(
                geometry,
                mirrors,
                photon_wavelength_m=_KB_WAVELENGTH_M,
                defocus_distance_m=equivalent_defocus_m,
            )
        )

        assert equivalent_defocus_m < 0.0
        # 1.3e-4 measured: the equivalence holds to the pupil's paraxial order.
        assert from_figure_error == pytest.approx(from_defocus, rel=5e-4)

    def test_first_order_figure_error_shifts_the_focus_laterally(self) -> None:
        """P_1 is a tilt, which steers the focus by 2 z sin(theta) c1 / a.

        The comparison is differential because the probe grid is centered on N // 2 while
        the transverse-coordinate convention centers on (N - 1) / 2; that half-pixel offset
        is common to every propagator output here and cancels between the two signs.
        """
        geometry = _kb_probe_geometry()
        mirrors = _kb_mirrors()
        reference_distance_m = mirrors.get_reference_distance_m()
        half_aperture_m = mirrors.horizontal.get_numerical_aperture() * reference_distance_m
        coefficient_m = 1.0e-8

        def peak_position_m(signed_coefficient_m: float) -> float:
            probe = generate_kb_mirror_probe(
                geometry,
                mirrors,
                photon_wavelength_m=_KB_WAVELENGTH_M,
                figure_error_x=[LegendreMode(coefficient_m=signed_coefficient_m, order=1)],
            )
            return _kb_peak_position_m(_kb_central_cuts(probe)[0])

        measured = peak_position_m(coefficient_m) - peak_position_m(-coefficient_m)
        expected = (
            -4.0
            * reference_distance_m
            * numpy.sin(_KB_GRAZING_ANGLE_RAD)
            * coefficient_m
            / half_aperture_m
        )

        # A first-order figure error tilts the wavefront, which shifts the focus exactly; the
        # interpolated peaks land 2e-8 apart from it, so the bound leaves FFT roundoff room.
        assert measured == pytest.approx(expected, rel=1e-7)


_EQUIVALENT_FRAME_DEFOCUS_M = 100e-6
_EQUIVALENT_FRAME_DETECTOR_DISTANCE_M = 1.0


def _fzp_probe_at_defocus(*, equivalent: bool) -> Probe:
    probe = generate_fresnel_zone_plate_probe(
        _fzp_probe_geometry(),
        _FZP_ZONE_PLATE,
        photon_wavelength_m=_FZP_WAVELENGTH_M,
        defocus_distance_m=_EQUIVALENT_FRAME_DEFOCUS_M,
    )
    return to_reconstruction_frame(
        probe,
        exit_wave_propagation=(
            ExitWavePropagation.ANGULAR_SPECTRUM if equivalent else ExitWavePropagation.FRAUNHOFER
        ),
        photon_wavelength_m=_FZP_WAVELENGTH_M,
        defocus_distance_m=_EQUIVALENT_FRAME_DEFOCUS_M,
    )


def _kb_probe_at_defocus(*, equivalent: bool) -> Probe:
    probe = generate_kb_mirror_probe(
        _kb_probe_geometry(),
        _kb_mirrors(),
        photon_wavelength_m=_KB_WAVELENGTH_M,
        defocus_distance_m=_EQUIVALENT_FRAME_DEFOCUS_M,
    )
    return to_reconstruction_frame(
        probe,
        exit_wave_propagation=(
            ExitWavePropagation.ANGULAR_SPECTRUM if equivalent else ExitWavePropagation.FRAUNHOFER
        ),
        photon_wavelength_m=_KB_WAVELENGTH_M,
        defocus_distance_m=_EQUIVALENT_FRAME_DEFOCUS_M,
    )


def _detector_intensity(probe: Probe, *, wavelength_m: float, distance_m: float) -> numpy.ndarray:
    """The intensity a single-step Fresnel transform carries *probe* to over *distance_m*."""
    pixel_geometry = probe.get_pixel_geometry()
    parameters = PropagatorParameters(
        wavelength_m=wavelength_m,
        width_px=probe.width_px,
        height_px=probe.height_px,
        pixel_width_m=pixel_geometry.width_m,
        pixel_height_m=pixel_geometry.height_m,
        propagation_distance_m=distance_m,
    )
    return intensity(FresnelTransformPropagator(parameters).propagate(probe.get_array()[0]))


class TestEquivalentFrame:
    """A focused probe with its focus curvature removed obeys the Fresnel scaling theorem.

    The detector `z_d` past an object sampled `z` past the focus records, at pitch
    `lambda z_d / (N dx)`, the same intensity the equivalent probe carried over
    `z_d / M` records at a pitch M times finer, where `M = (z + z_d) / z`. Those are
    index for index the same grid, so the two intensities agree pixel for pixel. A wrong
    sign, or a curvature centred anywhere but where the propagator centres its grid,
    breaks the agreement.
    """

    _MAGNIFICATION = (
        _EQUIVALENT_FRAME_DEFOCUS_M + _EQUIVALENT_FRAME_DETECTOR_DISTANCE_M
    ) / _EQUIVALENT_FRAME_DEFOCUS_M

    @pytest.mark.parametrize(
        ('generate', 'wavelength_m'),
        [(_fzp_probe_at_defocus, _FZP_WAVELENGTH_M), (_kb_probe_at_defocus, _KB_WAVELENGTH_M)],
        ids=['zone_plate', 'kb_mirrors'],
    )
    def test_the_cone_beam_and_its_equivalent_record_the_same_hologram(
        self, generate: Any, wavelength_m: float
    ) -> None:
        lab = _detector_intensity(
            generate(equivalent=False),
            wavelength_m=wavelength_m,
            distance_m=_EQUIVALENT_FRAME_DETECTOR_DISTANCE_M,
        )
        equivalent = _detector_intensity(
            generate(equivalent=True),
            wavelength_m=wavelength_m,
            distance_m=_EQUIVALENT_FRAME_DETECTOR_DISTANCE_M / self._MAGNIFICATION,
        )

        numpy.testing.assert_allclose(equivalent, lab, rtol=0.0, atol=1e-9 * lab.max())

    def test_the_curvature_removed_is_centred_where_the_propagator_centres_its_grid(
        self,
    ) -> None:
        curved = _fzp_probe_at_defocus(equivalent=False).get_array()[0]
        flat = _fzp_probe_at_defocus(equivalent=True).get_array()[0]
        x_m = _FZP_PROBE_PITCH_M * (numpy.arange(_FZP_NUM_PX) - _FZP_NUM_PX // 2)
        radius2_m2 = numpy.square(x_m)[:, numpy.newaxis] + numpy.square(x_m)[numpy.newaxis, :]
        sphere = numpy.exp(1j * PI * radius2_m2 / (_FZP_WAVELENGTH_M * _EQUIVALENT_FRAME_DEFOCUS_M))

        numpy.testing.assert_allclose(flat * sphere, curved, rtol=1e-12, atol=1e-12)

    def test_at_the_focus_there_is_nothing_to_remove(self) -> None:
        probe = generate_fresnel_zone_plate_probe(
            _fzp_probe_geometry(),
            _FZP_ZONE_PLATE,
            photon_wavelength_m=_FZP_WAVELENGTH_M,
            defocus_distance_m=0.0,
        )

        removed = remove_defocus_phase(
            probe, photon_wavelength_m=_FZP_WAVELENGTH_M, defocus_distance_m=0.0
        )

        assert removed is probe

    @pytest.mark.parametrize('defocus_m', [1.0e-4, -3.0e-5])
    def test_removing_inverts_applying(self, defocus_m: float) -> None:
        rng = numpy.random.default_rng(3)
        probe = Probe(
            array=rng.standard_normal((2, 16, 20)) + 1j * rng.standard_normal((2, 16, 20)),
            pixel_geometry=PixelGeometry(width_m=1.0e-8, height_m=1.5e-8),
        )

        round_trip = remove_defocus_phase(
            apply_defocus_phase(
                probe, photon_wavelength_m=_FZP_WAVELENGTH_M, defocus_distance_m=defocus_m
            ),
            photon_wavelength_m=_FZP_WAVELENGTH_M,
            defocus_distance_m=defocus_m,
        )

        numpy.testing.assert_allclose(round_trip.get_array(), probe.get_array(), atol=1e-12)

    def test_far_field_keeps_the_physical_probe(self) -> None:
        probe = _fzp_probe_at_defocus(equivalent=False)
        unchanged = to_reconstruction_frame(
            probe,
            exit_wave_propagation=ExitWavePropagation.FRAUNHOFER,
            photon_wavelength_m=_FZP_WAVELENGTH_M,
            defocus_distance_m=_EQUIVALENT_FRAME_DEFOCUS_M,
        )

        assert unchanged is probe


class TestGenerateMirrorFigureError:
    def test_realized_rms_slope_matches_the_request(self) -> None:
        """Legendre derivatives are not orthogonal, so the whole series is rescaled at once.

        Scaling each coefficient by 1 / sqrt(n (n + 1)) would be wrong: the Gram matrix of
        the derivatives has off-diagonal entries as large as its diagonal.
        """
        acceptance_length_m = 0.1
        rms_slope_error_rad = 100e-9

        for seed in range(4):
            modes = generate_mirror_figure_error(
                numpy.random.default_rng(seed),
                rms_slope_error_rad=rms_slope_error_rad,
                acceptance_length_m=acceptance_length_m,
                num_modes=10,
            )

            assert _realized_rms_slope(modes, acceptance_length_m) == pytest.approx(
                rms_slope_error_rad, rel=1e-9
            )

    def test_is_reproducible_from_the_seed(self) -> None:
        kwargs: dict[str, Any] = dict(
            rms_slope_error_rad=50e-9, acceptance_length_m=0.1, num_modes=8
        )

        first = generate_mirror_figure_error(numpy.random.default_rng(7), **kwargs)
        again = generate_mirror_figure_error(numpy.random.default_rng(7), **kwargs)
        other = generate_mirror_figure_error(numpy.random.default_rng(8), **kwargs)

        assert first == again
        assert first != other

    def test_omits_orders_below_the_lowest_requested(self) -> None:
        """The default skips piston and tilt, as mirror metrology quotes residual figure."""
        modes = generate_mirror_figure_error(
            numpy.random.default_rng(0),
            rms_slope_error_rad=50e-9,
            acceptance_length_m=0.1,
            num_modes=6,
        )

        assert [mode.order for mode in modes] == [2, 3, 4, 5, 6, 7]

    def test_more_negative_psd_exponent_concentrates_power_at_low_orders(self) -> None:
        def coefficient_decay(psd_exponent: float) -> float:
            modes = generate_mirror_figure_error(
                numpy.random.default_rng(3),
                rms_slope_error_rad=50e-9,
                acceptance_length_m=0.1,
                num_modes=8,
                psd_exponent=psd_exponent,
            )
            magnitudes = numpy.fabs([mode.coefficient_m for mode in modes])
            return float(magnitudes[0] / magnitudes[-1])

        assert coefficient_decay(-4.0) > coefficient_decay(-2.0) > coefficient_decay(-1.0)

    def test_a_vanishing_slope_error_gives_a_flat_mirror(self) -> None:
        modes = generate_mirror_figure_error(
            numpy.random.default_rng(0),
            rms_slope_error_rad=0.0,
            acceptance_length_m=0.1,
            num_modes=5,
        )

        assert all(mode.coefficient_m == 0.0 for mode in modes)

    @pytest.mark.parametrize(
        ('override', 'match'),
        [
            ({'num_modes': 0}, 'at least one'),
            ({'lowest_order': -1}, 'non-negative'),
            ({'rms_slope_error_rad': -1.0}, 'non-negative'),
            ({'acceptance_length_m': 0.0}, 'positive'),
        ],
    )
    def test_rejects_invalid_arguments(self, override: dict, match: str) -> None:
        kwargs: dict[str, Any] = dict(
            rms_slope_error_rad=50e-9, acceptance_length_m=0.1, num_modes=5
        )
        kwargs.update(override)

        with pytest.raises(ValueError, match=match):
            generate_mirror_figure_error(numpy.random.default_rng(0), **kwargs)


def _realized_rms_slope(modes: list[LegendreMode], acceptance_length_m: float) -> float:
    """Independent quadrature over the aperture, with more nodes than the generator uses."""
    highest_order = max(mode.order for mode in modes)
    series = numpy.zeros(highest_order + 1)

    for mode in modes:
        series[mode.order] = mode.coefficient_m

    derivative = numpy.polynomial.legendre.legder(series)
    nodes, weights = numpy.polynomial.legendre.leggauss(4 * (highest_order + 1))
    slope = 2.0 * numpy.polynomial.legendre.legval(nodes, derivative) / acceptance_length_m
    return float(numpy.sqrt(0.5 * numpy.sum(weights * numpy.square(slope))))


def _gaussian_probe(sigma_m: float = 1.2e-7, num_px: int = 64) -> Probe:
    pixel_geometry = PixelGeometry(width_m=1e-8, height_m=1e-8)
    coordinate = (numpy.arange(num_px) - (num_px - 1) / 2) * pixel_geometry.width_m
    y, x = numpy.meshgrid(coordinate, coordinate, indexing='ij')
    array = numpy.exp(-(numpy.square(x) + numpy.square(y)) / (4 * sigma_m**2)).astype(complex)
    return Probe(array=array, pixel_geometry=pixel_geometry)


def _gsm(coherence_length_y_m: float = 1.2e-7) -> GaussianSchellStrategy:
    return GaussianSchellStrategy(
        beam_size_x_m=1.2e-7,
        coherence_length_x_m=1.2e-7,
        beam_size_y_m=1.2e-7,
        coherence_length_y_m=coherence_length_y_m,
    )


class TestGaussianSchellStrategy:
    def test_weight_ratio_matches_the_closed_form_at_equal_sigma_and_xi(self) -> None:
        """With sigma == xi the geometric ratio b / (a + b + c) collapses to (3 - sqrt(5)) / 2.

        a = 1 / (4 sigma^2) and b = 1 / (2 sigma^2) = 2 a give c = a sqrt(5), so the ratio
        is 2 / (3 + sqrt(5)) exactly, independent of the beam size itself.
        """
        weights = _gsm(coherence_length_y_m=1e9).get_imode_weights(6)
        expected_ratio = (3.0 - numpy.sqrt(5.0)) / 2.0

        assert weights[1] / weights[0] == pytest.approx(expected_ratio, rel=1e-12)

    def test_the_coherent_limit_leaves_a_single_occupied_mode(self) -> None:
        strategy = GaussianSchellStrategy(
            beam_size_x_m=1.2e-7,
            coherence_length_x_m=1e9,
            beam_size_y_m=1.2e-7,
            coherence_length_y_m=1e9,
        )
        weights = strategy.get_imode_weights(4)

        assert weights[0] / weights.sum() == pytest.approx(1.0, rel=1e-12)

    def test_anisotropic_coherence_puts_the_extra_modes_on_the_incoherent_axis(self) -> None:
        """A KB beam is typically far less coherent in one direction than the other."""
        strategy = GaussianSchellStrategy(
            beam_size_x_m=1.2e-7,
            coherence_length_x_m=6e-8,
            beam_size_y_m=1.2e-7,
            coherence_length_y_m=1e9,
        )

        assert strategy.get_imode_orders(5) == [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)]

    def test_weights_decrease_with_mode_index(self) -> None:
        weights = _gsm(coherence_length_y_m=2.4e-7).get_imode_weights(6)

        assert numpy.all(numpy.diff(weights) <= 0.0)

    def test_gram_schmidt_keeps_the_dominant_mode_and_orthogonalizes_the_rest(self) -> None:
        """Mode zero must survive as the input probe so the analytic weights stay attached.

        An SVD basis for the same span would not: it mixes every mode into every output,
        after which the eigenvalue spectrum describes nothing in particular.
        """
        probe = _gaussian_probe()
        num_imodes = 5

        result = generate_incoherent_probe_modes(probe, num_imodes, strategy=_gsm())
        rows = result.get_array().reshape(num_imodes, -1)
        unit_rows = rows / numpy.linalg.norm(rows, axis=1, keepdims=True)
        dominant = probe.get_array()[0].ravel()

        overlap = numpy.abs(unit_rows @ unit_rows.conj().T)

        assert numpy.abs(overlap - numpy.eye(num_imodes)).max() < 1e-10
        assert abs(numpy.vdot(unit_rows[0], dominant / numpy.linalg.norm(dominant))) == (
            pytest.approx(1.0, rel=1e-12)
        )

    def test_realized_power_follows_the_analytic_spectrum(self) -> None:
        """A single-mode input has nothing to preserve, so the predicted spectrum applies."""
        probe = _gaussian_probe()
        strategy = _gsm(coherence_length_y_m=2.4e-7)

        result = generate_incoherent_probe_modes(probe, 5, strategy=strategy)
        array = result.get_array()
        realized = numpy.array([intensity(mode).sum() for mode in array])
        expected = strategy.get_imode_weights(5)

        numpy.testing.assert_allclose(
            realized / realized.sum(), expected / expected.sum(), rtol=1e-9
        )
        assert intensity(array).sum() == pytest.approx(intensity(probe.get_array()).sum(), rel=1e-9)

    @pytest.mark.parametrize(
        'override',
        [
            {'beam_size_x_m': 0.0},
            {'coherence_length_x_m': -1.0},
            {'beam_size_y_m': 0.0},
            {'coherence_length_y_m': 0.0},
        ],
    )
    def test_rejects_invalid_arguments(self, override: dict) -> None:
        kwargs = dict(
            beam_size_x_m=1.2e-7,
            coherence_length_x_m=1.2e-7,
            beam_size_y_m=1.2e-7,
            coherence_length_y_m=1.2e-7,
        )
        kwargs.update(override)

        with pytest.raises(ValueError):
            GaussianSchellStrategy(**kwargs)


class TestKbMirrorProbeSamplingWarnings:
    """The two sampling warnings pull in opposite directions and both scale with the grid.

    A finer probe pitch shrinks the conjugate window and so the pupil footprint, while a
    coarser one undersamples the focus; a grid too small satisfies neither.
    """

    def test_warns_when_the_pupil_is_too_coarse_for_figure_error(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        # A fine probe pitch shrinks the conjugate window, so the aperture lands on few pixels.
        fine_geometry = ProbeGeometry(
            width_px=_KB_NUM_PX,
            height_px=_KB_NUM_PX,
            pixel_width_m=2e-10,
            pixel_height_m=2e-10,
        )

        with caplog.at_level('WARNING', logger='ptychodus.api.simulate.probe'):
            generate_kb_mirror_probe(
                fine_geometry,
                _kb_mirrors(),
                photon_wavelength_m=_KB_WAVELENGTH_M,
                figure_error_x=[LegendreMode(coefficient_m=1e-9, order=3)],
            )

        assert 'figure error' in caplog.text

    def test_stays_quiet_about_the_pupil_without_figure_error(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A coarsely sampled pupil only matters once something is written onto it."""
        fine_geometry = ProbeGeometry(
            width_px=_KB_NUM_PX,
            height_px=_KB_NUM_PX,
            pixel_width_m=2e-10,
            pixel_height_m=2e-10,
        )

        with caplog.at_level('WARNING', logger='ptychodus.api.simulate.probe'):
            generate_kb_mirror_probe(
                fine_geometry, _kb_mirrors(), photon_wavelength_m=_KB_WAVELENGTH_M
            )

        assert 'figure error' not in caplog.text

    def test_warns_when_the_focus_is_undersampled(self, caplog: pytest.LogCaptureFixture) -> None:
        """A high numerical aperture on a coarse grid puts the focus below two pixels."""
        with caplog.at_level('WARNING', logger='ptychodus.api.simulate.probe'):
            generate_kb_mirror_probe(
                _kb_probe_geometry(),
                _kb_mirrors(1.0e-2, 1.0e-2),
                photon_wavelength_m=_KB_WAVELENGTH_M,
            )

        assert 'undersampled' in caplog.text

    def test_stays_quiet_at_the_default_sampling(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level('WARNING', logger='ptychodus.api.simulate.probe'):
            generate_kb_mirror_probe(
                _kb_probe_geometry(),
                _kb_mirrors(),
                photon_wavelength_m=_KB_WAVELENGTH_M,
                figure_error_x=[LegendreMode(coefficient_m=1e-9, order=3)],
            )

        assert caplog.text == ''

    def test_pupil_threshold_is_caller_adjustable(self, caplog: pytest.LogCaptureFixture) -> None:
        """The default sampling is quiet, so demanding a better-resolved pupil must warn."""
        with caplog.at_level('WARNING', logger='ptychodus.api.simulate.probe'):
            generate_kb_mirror_probe(
                _kb_probe_geometry(),
                _kb_mirrors(),
                photon_wavelength_m=_KB_WAVELENGTH_M,
                figure_error_x=[LegendreMode(coefficient_m=1e-9, order=3)],
                min_pupil_px_for_figure_error=64.0,
            )

        assert 'figure error' in caplog.text

    def test_focus_threshold_is_caller_adjustable(self, caplog: pytest.LogCaptureFixture) -> None:
        """Likewise for demanding more probe pixels across the focus."""
        with caplog.at_level('WARNING', logger='ptychodus.api.simulate.probe'):
            generate_kb_mirror_probe(
                _kb_probe_geometry(),
                _kb_mirrors(),
                photon_wavelength_m=_KB_WAVELENGTH_M,
                min_px_per_focus_fwhm=16.0,
            )

        assert 'undersampled' in caplog.text

    def test_thresholds_can_be_silenced(self, caplog: pytest.LogCaptureFixture) -> None:
        """A caller who knows the grid is coarse on purpose can turn both warnings off."""
        with caplog.at_level('WARNING', logger='ptychodus.api.simulate.probe'):
            generate_kb_mirror_probe(
                _kb_probe_geometry(),
                _kb_mirrors(1.0e-2, 1.0e-2),
                photon_wavelength_m=_KB_WAVELENGTH_M,
                figure_error_x=[LegendreMode(coefficient_m=1e-9, order=3)],
                min_pupil_px_for_figure_error=0.0,
                min_px_per_focus_fwhm=0.0,
            )

        assert caplog.text == ''


def _warm_probe(num_imodes: int = 2, power_split: float = 0.1) -> Probe:
    """A converged-looking probe whose higher mode is not polynomial-representable."""
    pixel_geometry = PixelGeometry(width_m=1e-8, height_m=1e-8)
    num_px = 48
    coordinate = (numpy.arange(num_px) - (num_px - 1) / 2) * pixel_geometry.width_m
    y, x = numpy.meshgrid(coordinate, coordinate, indexing='ij')
    radius = numpy.hypot(x, y)
    angle = numpy.arctan2(y, x)
    dominant = numpy.exp(-(x**2 + y**2) / (2 * (1.2e-7) ** 2)).astype(complex)

    modes = [dominant]

    for order in range(1, num_imodes):
        extra = dominant * numpy.exp(1j * order * angle) * numpy.sin(6 * order * radius / 1e-7)
        extra *= numpy.sqrt(power_split * intensity(dominant).sum() / intensity(extra).sum())
        modes.append(extra)

    return Probe(array=numpy.stack(modes), pixel_geometry=pixel_geometry)


def _all_strategies() -> list[IncoherentModeStrategy]:
    return [
        RandomPhaseRampStrategy(numpy.random.default_rng(0)),
        GaussianSchellStrategy(
            beam_size_x_m=1.2e-7,
            coherence_length_x_m=1.2e-7,
            beam_size_y_m=1.2e-7,
            coherence_length_y_m=1.2e-7,
        ),
        ProbeMomentPolynomialStrategy(),
        ProbeDerivativeStrategy(),
    ]


class TestIncoherentModeContract:
    """Mode handling is shared by every strategy, so every strategy must honor it."""

    @pytest.mark.parametrize('strategy', _all_strategies())
    def test_existing_modes_are_preserved_by_identity(
        self, strategy: IncoherentModeStrategy
    ) -> None:
        """Expanding a converged probe must keep each mode itself, not merely its span.

        An SVD basis preserves the subspace while mixing every input mode into every
        output; measured that way a converged second mode came back with an overlap of
        0.025 against itself. Preserving the span is not preserving the mixed state.
        """
        probe = _warm_probe()
        before = probe.get_array()

        result = generate_incoherent_probe_modes(probe, 4, strategy=strategy)

        rows = result.get_array().reshape(4, -1)
        unit_rows = rows / numpy.linalg.norm(rows, axis=1, keepdims=True)

        for imode in range(before.shape[0]):
            reference = before[imode].ravel()
            reference = reference / numpy.linalg.norm(reference)
            overlap = abs(numpy.vdot(unit_rows[imode], reference))
            assert overlap == pytest.approx(1.0, abs=1e-9), f'mode {imode} overlap {overlap}'

    @pytest.mark.parametrize('strategy', _all_strategies())
    def test_preserved_modes_keep_their_measured_power_ratio(
        self, strategy: IncoherentModeStrategy
    ) -> None:
        """A 90/10 warm start must not be flattened onto the decay profile."""
        probe = _warm_probe()
        before = numpy.array([intensity(mode).sum() for mode in probe.get_array()])
        before /= before.sum()

        array = generate_incoherent_probe_modes(probe, 4, strategy=strategy).get_array()
        after = numpy.array([intensity(mode).sum() for mode in array])

        preserved = after[:2] / after[:2].sum()
        numpy.testing.assert_allclose(preserved, before, rtol=1e-9)

    @pytest.mark.parametrize('strategy', _all_strategies())
    @pytest.mark.parametrize('num_imodes', [1, 2, 3, 5])
    def test_total_power_is_conserved_in_every_direction(
        self, strategy: IncoherentModeStrategy, num_imodes: int
    ) -> None:
        """Expanding, truncating and leaving the count alone must all keep the photons.

        A probe read from file is never rescaled afterward, so whatever this function
        does to the total is final, and the data constrains the probe-object product.
        """
        probe = _warm_probe(num_imodes=3)
        before = intensity(probe.get_array()).sum()

        array = generate_incoherent_probe_modes(probe, num_imodes, strategy=strategy).get_array()

        assert array.shape[0] == num_imodes
        assert intensity(array).sum() == pytest.approx(before, rel=1e-9)

    def test_truncation_keeps_the_strongest_modes(self) -> None:
        probe = _warm_probe(num_imodes=3)
        powers = numpy.array([intensity(mode).sum() for mode in probe.get_array()])
        strongest = probe.get_array()[int(numpy.argmax(powers))].ravel()
        strongest = strongest / numpy.linalg.norm(strongest)

        array = generate_incoherent_probe_modes(probe, 1).get_array()
        kept = array[0].ravel() / numpy.linalg.norm(array[0])

        assert abs(numpy.vdot(kept, strongest)) == pytest.approx(1.0, abs=1e-9)

    def test_matching_the_existing_count_leaves_the_mode_set_alone(self) -> None:
        probe = _warm_probe(num_imodes=3)

        array = generate_incoherent_probe_modes(probe, 3, orthogonalize=False).get_array()

        numpy.testing.assert_allclose(array, probe.get_array(), rtol=1e-9)

    def test_a_dropped_dependent_mode_does_not_cost_photons(self) -> None:
        """A floor that rejects every fill mode must redistribute, not discard, its share."""
        probe = _make_single_mode_probe()
        before = intensity(probe.get_array()).sum()

        array = generate_incoherent_probe_modes(probe, 4, mode_dependence_floor=1.0).get_array()

        assert intensity(array).sum() == pytest.approx(before, rel=1e-9)

    def test_the_default_strategy_is_used_when_none_is_named(self) -> None:
        probe = _make_single_mode_probe()

        implicit = generate_incoherent_probe_modes(probe, 3).get_array()
        explicit = generate_incoherent_probe_modes(
            probe, 3, strategy=DEFAULT_INCOHERENT_MODE_STRATEGY
        ).get_array()

        numpy.testing.assert_array_equal(implicit, explicit)

    def test_rejects_a_non_positive_mode_count(self) -> None:
        with pytest.raises(ValueError, match='at least one'):
            generate_incoherent_probe_modes(_make_single_mode_probe(), 0)


class TestProbeMomentPolynomialStrategy:
    def test_mode_zero_is_the_probe(self) -> None:
        probe = _make_single_mode_probe()
        array = generate_incoherent_probe_modes(probe, 4).get_array()

        dominant = probe.get_array()[0].ravel()
        dominant = dominant / numpy.linalg.norm(dominant)
        mode_zero = array[0].ravel() / numpy.linalg.norm(array[0])

        assert abs(numpy.vdot(mode_zero, dominant)) == pytest.approx(1.0, abs=1e-12)

    def test_decay_settings_set_the_weights(self) -> None:
        strategy = ProbeMomentPolynomialStrategy(
            decay_type=ProbeModeDecayType.EXPONENTIAL, decay_ratio=0.5
        )
        numpy.testing.assert_allclose(
            strategy.get_imode_weights(4), [1.0, 0.5, 0.25, 0.125], rtol=1e-12
        )

    def test_no_decay_leaves_the_later_modes_unoccupied(self) -> None:
        strategy = ProbeMomentPolynomialStrategy(decay_type=ProbeModeDecayType.NONE)
        probe = _make_single_mode_probe()

        array = generate_incoherent_probe_modes(probe, 3, strategy=strategy).get_array()
        powers = numpy.array([intensity(mode).sum() for mode in array])

        assert powers[0] == pytest.approx(intensity(probe.get_array()).sum(), rel=1e-9)
        numpy.testing.assert_allclose(powers[1:], 0.0, atol=1e-12)

    @pytest.mark.parametrize(
        'override', [{'decay_ratio': 0.0}, {'decay_ratio': -1.0}, {'damping_width': 0.0}]
    )
    def test_rejects_invalid_arguments(self, override: dict) -> None:
        with pytest.raises(ValueError):
            ProbeMomentPolynomialStrategy(**override)

    def test_rejects_a_probe_with_no_transverse_extent(self) -> None:
        pixel_geometry = PixelGeometry(width_m=1e-8, height_m=1e-8)
        spike = numpy.zeros((1, 16, 16), dtype=complex)
        spike[0, 8, 8] = 1.0

        with pytest.raises(ValueError, match='no transverse extent'):
            generate_incoherent_probe_modes(Probe(array=spike, pixel_geometry=pixel_geometry), 3)


class TestProbeDerivativeStrategy:
    def _gaussian_probe(self, num_px: int = 64) -> tuple[Probe, numpy.ndarray, numpy.ndarray]:
        pixel_geometry = PixelGeometry(width_m=1e-8, height_m=1e-8)
        coordinate = numpy.arange(num_px) - num_px // 2
        y, x = numpy.meshgrid(coordinate, coordinate, indexing='ij')
        gaussian = numpy.exp(-(x**2 + y**2) / (2 * 4.0**2)).astype(complex)
        return Probe(array=gaussian, pixel_geometry=pixel_geometry), x, y

    @staticmethod
    def _overlap(a: numpy.ndarray, b: numpy.ndarray) -> float:
        a = a.ravel() / numpy.linalg.norm(a)
        b = b.ravel() / numpy.linalg.norm(b)
        return float(abs(numpy.vdot(a, b)))

    def test_first_fill_modes_are_the_gradient(self) -> None:
        """A Gaussian's derivatives are x*G and y*G, in that graded order."""
        probe, x, y = self._gaussian_probe()
        gaussian = probe.get_array()[0]

        fill = ProbeDerivativeStrategy().build_fill_imodes(probe, 1, 2)

        assert self._overlap(fill[0], x * gaussian) == pytest.approx(1.0, abs=1e-9)
        assert self._overlap(fill[1], y * gaussian) == pytest.approx(1.0, abs=1e-9)

    def test_second_order_mode_is_the_mixed_derivative(self) -> None:
        probe, x, y = self._gaussian_probe()
        gaussian = probe.get_array()[0]

        fill = ProbeDerivativeStrategy().build_fill_imodes(probe, 1, 4)

        # Orders run (1,0), (0,1), (2,0), (1,1): the fourth is d2/dxdy, i.e. x*y*G.
        assert self._overlap(fill[3], x * y * gaussian) == pytest.approx(1.0, abs=1e-9)

    def test_a_real_probe_has_derivatives_of_uniform_phase(self) -> None:
        """Each derivative of a real field is real up to a global phase (a power of i).

        The unpaired Nyquist bin is dropped for odd orders; kept, it would give the mode a
        component of a different phase, i.e. a genuinely complex field.
        """
        probe, _, _ = self._gaussian_probe()

        fill = ProbeDerivativeStrategy().build_fill_imodes(probe, 1, 5)

        for mode in fill:
            peak = mode.ravel()[numpy.argmax(numpy.abs(mode))]
            numpy.testing.assert_allclose(
                (mode * numpy.conj(peak) / abs(peak)).imag, 0.0, atol=1e-12 * abs(peak)
            )

    def test_decay_settings_set_the_weights(self) -> None:
        strategy = ProbeDerivativeStrategy(
            decay_type=ProbeModeDecayType.EXPONENTIAL, decay_ratio=0.5
        )
        numpy.testing.assert_allclose(
            strategy.get_imode_weights(4), [1.0, 0.5, 0.25, 0.125], rtol=1e-12
        )

    @pytest.mark.parametrize('override', [{'decay_ratio': 0.0}, {'decay_ratio': -1.0}])
    def test_rejects_invalid_arguments(self, override: dict) -> None:
        with pytest.raises(ValueError):
            ProbeDerivativeStrategy(**override)


class TestGramSchmidt:
    @pytest.mark.parametrize('scale', [1e-170, 1e-160, 1.0, 1e160, 1e170])
    def test_survives_rows_far_from_unit_scale(self, scale: float) -> None:
        """numpy.linalg.norm sums squares unguarded, so an unscaled row set silently fails.

        Below about 1e-170 and above about 1e160 both norms collapse to zero or infinity
        and every row is misread as linearly dependent; the degradation starts earlier
        still, reaching 8.85e-06 orthogonality error at 1e-160.
        """
        rng = numpy.random.default_rng(0)
        # astype: numpy's stubs lose complexity through `complex_array * scalar`.
        rows = ((rng.normal(size=(5, 200)) + 1j * rng.normal(size=(5, 200))) * scale).astype(
            complex
        )

        result = _gram_schmidt(rows, dependence_floor=1e-8)
        norms = numpy.linalg.norm(result, axis=1)

        assert numpy.count_nonzero(norms) == 5
        overlap = numpy.abs(result @ result.conj().T)
        assert numpy.abs(overlap - numpy.eye(5)).max() < 1e-12

    def test_orthogonalizes_single_precision_input_at_double_precision(self) -> None:
        rng = numpy.random.default_rng(0)
        rows = (rng.normal(size=(5, 200)) + 1j * rng.normal(size=(5, 200))).astype(numpy.complex64)

        result = _gram_schmidt(rows, dependence_floor=1e-8)
        overlap = numpy.abs(result @ result.conj().T)

        assert result.dtype == numpy.complex128
        assert numpy.abs(overlap - numpy.eye(5)).max() < 1e-12

    def test_drops_a_dependent_row_rather_than_normalizing_roundoff(self) -> None:
        rng = numpy.random.default_rng(0)
        rows = rng.normal(size=(4, 200)) + 1j * rng.normal(size=(4, 200))
        rows[3] = rows[0] + 2 * rows[1]

        result = _gram_schmidt(rows, dependence_floor=1e-8)

        assert numpy.linalg.norm(result[3]) == 0.0
        assert numpy.count_nonzero(numpy.linalg.norm(result, axis=1)) == 3


def _axis_test_geometry(size_px: int) -> ProbeGeometry:
    return ProbeGeometry(
        width_px=size_px, height_px=size_px, pixel_width_m=1.0e-8, pixel_height_m=1.0e-8
    )


_SYMMETRIC_GENERATORS: dict[str, Any] = {
    'disk': lambda g: generate_disk_probe(g, radius_m=3.0e-8),
    'rectangular': lambda g: generate_rectangular_probe(g, width_m=5.0e-8, height_m=3.0e-8),
    'super_gaussian': lambda g: generate_super_gaussian_probe(
        g, annular_radius_m=0.0, fwhm_m=4.0e-8, order_parameter=2.0
    ),
    'zernike': lambda g: generate_zernike_probe(g, [ZernikeMode(1.0, 0, 0)], radius_m=4.0e-8),
    'hermite_gauss': lambda g: generate_hermite_gauss_probe(
        g,
        [HermiteMode(1.0, 0, 0)],
        beam_waist_x_m=3.0e-8,
        beam_waist_y_m=3.0e-8,
        photon_wavelength_m=_HG_WAVELENGTH_M,
    ),
}


@pytest.mark.parametrize('size_px', [16, 17])
@pytest.mark.parametrize('name', list(_SYMMETRIC_GENERATORS))
def test_every_generated_probe_is_centered_on_the_beam_axis(name: str, size_px: int) -> None:
    """Pixel N // 2, the FFT origin, on even and odd grids alike.

    An even grid holds one more pixel before the axis than after it, so the tail a
    Gaussian truncates there pulls its centroid by about 1e-6 px; a compact aperture
    fits inside and is exact.
    """
    probe = _SYMMETRIC_GENERATORS[name](_axis_test_geometry(size_px))

    moments = compute_intensity_moments(numpy.abs(probe.get_array()[0]) ** 2)

    assert float(moments.centroid_x_px) == pytest.approx(0.0, abs=1e-5)
    assert float(moments.centroid_y_px) == pytest.approx(0.0, abs=1e-5)


@pytest.mark.parametrize('size_px', [16, 17])
def test_a_zernike_piston_fills_the_disk_through_the_beam_axis(size_px: int) -> None:
    """Pixel N // 2 sits at radius zero, the centre of the disk, not outside it."""
    probe = generate_zernike_probe(
        _axis_test_geometry(size_px), [ZernikeMode(1.0, 0, 0)], radius_m=4.0e-8
    )
    centre = size_px // 2

    window = probe.get_array()[0, centre - 2 : centre + 3, centre - 2 : centre + 3]

    numpy.testing.assert_array_equal(window, numpy.ones((5, 5)))


def test_the_zone_plate_focus_is_on_the_beam_axis() -> None:
    """The focal peak, which side lobes reaching the window's edge cannot move."""
    probe = generate_fresnel_zone_plate_probe(
        _fzp_probe_geometry(),
        _FZP_ZONE_PLATE,
        photon_wavelength_m=_FZP_WAVELENGTH_M,
        defocus_distance_m=0.0,
    )
    intensity = numpy.abs(probe.get_array()[0]) ** 2

    peak = numpy.unravel_index(numpy.argmax(intensity), intensity.shape)

    assert peak == (_FZP_NUM_PX // 2, _FZP_NUM_PX // 2)
