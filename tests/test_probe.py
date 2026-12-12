"""Unit tests for ptychodus.api.probe."""

import numpy
import numpy.testing
import pytest

from ptychodus.api.geometry import ImageExtent, PixelGeometry
from ptychodus.api.probe import (
    OPRWeightPolicy,
    PatchBounds,
    Probe,
    ProbeGeometry,
    ProbeEnsemble,
    compute_opr_mode_series,
    conform_opr_weights,
    compute_probe_mode_spectrum,
    fit_probe_ensemble,
    orthogonalize_probe_modes,
    resample_probe_ensemble,
    shift_probe,
)
from ptychodus.api.probe_metrics import (
    FocusPolarity,
    ProbeFocusCurves,
    ProbeFocusMetric,
    ProbeSizeMetrics,
    compute_amplitude_deviation,
    compute_phase_deviation_rad,
    compute_probe_focus_curves,
    compute_rms_contrast,
    compute_shannon_entropy,
    estimate_focal_plane,
    estimate_probe_entropy,
    estimate_probe_size,
)
from ptychodus.api.propagate import ExitWavePropagation, PropagatedWavefield
from ptychodus.api.constants import PI, TWO_PI_J


PIXEL_M = 1e-9  # 1 nm per pixel — keeps lengths interpretable as "px == nm"
PIXEL_GEOMETRY = PixelGeometry(width_m=PIXEL_M, height_m=PIXEL_M)


def _gaussian_2d(
    height: int,
    width: int,
    sigma_major_px: float,
    sigma_minor_px: float,
    tilt_rad: float,
) -> numpy.ndarray:
    """Construct a tilted anisotropic 2D Gaussian intensity on a centered grid."""
    y_idx, x_idx = numpy.mgrid[:height, :width]
    dx = x_idx - (width - 1) / 2.0
    dy = y_idx - (height - 1) / 2.0
    cos_t = numpy.cos(tilt_rad)
    sin_t = numpy.sin(tilt_rad)
    dx_p = cos_t * dx + sin_t * dy  # along the requested major axis
    dy_p = -sin_t * dx + cos_t * dy  # along the requested minor axis
    return numpy.exp(-0.5 * ((dx_p / sigma_major_px) ** 2 + (dy_p / sigma_minor_px) ** 2))


class TestEstimateProbeSize:
    def test_isotropic_gaussian_recovers_2sigma_fwhm_and_encircled_diameter(self) -> None:
        """For a known Gaussian, all three widths should match analytic values."""
        sigma_px = 10.0
        intensity = _gaussian_2d(128, 128, sigma_px, sigma_px, tilt_rad=0.0)

        metrics = estimate_probe_size(intensity, PIXEL_GEOMETRY)

        expected_2sigma = 2.0 * sigma_px * PIXEL_M
        expected_fwhm = 2.0 * numpy.sqrt(2.0 * numpy.log(2.0)) * sigma_px * PIXEL_M
        # 2D Gaussian encircled-energy radius at fraction f: r = sigma * sqrt(-2 ln(1 - f))
        expected_encircled = 2.0 * sigma_px * numpy.sqrt(-2.0 * numpy.log(0.2)) * PIXEL_M

        # The second moments are good to 7e-5.
        numpy.testing.assert_allclose(metrics.rms_major_axis_length_m, expected_2sigma, rtol=2e-4)
        numpy.testing.assert_allclose(metrics.rms_minor_axis_length_m, expected_2sigma, rtol=2e-4)
        # The FWHM and the encircled diameter are read off the sampled profile, 0.6 % and 0.5 %
        # long at a 10 px sigma: twice that.
        numpy.testing.assert_allclose(metrics.fwhm_major_axis_length_m, expected_fwhm, rtol=0.02)
        numpy.testing.assert_allclose(metrics.fwhm_minor_axis_length_m, expected_fwhm, rtol=0.02)
        numpy.testing.assert_allclose(
            metrics.encircled_energy_diameter_m, expected_encircled, rtol=0.02
        )

    def test_rms_and_fwhm_share_full_width_scale(self) -> None:
        """Now that RMS is reported as the full 2-sigma width, the FWHM / RMS ratio
        for a Gaussian should be sqrt(2 ln 2) ~ 1.1774 — *not* 2*sqrt(2 ln 2) ~ 2.355.
        """
        intensity = _gaussian_2d(128, 128, sigma_major_px=10.0, sigma_minor_px=10.0, tilt_rad=0.0)
        metrics = estimate_probe_size(intensity, PIXEL_GEOMETRY)

        ratio = metrics.fwhm_major_axis_length_m / metrics.rms_major_axis_length_m
        # Carries the FWHM's 0.6 % sampling error.
        numpy.testing.assert_allclose(ratio, numpy.sqrt(2.0 * numpy.log(2.0)), rtol=0.02)

    def test_anisotropic_tilted_gaussian_round_trip(self) -> None:
        """Major/minor axis lengths, ordering, and tilt should all round-trip."""
        sigma_major_px = 12.0
        sigma_minor_px = 6.0
        tilt = PI / 6.0  # 30 deg, comfortably inside [-pi/2, pi/2)
        intensity = _gaussian_2d(128, 128, sigma_major_px, sigma_minor_px, tilt)

        metrics = estimate_probe_size(intensity, PIXEL_GEOMETRY)

        assert metrics.rms_major_axis_length_m > metrics.rms_minor_axis_length_m
        assert metrics.fwhm_major_axis_length_m > metrics.fwhm_minor_axis_length_m

        # The 6 px minor axis is sampled more coarsely than the 12 px major one: 7e-4 against
        # 5e-5 from the continuous Gaussian.
        numpy.testing.assert_allclose(
            metrics.rms_major_axis_length_m, 2.0 * sigma_major_px * PIXEL_M, rtol=2e-4
        )
        numpy.testing.assert_allclose(
            metrics.rms_minor_axis_length_m, 2.0 * sigma_minor_px * PIXEL_M, rtol=2e-3
        )

        numpy.testing.assert_allclose(metrics.major_axis_tilt_rad, tilt, atol=1.0e-4)
        # Minor axis is perpendicular to major: |sin(major - minor)| ~ 1.
        delta = metrics.major_axis_tilt_rad - metrics.minor_axis_tilt_rad
        numpy.testing.assert_allclose(abs(numpy.sin(delta)), 1.0, atol=0.02)

    def test_uniform_disk_recovers_radius_and_encircled_diameter(self) -> None:
        """For a uniform disk of radius R: sigma = R/2 (so 2-sigma = R),
        the 1D projection is a semicircle profile with FWHM = R*sqrt(3),
        and the 80%-encircled diameter is 2 R sqrt(0.8).
        """
        radius_px = 20.0
        size = 128
        y_idx, x_idx = numpy.mgrid[:size, :size]
        r_px = numpy.hypot(x_idx - (size - 1) / 2.0, y_idx - (size - 1) / 2.0)
        disk = (r_px <= radius_px).astype(numpy.float64)

        metrics = estimate_probe_size(disk, PIXEL_GEOMETRY)

        expected_2sigma = radius_px * PIXEL_M
        expected_fwhm = radius_px * numpy.sqrt(3.0) * PIXEL_M
        expected_encircled = 2.0 * radius_px * numpy.sqrt(0.8) * PIXEL_M

        # A pixelated disk of 20 px radius: its second moments are 0.29 % and its FWHM and
        # encircled diameter 0.25 % from the continuous disk's.
        numpy.testing.assert_allclose(metrics.rms_major_axis_length_m, expected_2sigma, rtol=0.01)
        numpy.testing.assert_allclose(metrics.rms_minor_axis_length_m, expected_2sigma, rtol=0.01)
        numpy.testing.assert_allclose(metrics.fwhm_major_axis_length_m, expected_fwhm, rtol=5e-3)
        numpy.testing.assert_allclose(metrics.fwhm_minor_axis_length_m, expected_fwhm, rtol=5e-3)
        numpy.testing.assert_allclose(
            metrics.encircled_energy_diameter_m, expected_encircled, rtol=5e-3
        )

    def test_uniform_disk_rms_to_fwhm_ratio(self) -> None:
        """For a uniform disk: RMS = R and FWHM = R*sqrt(3), so RMS/FWHM = 1/sqrt(3).
        Contrast with the Gaussian ratio of sqrt(2 ln 2) ~ 1.1774 — the shape of
        the intensity distribution materially changes the RMS-vs-FWHM relationship.
        """
        radius_px = 20.0
        size = 128
        y_idx, x_idx = numpy.mgrid[:size, :size]
        r_px = numpy.hypot(x_idx - (size - 1) / 2.0, y_idx - (size - 1) / 2.0)
        disk = (r_px <= radius_px).astype(numpy.float64)

        metrics = estimate_probe_size(disk, PIXEL_GEOMETRY)

        ratio = metrics.rms_major_axis_length_m / metrics.fwhm_major_axis_length_m
        # The pixelated disk's ratio is 4.2e-4 from the continuous one; twice that.
        numpy.testing.assert_allclose(ratio, 1.0 / numpy.sqrt(3.0), rtol=1.0e-3)

    def test_elliptical_disk_round_trip(self) -> None:
        """For an axis-aligned uniform ellipse with semi-axes a >= b: the variance
        along each principal axis is (semi-axis)^2 / 4, so the reported 2-sigma
        length equals the semi-axis length.
        """
        a_px = 30.0  # semi-major along x
        b_px = 15.0  # semi-minor along y
        size = 192
        y_idx, x_idx = numpy.mgrid[:size, :size]
        dx = x_idx - (size - 1) / 2.0
        dy = y_idx - (size - 1) / 2.0
        ellipse = ((dx / a_px) ** 2 + (dy / b_px) ** 2 <= 1.0).astype(numpy.float64)

        metrics = estimate_probe_size(ellipse, PIXEL_GEOMETRY)

        assert metrics.rms_major_axis_length_m > metrics.rms_minor_axis_length_m
        # Pixelated: 0.17 % and 0.26 % from the continuous ellipse's.
        numpy.testing.assert_allclose(metrics.rms_major_axis_length_m, a_px * PIXEL_M, rtol=5e-3)
        numpy.testing.assert_allclose(metrics.rms_minor_axis_length_m, b_px * PIXEL_M, rtol=0.01)
        # An axis-aligned ellipse is symmetric, so its tilt is zero up to roundoff.
        numpy.testing.assert_allclose(metrics.major_axis_tilt_rad, 0.0, atol=1.0e-9)

    @pytest.mark.parametrize('peak', [300.0, 2000.0])
    def test_noisy_gaussian_over_a_pedestal_keeps_its_widths(self, peak: float) -> None:
        """Pixels above the noise floor keep their full height above the background, so
        the half maximum is that of the measured profile at any signal level, and the
        second moments lose only the wings that sink into the noise.

        One Poisson draw at a peak of 300 spreads the FWHM by 1.2 %, comparable to the 4.9 %
        a pedestal left in would add, so the widths are averaged over eight draws: the mean
        spreads 0.3 % about a 0.3 % low bias, and 2 % separates the two.
        """
        sigma_px = 10.0
        expected = _gaussian_2d(128, 128, sigma_px, sigma_px, tilt_rad=0.0)
        fwhm_m: list[float] = []
        rms_minor_m: list[float] = []
        rms_major_m: list[float] = []

        for seed in range(8):
            rng = numpy.random.default_rng(seed)
            intensity = rng.poisson(peak * expected + 20.0).astype(numpy.float64)
            metrics = estimate_probe_size(intensity, PIXEL_GEOMETRY)
            fwhm_m += [metrics.fwhm_major_axis_length_m, metrics.fwhm_minor_axis_length_m]
            rms_minor_m.append(metrics.rms_minor_axis_length_m)
            rms_major_m.append(metrics.rms_major_axis_length_m)

        expected_fwhm = 2.0 * numpy.sqrt(2.0 * numpy.log(2.0)) * sigma_px * PIXEL_M
        assert numpy.mean(fwhm_m) == pytest.approx(expected_fwhm, rel=0.02)
        assert 0.93 * 2.0 * sigma_px * PIXEL_M < numpy.mean(rms_minor_m)
        assert numpy.mean(rms_major_m) < 1.01 * 2.0 * sigma_px * PIXEL_M

    def test_zero_signal_returns_all_zeros(self) -> None:
        """When the cleaned image has no power, all metrics fall through to 0.0."""
        metrics = estimate_probe_size(numpy.zeros((64, 64)), PIXEL_GEOMETRY)

        assert metrics == ProbeSizeMetrics(
            major_axis_tilt_rad=0.0,
            minor_axis_tilt_rad=0.0,
            fwhm_major_axis_length_m=0.0,
            fwhm_minor_axis_length_m=0.0,
            rms_major_axis_length_m=0.0,
            rms_minor_axis_length_m=0.0,
            encircled_energy_diameter_m=0.0,
        )

    def test_rejects_non_2d_input(self) -> None:
        with pytest.raises(ValueError, match='2-dimensional'):
            estimate_probe_size(numpy.zeros((4, 8, 8)), PIXEL_GEOMETRY)

    @pytest.mark.parametrize('bad_fraction', [0.0, -0.1, 1.1, 2.0])
    def test_rejects_invalid_energy_fraction(self, bad_fraction: float) -> None:
        with pytest.raises(ValueError, match='energy_fraction'):
            estimate_probe_size(numpy.ones((16, 16)), PIXEL_GEOMETRY, energy_fraction=bad_fraction)

    def test_rejects_negative_mad_threshold(self) -> None:
        with pytest.raises(ValueError, match='mad_threshold'):
            estimate_probe_size(numpy.ones((16, 16)), PIXEL_GEOMETRY, mad_threshold=-1.0)


class TestComputeShannonEntropy:
    def test_uniform_distribution_has_max_normalized_entropy(self) -> None:
        numpy.testing.assert_allclose(compute_shannon_entropy(numpy.ones((16, 16))), 1.0)

    def test_one_hot_distribution_has_zero_entropy(self) -> None:
        values = numpy.zeros((16, 16))
        values[3, 5] = 1.0
        assert compute_shannon_entropy(values) == 0.0

    def test_empty_mass_returns_zero(self) -> None:
        assert compute_shannon_entropy(numpy.zeros((8, 8))) == 0.0

    def test_negative_values_are_clipped(self) -> None:
        # After clipping, one positive element remains -> zero entropy.
        values = numpy.full((4, 4), -1.0)
        values[0, 0] = 2.0
        assert compute_shannon_entropy(values) == 0.0

    def test_concentrated_has_lower_entropy_than_broad(self) -> None:
        narrow = _gaussian_2d(128, 128, 4.0, 4.0, tilt_rad=0.0)
        broad = _gaussian_2d(128, 128, 32.0, 32.0, tilt_rad=0.0)
        assert compute_shannon_entropy(narrow) < compute_shannon_entropy(broad)

    def test_raw_entropy_of_uniform_equals_log2_n(self) -> None:
        values = numpy.ones((8, 8))
        numpy.testing.assert_allclose(
            compute_shannon_entropy(values, normalize=False), numpy.log2(values.size)
        )


class TestEstimateProbeEntropy:
    def _gaussian_probe(self, sigma_px: float) -> Probe:
        amplitude = numpy.sqrt(_gaussian_2d(128, 128, sigma_px, sigma_px, tilt_rad=0.0))
        return Probe(amplitude.astype(numpy.complex128), PIXEL_GEOMETRY)

    def test_metrics_are_normalized_to_unit_interval(self) -> None:
        metrics = estimate_probe_entropy(self._gaussian_probe(16.0))
        assert 0.0 <= metrics.real_space_intensity_entropy <= 1.0
        assert 0.0 <= metrics.spectral_entropy <= 1.0

    def test_fourier_duality_direction(self) -> None:
        """A tightly focused probe is concentrated in real space (low real-space
        entropy) but spread in frequency (high spectral entropy); a broad probe
        is the reverse."""
        narrow = estimate_probe_entropy(self._gaussian_probe(4.0))
        broad = estimate_probe_entropy(self._gaussian_probe(32.0))

        assert narrow.real_space_intensity_entropy < broad.real_space_intensity_entropy
        assert narrow.spectral_entropy > broad.spectral_entropy


def _from_detector(
    detector: PixelGeometry,
    extent: ImageExtent,
    exit_wave_propagation: ExitWavePropagation,
    *,
    wavelength_m: float = 1.0e-10,
    detector_distance_m: float = 1.0,
    magnification: float = 1.0,
    binning_factor: int = 1,
) -> ProbeGeometry:
    return ProbeGeometry.from_detector(
        detector,
        extent,
        exit_wave_propagation=exit_wave_propagation,
        wavelength_m=wavelength_m,
        detector_distance_m=detector_distance_m,
        magnification=magnification,
        binning_factor=binning_factor,
    )


class TestProbeGeometryFromDetector:
    """Fraunhofer and the Fresnel transform sample dx_sample = lambda |z_d| / (N dx_detector);
    the angular spectrum projects dx_sample = dx_detector / M, which at M = 1 is the
    identity -- the case the Fourier relation cannot express."""

    def test_fraunhofer_pixel_size_for_square_setup(self) -> None:
        detector = PixelGeometry(width_m=75e-6, height_m=75e-6)
        wavelength_m = 1.55e-10
        distance_m = 0.1

        geometry = _from_detector(
            detector,
            ImageExtent(width_px=256, height_px=256),
            ExitWavePropagation.FRAUNHOFER,
            wavelength_m=wavelength_m,
            detector_distance_m=distance_m,
        )

        expected_pixel_m = wavelength_m * distance_m / (256 * 75e-6)
        assert geometry.width_px == 256
        assert geometry.height_px == 256
        numpy.testing.assert_allclose(geometry.pixel_width_m, expected_pixel_m, rtol=1.0e-12)
        numpy.testing.assert_allclose(geometry.pixel_height_m, expected_pixel_m, rtol=1.0e-12)

    def test_fraunhofer_maps_each_axis_independently_for_non_square(self) -> None:
        detector = PixelGeometry(width_m=50e-6, height_m=100e-6)
        wavelength_m = 1.0e-10
        distance_m = 2.0

        geometry = _from_detector(
            detector,
            ImageExtent(width_px=256, height_px=128),
            ExitWavePropagation.FRAUNHOFER,
            wavelength_m=wavelength_m,
            detector_distance_m=distance_m,
        )

        assert geometry.height_px == 128
        assert geometry.width_px == 256
        numpy.testing.assert_allclose(
            geometry.pixel_width_m, wavelength_m * distance_m / (256 * 50e-6), rtol=1.0e-12
        )
        numpy.testing.assert_allclose(
            geometry.pixel_height_m, wavelength_m * distance_m / (128 * 100e-6), rtol=1.0e-12
        )

    def test_fraunhofer_negative_distance_uses_magnitude(self) -> None:
        detector = PixelGeometry(width_m=75e-6, height_m=75e-6)
        extent = ImageExtent(width_px=256, height_px=256)

        forward, backward = (
            _from_detector(
                detector,
                extent,
                ExitWavePropagation.FRAUNHOFER,
                wavelength_m=1.55e-10,
                detector_distance_m=distance_m,
            )
            for distance_m in (0.1, -0.1)
        )

        assert forward == backward

    def test_fresnel_transform_shares_the_fraunhofer_geometry_whatever_the_magnification(
        self,
    ) -> None:
        detector = PixelGeometry(width_m=75e-6, height_m=50e-6)
        extent = ImageExtent(width_px=256, height_px=192)

        fraunhofer = _from_detector(detector, extent, ExitWavePropagation.FRAUNHOFER)
        fresnel = _from_detector(
            detector, extent, ExitWavePropagation.FRESNEL_TRANSFORM, magnification=200.0
        )

        assert fresnel == fraunhofer

    def test_angular_spectrum_pixel_size_for_square_setup(self) -> None:
        detector = PixelGeometry(width_m=75e-6, height_m=75e-6)

        geometry = _from_detector(
            detector,
            ImageExtent(width_px=256, height_px=256),
            ExitWavePropagation.ANGULAR_SPECTRUM,
            magnification=200.0,
        )

        assert geometry.width_px == 256
        assert geometry.height_px == 256
        numpy.testing.assert_allclose(geometry.pixel_width_m, 75e-6 / 200.0, rtol=1.0e-12)
        numpy.testing.assert_allclose(geometry.pixel_height_m, 75e-6 / 200.0, rtol=1.0e-12)

    def test_angular_spectrum_maps_each_axis_independently_for_non_square(self) -> None:
        detector = PixelGeometry(width_m=50e-6, height_m=100e-6)

        geometry = _from_detector(
            detector,
            ImageExtent(width_px=256, height_px=128),
            ExitWavePropagation.ANGULAR_SPECTRUM,
            magnification=4.0,
        )

        assert geometry.width_px == 256
        assert geometry.height_px == 128
        numpy.testing.assert_allclose(geometry.pixel_width_m, 50e-6 / 4.0, rtol=1.0e-12)
        numpy.testing.assert_allclose(geometry.pixel_height_m, 100e-6 / 4.0, rtol=1.0e-12)

    def test_angular_spectrum_at_unity_magnification_returns_the_detector_pitch(self) -> None:
        """Parallel-beam near field: the object grid is the detector grid."""
        detector = PixelGeometry(width_m=75e-6, height_m=50e-6)

        geometry = _from_detector(
            detector, ImageExtent(width_px=64, height_px=64), ExitWavePropagation.ANGULAR_SPECTRUM
        )

        numpy.testing.assert_allclose(geometry.pixel_width_m, detector.width_m, rtol=1.0e-12)
        numpy.testing.assert_allclose(geometry.pixel_height_m, detector.height_m, rtol=1.0e-12)

    @pytest.mark.parametrize(
        ('exit_wave_propagation', 'pitch_divisor'),
        [
            (ExitWavePropagation.FRAUNHOFER, 1),
            (ExitWavePropagation.FRESNEL_TRANSFORM, 1),
            (ExitWavePropagation.ANGULAR_SPECTRUM, 2),
        ],
    )
    def test_binning_simulates_the_detector_at_twice_the_pixels(
        self, exit_wave_propagation: ExitWavePropagation, pitch_divisor: int
    ) -> None:
        """The wave grid is U times the detector; Fraunhofer and the Fresnel transform keep
        the pitch and widen the window, the angular spectrum keeps the window."""
        detector = PixelGeometry(width_m=75e-6, height_m=50e-6)
        extent = ImageExtent(width_px=64, height_px=32)

        unbinned, binned = (
            _from_detector(
                detector, extent, exit_wave_propagation, magnification=4.0, binning_factor=factor
            )
            for factor in (1, 2)
        )

        assert (binned.width_px, binned.height_px) == (128, 64)
        assert binned.pixel_width_m == pytest.approx(unbinned.pixel_width_m / pitch_divisor)
        assert binned.pixel_height_m == pytest.approx(unbinned.pixel_height_m / pitch_divisor)


class TestProbeGeometryStr:
    def test_square_pixels_collapse_to_single_value(self) -> None:
        geometry = ProbeGeometry(
            width_px=256, height_px=256, pixel_width_m=8.06e-9, pixel_height_m=8.06e-9
        )
        rendered = str(geometry)
        assert rendered.startswith('256 x 256 px @ ')
        # Single "x" between px count and pitch means no second axis rendered.
        assert rendered.count(' x ') == 1
        assert '/px' in rendered

    def test_non_square_pixels_render_both_axes(self) -> None:
        geometry = ProbeGeometry(
            width_px=128, height_px=256, pixel_width_m=8.06e-9, pixel_height_m=4.03e-9
        )
        rendered = str(geometry)
        assert rendered.startswith('128 x 256 px @ ')
        # Two "x" separators: one for the pixel count, one for the pitch axes.
        assert rendered.count(' x ') == 2
        assert '/px' in rendered


class TestProbeGeometryResolvePatchBounds:
    """The beam axis, pixel ``N // 2``, lands on the object-pixel center."""

    def test_even_extent_integer_center_yields_zero_offset(self) -> None:
        geometry = ProbeGeometry(
            width_px=4, height_px=4, pixel_width_m=PIXEL_M, pixel_height_m=PIXEL_M
        )

        bounds = geometry.resolve_patch_bounds(cx=10.0, cy=10.0)

        assert bounds == PatchBounds(
            x_slice=slice(8, 12),
            y_slice=slice(8, 12),
            dx=0.0,
            dy=0.0,
        )

    def test_even_extent_half_pixel_center_yields_half_pixel_offset(self) -> None:
        geometry = ProbeGeometry(
            width_px=4, height_px=4, pixel_width_m=PIXEL_M, pixel_height_m=PIXEL_M
        )

        bounds = geometry.resolve_patch_bounds(cx=10.5, cy=10.5)

        assert bounds.x_slice == slice(8, 12)
        assert bounds.y_slice == slice(8, 12)
        numpy.testing.assert_allclose(bounds.dx, 0.5, rtol=1.0e-12)
        numpy.testing.assert_allclose(bounds.dy, 0.5, rtol=1.0e-12)

    def test_odd_extent_integer_center_yields_zero_offset(self) -> None:
        geometry = ProbeGeometry(
            width_px=5, height_px=5, pixel_width_m=PIXEL_M, pixel_height_m=PIXEL_M
        )

        bounds = geometry.resolve_patch_bounds(cx=10.0, cy=10.0)

        assert bounds == PatchBounds(
            x_slice=slice(8, 13),
            y_slice=slice(8, 13),
            dx=0.0,
            dy=0.0,
        )

    def test_the_axis_pixel_lands_on_the_center(self) -> None:
        for width_px in (4, 5):
            geometry = ProbeGeometry(
                width_px=width_px, height_px=4, pixel_width_m=PIXEL_M, pixel_height_m=PIXEL_M
            )

            bounds = geometry.resolve_patch_bounds(cx=10.25, cy=7.0)

            assert bounds.x_slice.start + width_px // 2 + bounds.dx == pytest.approx(10.25)
            assert bounds.y_slice.start + 2 + bounds.dy == pytest.approx(7.0)

    def test_negative_center_floors(self) -> None:
        geometry = ProbeGeometry(
            width_px=3, height_px=5, pixel_width_m=PIXEL_M, pixel_height_m=2 * PIXEL_M
        )

        bounds = geometry.resolve_patch_bounds(cx=-0.4, cy=-1.6)

        # floor(-0.4 - 1) == -2 and floor(-1.6 - 2) == -4, with residuals in [0, 1).
        assert bounds.x_slice == slice(-2, 1)
        assert bounds.y_slice == slice(-4, 1)
        numpy.testing.assert_allclose(bounds.dx, 0.6, atol=1.0e-12)
        numpy.testing.assert_allclose(bounds.dy, 0.4, atol=1.0e-12)

    @pytest.mark.parametrize('cx', [10.0 - 1.0e-12, 10.0 + 1.0e-12])
    def test_round_off_near_a_whole_pixel_snaps_to_it(self, cx: float) -> None:
        geometry = ProbeGeometry(
            width_px=4, height_px=4, pixel_width_m=PIXEL_M, pixel_height_m=PIXEL_M
        )

        bounds = geometry.resolve_patch_bounds(cx=cx, cy=10.0)

        assert bounds.x_slice == slice(8, 12)
        assert bounds.dx == 0.0


class TestProbeGeometryAxis:
    """The beam axis is the FFT bin origin, N // 2, on even and odd grids."""

    @pytest.mark.parametrize(('size', 'offset'), [(4, 0.5), (5, 0.0), (64, 0.5), (65, 0.0)])
    def test_the_axis_offset_from_the_midpoint(self, size: int, offset: float) -> None:
        geometry = ProbeGeometry(
            width_px=size, height_px=size, pixel_width_m=PIXEL_M, pixel_height_m=PIXEL_M
        )

        assert geometry.axis_offset_x_px == offset
        assert geometry.axis_offset_y_px == offset

    @pytest.mark.parametrize('size', [4, 5])
    def test_the_coordinates_are_zero_on_the_axis(self, size: int) -> None:
        geometry = ProbeGeometry(
            width_px=size, height_px=size, pixel_width_m=PIXEL_M, pixel_height_m=PIXEL_M
        )
        coords = geometry.get_transverse_coordinates()

        assert coords.x_m[size // 2, size // 2] == 0.0
        assert coords.y_m[size // 2, size // 2] == 0.0


class TestProbeEnsembleFromProbe:
    def test_wraps_probe_as_length_1_sequence_with_matching_array_and_geometry(self) -> None:
        rng = numpy.random.default_rng(0)
        pixel_geometry = PixelGeometry(width_m=1e-9, height_m=2e-9)
        array = (rng.standard_normal((3, 8, 8)) + 1j * rng.standard_normal((3, 8, 8))).astype(
            numpy.complex128
        )
        probe = Probe(array=array, pixel_geometry=pixel_geometry)

        sequence = ProbeEnsemble.from_probe(probe)

        assert sequence.num_opr_positions is None
        assert sequence.num_coherent_modes == 1
        assert sequence.num_incoherent_modes == 3
        assert sequence.get_opr_weights_or_none() is None
        assert sequence.get_pixel_geometry() == pixel_geometry
        numpy.testing.assert_array_equal(sequence.get_mean_probe().get_array(), array)


def _gaussian_caustic_stack(
    coordinate_m: numpy.ndarray,
    waist_m: float,
    waist_coordinate_m: float,
    rayleigh_range_m: float,
    *,
    size: int = 48,
) -> numpy.ndarray:
    """Build a ``(num_steps, 1, size, size)`` stack holding a Gaussian beam.

    The width follows the caustic ``w(z) = w0 sqrt(1 + ((z - z0) / zR)^2)``, normalized
    so total power is conserved along z, and each plane carries the matching spherical
    phase ``-k r^2 / 2R(z)``. Curvature is written as ``1 / R = z / (z^2 + zR^2)``,
    which stays finite at the waist, where it vanishes and leaves a flat wavefront.

    The phase is what makes this a beam rather than a stack of blurred spots: without
    it the wavefront metrics have nothing to measure and read zero at every plane.
    """
    y_idx, x_idx = numpy.mgrid[:size, :size]
    dx = (x_idx - (size - 1) / 2.0) * PIXEL_M
    dy = (y_idx - (size - 1) / 2.0) * PIXEL_M
    r2 = numpy.square(dx) + numpy.square(dy)
    # Implied by the waist and Rayleigh range via zR = pi w0^2 / lambda.
    wavenumber = 2.0 * rayleigh_range_m / numpy.square(waist_m)

    planes = []

    for z_m in coordinate_m:
        offset_m = z_m - waist_coordinate_m
        scale = numpy.sqrt(1.0 + (offset_m / rayleigh_range_m) ** 2)
        width_m = waist_m * scale
        inverse_radius = offset_m / (numpy.square(offset_m) + numpy.square(rayleigh_range_m))
        phase = -0.5 * wavenumber * r2 * inverse_radius
        # Amplitude, not intensity: dividing by the width keeps sum(|psi|^2) constant.
        envelope = numpy.exp(-r2 / numpy.square(width_m)) / width_m
        planes.append(envelope * numpy.exp(1j * phase))

    return numpy.asarray(planes, dtype=numpy.complex128)[:, numpy.newaxis]


def _caustic_probe(
    waist_coordinate_m: float,
    *,
    num_steps: int = 21,
    begin_coordinate_m: float = -100.0 * PIXEL_M,
    end_coordinate_m: float = 100.0 * PIXEL_M,
) -> PropagatedWavefield:
    coordinate_m = numpy.linspace(begin_coordinate_m, end_coordinate_m, num_steps)
    wavefield = _gaussian_caustic_stack(
        coordinate_m,
        waist_m=8.0 * PIXEL_M,
        waist_coordinate_m=waist_coordinate_m,
        rayleigh_range_m=40.0 * PIXEL_M,
    )
    return PropagatedWavefield(
        wavefield=wavefield,
        begin_coordinate_m=begin_coordinate_m,
        end_coordinate_m=end_coordinate_m,
        pixel_geometry=PIXEL_GEOMETRY,
    )


class TestComputeRmsContrast:
    def test_constant_image_has_no_contrast(self) -> None:
        assert compute_rms_contrast(numpy.full((16, 16), 3.5)) == 0.0

    def test_two_level_image_matches_closed_form(self) -> None:
        """Half zeros and half 2a has mean a and standard deviation a, so a contrast of 1."""
        image = numpy.concatenate([numpy.zeros(128), numpy.full(128, 7.0)])

        numpy.testing.assert_allclose(compute_rms_contrast(image), 1.0, rtol=1e-12)

    def test_zero_image_returns_zero_rather_than_dividing(self) -> None:
        assert compute_rms_contrast(numpy.zeros((8, 8))) == 0.0

    def test_invariant_under_rescaling(self) -> None:
        rng = numpy.random.default_rng(3)
        image = rng.random((32, 32))

        numpy.testing.assert_allclose(
            compute_rms_contrast(image), compute_rms_contrast(1e6 * image), rtol=1e-12
        )


class TestComputeAmplitudeDeviation:
    def test_uniform_amplitude_has_no_deviation(self) -> None:
        wavefield = numpy.exp(1j * numpy.linspace(0.0, 6.0, 64)).reshape(8, 8)

        numpy.testing.assert_allclose(compute_amplitude_deviation(wavefield), 0.0, atol=1e-12)

    def test_zero_wavefield_returns_zero_rather_than_dividing(self) -> None:
        assert compute_amplitude_deviation(numpy.zeros((8, 8), dtype=numpy.complex128)) == 0.0

    def test_invariant_under_rescaling(self) -> None:
        rng = numpy.random.default_rng(4)
        wavefield = rng.random((16, 16)) + 1j * rng.random((16, 16))

        # astype: numpy's stubs lose complexity through `scalar * complex_array`.
        numpy.testing.assert_allclose(
            compute_amplitude_deviation(wavefield),
            compute_amplitude_deviation((1e6 * wavefield).astype(complex)),
            rtol=1e-12,
        )


class TestComputePhaseDeviation:
    def test_flat_wavefront_has_no_deviation(self) -> None:
        wavefield = numpy.full((16, 16), 2.0 + 0.0j)

        numpy.testing.assert_allclose(compute_phase_deviation_rad(wavefield), 0.0, atol=1e-12)

    def test_recovers_sigma_of_a_wrapped_normal_phase(self) -> None:
        """For phase ~ N(0, sigma), the resultant is exp(-sigma^2/2), so sqrt(-2 ln R)
        returns sigma itself."""
        sigma = 0.3
        rng = numpy.random.default_rng(5)
        wavefield = numpy.exp(1j * rng.normal(0.0, sigma, size=1 << 16))

        # The resultant of 65536 draws has standard error 2.4e-4, so the estimate's relative
        # standard error is 2.4e-4 / (sigma**2 R) = 2.8e-3: the bound is about four of them.
        numpy.testing.assert_allclose(compute_phase_deviation_rad(wavefield), sigma, rtol=0.011)

    def test_is_insensitive_to_the_branch_cut(self) -> None:
        """Phase tightly clustered about pi straddles the +/-pi wrap. The circular
        statistic must see a narrow distribution where a plain standard deviation of
        the angle sees a maximally wide one."""
        rng = numpy.random.default_rng(6)
        phase = PI + rng.normal(0.0, 0.05, size=(64, 64))
        wavefield = numpy.exp(1j * phase)

        deviation = compute_phase_deviation_rad(wavefield)

        # The sample deviation of 4096 draws has a relative standard error of 1/sqrt(8192).
        numpy.testing.assert_allclose(deviation, 0.05, rtol=0.05)
        assert numpy.std(numpy.angle(wavefield)) > 3.0  # what the naive approach reports

    def test_is_dominated_by_the_bright_pixels(self) -> None:
        """A bright coherent core plus a dim incoherent halo is a low-deviation
        wavefield, because the weighting is by intensity."""
        rng = numpy.random.default_rng(7)
        wavefield = 1e-3 * numpy.exp(TWO_PI_J * rng.random((32, 32)))
        wavefield[12:20, 12:20] = 1.0

        assert compute_phase_deviation_rad(wavefield) < 0.01

    def test_scattered_phase_exceeds_clustered_phase(self) -> None:
        rng = numpy.random.default_rng(8)
        scattered = numpy.exp(TWO_PI_J * rng.random((64, 64)))
        clustered = numpy.exp(1j * rng.normal(0.0, 0.1, size=(64, 64)))

        assert compute_phase_deviation_rad(scattered) > compute_phase_deviation_rad(clustered)

    def test_zero_wavefield_returns_zero(self) -> None:
        assert compute_phase_deviation_rad(numpy.zeros((8, 8), dtype=numpy.complex128)) == 0.0


class TestEstimateFocalPlane:
    def test_recovers_an_off_grid_parabola_vertex_exactly(self) -> None:
        """Three-point parabolic interpolation is exact for a parabola, so a vertex
        placed deliberately between samples comes back to machine precision."""
        coordinate_m = numpy.linspace(-10.0, 10.0, 11)  # spacing 2.0
        vertex_m = 1.3
        value = 3.0 * numpy.square(coordinate_m - vertex_m) + 0.5

        plane = estimate_focal_plane(coordinate_m, value, FocusPolarity.MINIMUM)

        assert plane.is_refined
        numpy.testing.assert_allclose(plane.coordinate_m, vertex_m, rtol=1e-12)
        numpy.testing.assert_allclose(plane.value, 0.5, rtol=1e-12)
        assert plane.step == 6  # the sample nearest 1.3

    def test_maximum_polarity_mirrors_minimum(self) -> None:
        coordinate_m = numpy.linspace(-10.0, 10.0, 11)
        vertex_m = 1.3
        value = 3.0 * numpy.square(coordinate_m - vertex_m) + 0.5

        maximum = estimate_focal_plane(coordinate_m, -value, FocusPolarity.MAXIMUM)

        assert maximum.is_refined
        numpy.testing.assert_allclose(maximum.coordinate_m, vertex_m, rtol=1e-12)

    def test_extremum_at_either_endpoint_is_not_refined(self) -> None:
        coordinate_m = numpy.linspace(0.0, 10.0, 11)

        rising = estimate_focal_plane(coordinate_m, coordinate_m, FocusPolarity.MINIMUM)
        falling = estimate_focal_plane(coordinate_m, -coordinate_m, FocusPolarity.MINIMUM)

        assert not rising.is_refined
        assert rising.step == 0
        assert not falling.is_refined
        assert falling.step == 10

    def test_flat_curve_falls_back_to_the_grid(self) -> None:
        coordinate_m = numpy.linspace(0.0, 10.0, 11)

        plane = estimate_focal_plane(coordinate_m, numpy.zeros(11), FocusPolarity.MINIMUM)

        assert not plane.is_refined

    def test_short_curves_return_the_extremal_sample(self) -> None:
        single = estimate_focal_plane(numpy.array([4.0]), numpy.array([7.0]), FocusPolarity.MINIMUM)
        pair = estimate_focal_plane(
            numpy.array([0.0, 1.0]), numpy.array([5.0, 2.0]), FocusPolarity.MINIMUM
        )

        assert not single.is_refined
        assert single.step == 0
        numpy.testing.assert_allclose(single.coordinate_m, 4.0, rtol=1e-12)
        numpy.testing.assert_allclose(single.value, 7.0, rtol=1e-12)
        assert not pair.is_refined
        assert pair.step == 1
        numpy.testing.assert_allclose(pair.coordinate_m, 1.0, rtol=1e-12)

    def test_mismatched_or_empty_inputs_raise(self) -> None:
        with pytest.raises(ValueError):
            estimate_focal_plane(numpy.zeros(4), numpy.zeros(5), FocusPolarity.MINIMUM)

        with pytest.raises(ValueError):
            estimate_focal_plane(numpy.zeros(0), numpy.zeros(0), FocusPolarity.MINIMUM)


class TestComputeProbeFocusCurves:
    def test_every_metric_locates_a_known_off_grid_waist(self) -> None:
        """All ten metrics measure the same beam, so all ten should agree on where it
        is narrowest, to within a fraction of the step size."""
        waist_m = 13.0 * PIXEL_M  # off-grid: the samples are spaced 10 nm apart
        curves = compute_probe_focus_curves(_caustic_probe(waist_m))

        for series in curves.series:
            plane = curves.get_focal_plane(series.metric)
            assert abs(plane.coordinate_m - waist_m) < 10.0 * PIXEL_M, series.metric

    def test_polarity_matches_how_each_metric_behaves_at_focus(self) -> None:
        """Widths and entropy bottom out at the waist; peak intensity and contrast top
        out there. A wrong polarity would send the search to the opposite end."""
        curves = compute_probe_focus_curves(_caustic_probe(0.0))
        focus_step = curves.series[0].value.argmin()

        for series in curves.series:
            if series.metric.polarity is FocusPolarity.MINIMUM:
                assert series.value.argmin() == focus_step, series.metric
            else:
                assert series.value.argmax() == focus_step, series.metric

    def test_series_cover_every_metric_and_span_the_requested_range(self) -> None:
        curves = compute_probe_focus_curves(_caustic_probe(0.0, num_steps=21))

        assert {series.metric for series in curves.series} == set(ProbeFocusMetric)
        assert curves.coordinate_m.shape == (21,)
        numpy.testing.assert_allclose(curves.coordinate_m[0], -100.0 * PIXEL_M)
        numpy.testing.assert_allclose(curves.coordinate_m[-1], 100.0 * PIXEL_M)

        for series in curves.series:
            assert series.value.shape == (21,), series.metric

    def test_lengths_are_reported_in_meters(self) -> None:
        """The waist amplitude is exp(-r^2/w^2) with w = 8 px at 1 nm per pixel, so the
        intensity has sigma = w/2 and the reported 2-sigma width is w itself, 8 nm --
        a value only plausible if the series is in meters rather than pixels."""
        curves = compute_probe_focus_curves(_caustic_probe(0.0))

        plane = curves.get_focal_plane(ProbeFocusMetric.RMS_MAJOR)

        assert ProbeFocusMetric.RMS_MAJOR.si_unit == 'm'
        # A sampled waist reads within a fraction of a percent of w.
        numpy.testing.assert_allclose(plane.value, 8.0 * PIXEL_M, rtol=5.0e-3)

    def test_get_series_and_get_focal_plane_reject_an_unsampled_metric(self) -> None:
        curves = compute_probe_focus_curves(_caustic_probe(0.0))
        pruned = ProbeFocusCurves(
            coordinate_m=curves.coordinate_m,
            series=[s for s in curves.series if s.metric is not ProbeFocusMetric.RMS_CONTRAST],
        )

        with pytest.raises(KeyError):
            pruned.get_series(ProbeFocusMetric.RMS_CONTRAST)

        with pytest.raises(KeyError):
            pruned.get_focal_plane(ProbeFocusMetric.RMS_CONTRAST)

    def test_out_of_range_mode_raises(self) -> None:
        probe = _caustic_probe(0.0)

        with pytest.raises(ValueError):
            compute_probe_focus_curves(probe, mode=1)

        with pytest.raises(ValueError):
            compute_probe_focus_curves(probe, mode=-1)


class TestShiftProbe:
    """shift_probe mirrors shift_object: a Fourier phase ramp over the last two axes."""

    @staticmethod
    def _probe(array: numpy.ndarray) -> Probe:
        return Probe(array=array.astype(complex), pixel_geometry=PIXEL_GEOMETRY)

    def test_zero_shift_returns_the_same_object(self) -> None:
        probe = self._probe(numpy.ones((2, 8, 8)))

        assert shift_probe(probe, shift_y_px=0.0, shift_x_px=0.0) is probe

    def test_integer_shift_rolls_the_array(self) -> None:
        array = numpy.zeros((1, 8, 8), dtype=complex)
        array[0, 2, 3] = 1.0
        shifted = shift_probe(self._probe(array), shift_y_px=1.0, shift_x_px=2.0)

        numpy.testing.assert_allclose(
            shifted.get_array(), numpy.roll(array, (1, 2), axis=(-2, -1)), atol=1e-10
        )

    def test_subpixel_shift_is_exact_for_a_bandlimited_signal(self) -> None:
        """The reason for a phase ramp rather than bilinear interpolation."""
        n = 16
        x = numpy.arange(n)
        array = numpy.exp(TWO_PI_J * x / n)[None, None, :] * numpy.ones((1, n, 1))
        shifted = shift_probe(self._probe(array), shift_y_px=0.0, shift_x_px=0.5)
        expected = numpy.exp(TWO_PI_J * (x - 0.5) / n)[None, None, :] * numpy.ones((1, n, 1))

        numpy.testing.assert_allclose(shifted.get_array(), expected, atol=1e-10)

    def test_every_incoherent_mode_is_shifted(self) -> None:
        array = numpy.zeros((3, 8, 8), dtype=complex)
        array[:, 4, 4] = [1.0, 2.0, 3.0]
        shifted = shift_probe(self._probe(array), shift_y_px=1.0, shift_x_px=2.0)

        numpy.testing.assert_allclose(
            numpy.abs(shifted.get_array()[:, 5, 6]), [1.0, 2.0, 3.0], atol=1e-10
        )

    def test_total_intensity_is_conserved(self) -> None:
        rng = numpy.random.default_rng(4)
        array = rng.normal(size=(2, 8, 8)) + 1j * rng.normal(size=(2, 8, 8))
        shifted = shift_probe(self._probe(array), shift_y_px=1.7, shift_x_px=-0.4)

        numpy.testing.assert_allclose(
            numpy.sum(numpy.abs(shifted.get_array()) ** 2),
            numpy.sum(numpy.abs(array) ** 2),
            rtol=1e-10,
        )

    def test_the_shift_wraps_around(self) -> None:
        """Documented departure from scipy.ndimage.shift's edge extension."""
        array = numpy.zeros((1, 8, 8), dtype=complex)
        array[0, 0, 0] = 1.0
        shifted = shift_probe(self._probe(array), shift_y_px=-1.0, shift_x_px=0.0)

        numpy.testing.assert_allclose(numpy.abs(shifted.get_array()[0, 7, 0]), 1.0, atol=1e-10)

    def test_pixel_geometry_is_preserved(self) -> None:
        shifted = shift_probe(self._probe(numpy.ones((1, 8, 8))), shift_y_px=1.0, shift_x_px=1.0)

        assert shifted.get_pixel_geometry().width_m == PIXEL_M


# ---------------------------------------------------------------------------
# resample_probe_ensemble
# ---------------------------------------------------------------------------


def _make_gaussian_probe_ensemble(
    pixel_m: float = 2.0e-8, extent_px: int = 32, num_imodes: int = 2
) -> ProbeEnsemble:
    """A smooth, well-sampled illumination that resampling should carry intact."""
    y, x = numpy.mgrid[:extent_px, :extent_px]
    center = (extent_px - 1) / 2
    envelope = numpy.exp(-(((x - center) ** 2 + (y - center) ** 2) / (2.0 * 4.0**2)))
    mode = envelope * numpy.exp(1j * 0.05 * x)
    array = numpy.stack([numpy.stack([mode * scale for scale in range(1, num_imodes + 1)])])
    return ProbeEnsemble(
        array=array.astype(complex),
        opr_weights=None,
        pixel_geometry=PixelGeometry(width_m=pixel_m, height_m=pixel_m),
    )


def test_resample_probe_ensemble_at_the_same_pixel_size_returns_the_input_itself() -> None:
    probes = _make_gaussian_probe_ensemble()
    target = ProbeGeometry(width_px=32, height_px=32, pixel_width_m=2.0e-8, pixel_height_m=2.0e-8)
    assert resample_probe_ensemble(probes, target) is probes


def test_resample_probe_ensemble_preserves_the_photon_count() -> None:
    """The pixel area changes, so the amplitude must absorb it or the probe silently
    gains or loses photons."""
    probes = _make_gaussian_probe_ensemble()
    target = ProbeGeometry(width_px=64, height_px=64, pixel_width_m=1.0e-8, pixel_height_m=1.0e-8)

    resampled = resample_probe_ensemble(probes, target)

    before = numpy.sum(numpy.abs(probes.get_array()) ** 2)
    after = numpy.sum(numpy.abs(resampled.get_array()) ** 2)
    # Interpolation moves 1.7e-5 of the photons; an unabsorbed pixel area is a factor.
    assert after == pytest.approx(before, rel=5.0e-5)


def test_resample_probe_ensemble_lands_on_the_target_grid() -> None:
    probes = _make_gaussian_probe_ensemble()
    target = ProbeGeometry(width_px=64, height_px=64, pixel_width_m=1.0e-8, pixel_height_m=1.0e-8)

    resampled = resample_probe_ensemble(probes, target)

    assert resampled.get_array().shape == (1, 2, 64, 64)
    assert resampled.get_pixel_geometry().width_m == pytest.approx(1.0e-8)
    assert resampled.get_pixel_geometry().height_m == pytest.approx(1.0e-8)


def test_resample_probe_ensemble_carries_opr_weights_through() -> None:
    probes = _make_gaussian_probe_ensemble()
    weights = numpy.ones((5, 1))
    with_weights = ProbeEnsemble(
        array=probes.get_array(),
        opr_weights=weights,
        pixel_geometry=probes.get_pixel_geometry(),
    )
    target = ProbeGeometry(width_px=64, height_px=64, pixel_width_m=1.0e-8, pixel_height_m=1.0e-8)

    resampled = resample_probe_ensemble(with_weights, target)
    resampled_weights = resampled.get_opr_weights_or_none()

    assert resampled_weights is not None
    numpy.testing.assert_array_equal(resampled_weights, weights)


def test_resample_probe_ensemble_commutes_with_a_global_phase() -> None:
    probes = _make_gaussian_probe_ensemble()
    phase = numpy.exp(0.9j)
    rotated = ProbeEnsemble(
        array=phase * probes.get_array(),
        opr_weights=None,
        pixel_geometry=probes.get_pixel_geometry(),
    )
    target = ProbeGeometry(width_px=48, height_px=48, pixel_width_m=1.3e-8, pixel_height_m=1.3e-8)

    numpy.testing.assert_allclose(
        resample_probe_ensemble(rotated, target).get_array(),
        phase * resample_probe_ensemble(probes, target).get_array(),
        atol=1e-12,
    )


def test_resample_probe_ensemble_keeps_opr_superposition() -> None:
    """Resampled modes must still mix by their weights as the originals did."""
    rng = numpy.random.default_rng(6)
    basis = rng.standard_normal((3, 1, 32, 32)) + 1j * rng.standard_normal((3, 1, 32, 32))
    weights = numpy.array([1.0, -0.4, 0.25])
    pixel_geometry = PixelGeometry(width_m=2.0e-8, height_m=2.0e-8)
    target = ProbeGeometry(width_px=48, height_px=48, pixel_width_m=1.3e-8, pixel_height_m=1.3e-8)

    resampled_basis = resample_probe_ensemble(
        ProbeEnsemble(array=basis, opr_weights=None, pixel_geometry=pixel_geometry), target
    ).get_array()
    resampled_mix = resample_probe_ensemble(
        ProbeEnsemble(
            array=numpy.tensordot(weights, basis, axes=1)[numpy.newaxis],
            opr_weights=None,
            pixel_geometry=pixel_geometry,
        ),
        target,
    ).get_array()[0]

    numpy.testing.assert_allclose(
        resampled_mix, numpy.tensordot(weights, resampled_basis, axes=1), atol=1e-12
    )


def test_resample_probe_ensemble_passes_through_without_a_pixel_geometry() -> None:
    probes = ProbeEnsemble(
        array=_make_gaussian_probe_ensemble().get_array(),
        opr_weights=None,
        pixel_geometry=None,
    )
    target = ProbeGeometry(width_px=64, height_px=64, pixel_width_m=1.0e-8, pixel_height_m=1.0e-8)
    assert resample_probe_ensemble(probes, target) is probes


# ---------------------------------------------------------------------------
# fit_probe_ensemble
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('source_px', 'target_px'), [(8, 7), (7, 8), (8, 6), (7, 5), (6, 9), (9, 6), (8, 8)]
)
def test_fit_probe_ensemble_keeps_beam_axis_on_beam_axis(source_px: int, target_px: int) -> None:
    array = numpy.zeros((1, 2, source_px, source_px), dtype=numpy.complex128)
    array[..., source_px // 2, source_px // 2] = 1.0
    probes = ProbeEnsemble(array=array, opr_weights=None, pixel_geometry=PIXEL_GEOMETRY)
    target = ProbeGeometry(
        width_px=target_px, height_px=target_px, pixel_width_m=PIXEL_M, pixel_height_m=PIXEL_M
    )

    result = fit_probe_ensemble(probes, target).get_array()

    expected = numpy.zeros((1, 2, target_px, target_px), dtype=numpy.complex128)
    expected[..., target_px // 2, target_px // 2] = 1.0
    numpy.testing.assert_array_equal(result, expected)


def test_fit_probe_ensemble_pads_without_losing_photons() -> None:
    probes = _make_gaussian_probe_ensemble()
    target = ProbeGeometry(width_px=64, height_px=96, pixel_width_m=2.0e-8, pixel_height_m=2.0e-8)

    fitted = fit_probe_ensemble(probes, target)

    assert fitted.get_array().shape == (1, 2, 96, 64)
    assert fitted.get_pixel_geometry() == probes.get_pixel_geometry()
    assert numpy.sum(numpy.abs(fitted.get_array()) ** 2) == pytest.approx(
        numpy.sum(numpy.abs(probes.get_array()) ** 2), rel=1.0e-12
    )


def test_fit_probe_ensemble_resamples_then_lands_on_the_target_extent() -> None:
    probes = _make_gaussian_probe_ensemble()
    target = ProbeGeometry(width_px=80, height_px=80, pixel_width_m=1.0e-8, pixel_height_m=1.0e-8)

    fitted = fit_probe_ensemble(probes, target)

    assert fitted.get_array().shape == (1, 2, 80, 80)
    assert fitted.get_pixel_geometry().width_m == pytest.approx(1.0e-8)


def test_fit_probe_ensemble_on_its_own_geometry_returns_the_input_itself() -> None:
    probes = _make_gaussian_probe_ensemble()
    target = ProbeGeometry(width_px=32, height_px=32, pixel_width_m=2.0e-8, pixel_height_m=2.0e-8)
    assert fit_probe_ensemble(probes, target) is probes


class TestConformOPRWeights:
    """Reconciling a loaded OPR basis with a scan of a different size.

    OPR weights carry one row per probe position, so a probe solved on one scan is
    unusable on another until those rows are resolved. Every policy here is checked for
    the shape it produces and for what it does to the weights, because a wrong shape
    fails loudly downstream while wrong *values* -- averaging the wrong axis, keeping
    another scan's per-position variation -- quietly degrade a reconstruction.
    """

    NUM_SOURCE_POSITIONS = 7
    NUM_TARGET_POSITIONS = 11
    NUM_COHERENT_MODES = 3
    NUM_INCOHERENT_MODES = 2

    def _rng(self) -> numpy.random.Generator:
        return numpy.random.default_rng(42)

    def _weights(self) -> numpy.ndarray:
        return self._rng().normal(size=(self.NUM_SOURCE_POSITIONS, self.NUM_COHERENT_MODES))

    def _array(self) -> numpy.ndarray:
        shape = (self.NUM_COHERENT_MODES, self.NUM_INCOHERENT_MODES, 4, 4)
        rng = self._rng()
        return (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(numpy.complex64)

    def _sequence(self) -> ProbeEnsemble:
        return ProbeEnsemble(self._array(), self._weights(), PIXEL_GEOMETRY)

    def _conform(self, policy: OPRWeightPolicy, num_positions: int | None = None) -> ProbeEnsemble:
        return conform_opr_weights(
            self._rng(),
            self._sequence(),
            self.NUM_TARGET_POSITIONS if num_positions is None else num_positions,
            policy,
        )

    @pytest.mark.parametrize(
        ('policy', 'num_coherent_modes', 'has_weights'),
        [
            (OPRWeightPolicy.AVERAGE, NUM_COHERENT_MODES, True),
            (OPRWeightPolicy.REINITIALIZE, NUM_COHERENT_MODES, True),
            (OPRWeightPolicy.COLLAPSE, 1, False),
            (OPRWeightPolicy.DISCARD, 1, False),
        ],
    )
    def test_conformed_shape(
        self, policy: OPRWeightPolicy, num_coherent_modes: int, has_weights: bool
    ) -> None:
        conformed = self._conform(policy)
        assert conformed.num_coherent_modes == num_coherent_modes
        assert conformed.num_incoherent_modes == self.NUM_INCOHERENT_MODES
        weights = conformed.get_opr_weights_or_none()

        if has_weights:
            assert weights is not None
            assert weights.shape == (self.NUM_TARGET_POSITIONS, num_coherent_modes)
            assert conformed.num_opr_positions == self.NUM_TARGET_POSITIONS
        else:
            assert weights is None
            assert conformed.num_opr_positions is None

    def test_conformed_dtype_is_preserved(self) -> None:
        """Weights are real and the array complex64; the collapse must not promote it."""
        assert self._conform(OPRWeightPolicy.COLLAPSE).dtype == numpy.complex64

    def test_keep_returns_the_input_when_the_counts_agree(self) -> None:
        probes = self._sequence()
        conformed = conform_opr_weights(
            self._rng(), probes, self.NUM_SOURCE_POSITIONS, OPRWeightPolicy.KEEP
        )
        assert conformed is probes

    def test_keep_rejects_a_different_scan_naming_both_counts(self) -> None:
        with pytest.raises(ValueError) as exc_info:
            self._conform(OPRWeightPolicy.KEEP)

        message = str(exc_info.value)
        assert str(self.NUM_SOURCE_POSITIONS) in message
        assert str(self.NUM_TARGET_POSITIONS) in message

    def test_average_gives_every_position_the_column_mean(self) -> None:
        conformed = self._conform(OPRWeightPolicy.AVERAGE)
        numpy.testing.assert_allclose(
            conformed.get_opr_weights(),
            numpy.broadcast_to(
                self._weights().mean(axis=0),
                (self.NUM_TARGET_POSITIONS, self.NUM_COHERENT_MODES),
            ),
        )

    def test_average_keeps_the_coherent_modes_untouched(self) -> None:
        numpy.testing.assert_array_equal(
            self._conform(OPRWeightPolicy.AVERAGE).get_array(), self._array()
        )

    def test_reinitialize_puts_unit_weight_on_the_primary_mode(self) -> None:
        weights = self._conform(OPRWeightPolicy.REINITIALIZE).get_opr_weights()
        numpy.testing.assert_array_equal(weights[:, 0], 1.0)
        # Small but non-zero, so the reconstruction can move off the primary mode.
        assert 0.0 < numpy.absolute(weights[:, 1:]).max() < 1.0e-5

    def test_reinitialize_is_reproducible_from_a_seeded_generator(self) -> None:
        numpy.testing.assert_array_equal(
            self._conform(OPRWeightPolicy.REINITIALIZE).get_opr_weights(),
            self._conform(OPRWeightPolicy.REINITIALIZE).get_opr_weights(),
        )

    def test_collapse_combines_the_modes_under_the_mean_row(self) -> None:
        expected = numpy.tensordot(self._weights().mean(axis=0), self._array(), axes=1)
        numpy.testing.assert_allclose(
            self._conform(OPRWeightPolicy.COLLAPSE).get_array()[0],
            expected.astype(numpy.complex64),
            rtol=1.0e-6,
        )

    def test_collapse_applies_the_mean_row_to_every_incoherent_mode(self) -> None:
        """__getitem__ only ever rewrites incoherent mode 0; collapsing must not."""
        collapsed = self._conform(OPRWeightPolicy.COLLAPSE).get_array()[0]
        assert not numpy.allclose(collapsed[1], self._array()[0, 1])

    def test_discard_keeps_the_primary_mode_exactly(self) -> None:
        numpy.testing.assert_array_equal(
            self._conform(OPRWeightPolicy.DISCARD).get_array()[0], self._array()[0]
        )

    def test_discard_does_not_alias_the_source_buffer(self) -> None:
        probes = self._sequence()
        conformed = conform_opr_weights(
            self._rng(), probes, self.NUM_TARGET_POSITIONS, OPRWeightPolicy.DISCARD
        )
        conformed.get_array()[:] = 0.0
        numpy.testing.assert_array_equal(probes.get_array(), self._array())

    @pytest.mark.parametrize('policy', list(OPRWeightPolicy))
    def test_a_probe_without_an_opr_basis_is_untouched(self, policy: OPRWeightPolicy) -> None:
        probes = ProbeEnsemble(self._array()[0], None, PIXEL_GEOMETRY)
        assert conform_opr_weights(self._rng(), probes, 11, policy) is probes

    def test_several_coherent_modes_without_weights_gain_them_on_reinitialize(self) -> None:
        probes = ProbeEnsemble(self._array(), None, PIXEL_GEOMETRY)
        conformed = conform_opr_weights(self._rng(), probes, 11, OPRWeightPolicy.REINITIALIZE)
        assert conformed.get_opr_weights().shape == (11, self.NUM_COHERENT_MODES)

    def test_several_coherent_modes_without_weights_collapse_to_the_primary_mode(self) -> None:
        """With no weights there is no mean row, so COLLAPSE can only do what DISCARD does."""
        probes = ProbeEnsemble(self._array(), None, PIXEL_GEOMETRY)
        conformed = conform_opr_weights(self._rng(), probes, 11, OPRWeightPolicy.COLLAPSE)
        numpy.testing.assert_array_equal(conformed.get_array()[0], self._array()[0])

    def test_a_probe_without_a_pixel_size_conforms(self) -> None:
        probes = ProbeEnsemble(self._array(), self._weights(), None)
        conformed = conform_opr_weights(self._rng(), probes, 11, OPRWeightPolicy.AVERAGE)
        with pytest.raises(ValueError, match='Missing probe pixel geometry'):
            conformed.get_pixel_geometry()
        numpy.testing.assert_allclose(
            conformed.get_opr_weights(),
            numpy.broadcast_to(self._weights().mean(axis=0), (11, self.NUM_COHERENT_MODES)),
        )

    @pytest.mark.parametrize('num_positions', [0, -1])
    def test_non_positive_position_count_is_rejected(self, num_positions: int) -> None:
        with pytest.raises(ValueError, match='positive'):
            self._conform(OPRWeightPolicy.AVERAGE, num_positions)


class TestComputeOPRModeSeries:
    """Per-position OPR diagnostics for a probe ensemble.

    The point of every check here is that the Gram-matrix route agrees with actually
    building each position's probe. The shortcut exists because materializing an
    ensemble over a long scan is expensive, so its correctness is the thing that has to
    be pinned down -- in particular for a non-orthogonal coherent basis, where dropping
    the off-diagonal terms would still look plausible.
    """

    NUM_POSITIONS = 7
    NUM_COHERENT_MODES = 3
    NUM_INCOHERENT_MODES = 2

    def _probes(
        self,
        *,
        weights: numpy.ndarray | None = None,
        dtype: numpy.dtype | type = numpy.complex64,
    ) -> ProbeEnsemble:
        rng = numpy.random.default_rng(42)
        shape = (self.NUM_COHERENT_MODES, self.NUM_INCOHERENT_MODES, 4, 4)
        # Deliberately not orthogonalized: the off-diagonal Gram terms must be carried.
        array = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(dtype)

        if weights is None:
            weights = rng.normal(size=(self.NUM_POSITIONS, self.NUM_COHERENT_MODES))

        return ProbeEnsemble(array, weights, PixelGeometry(width_m=1e-9, height_m=2e-9))

    def test_total_matches_materialized_probes(self) -> None:
        probes = self._probes()
        series = compute_opr_mode_series(probes)
        num_positions = probes.num_opr_positions
        assert num_positions is not None
        expected = numpy.array(
            [probes.get_probe(index).get_intensity().sum() for index in range(num_positions)]
        )
        numpy.testing.assert_allclose(series.total_photon_count, expected, rtol=1e-6)

    def test_deviation_matches_materialized_probes(self) -> None:
        probes = self._probes()
        series = compute_opr_mode_series(probes)
        num_positions = probes.num_opr_positions
        assert num_positions is not None
        composed = numpy.array(
            [probes.get_probe(index).get_incoherent_mode(0) for index in range(num_positions)]
        )
        mean_mode = composed.mean(axis=0)
        expected = numpy.array(
            [numpy.square(numpy.absolute(mode - mean_mode)).sum() for mode in composed]
        )
        numpy.testing.assert_allclose(series.deviation_photon_count, expected, rtol=1e-5)

    def test_total_is_primary_plus_secondary(self) -> None:
        series = compute_opr_mode_series(self._probes())
        numpy.testing.assert_allclose(
            series.total_photon_count,
            series.primary_mode_photon_count + series.secondary_mode_photon_count,
        )

    def test_shape_accessors(self) -> None:
        series = compute_opr_mode_series(self._probes())
        assert series.num_positions == self.NUM_POSITIONS
        assert series.num_coherent_modes == self.NUM_COHERENT_MODES
        assert len(series.mode_statistics) == self.NUM_COHERENT_MODES

    def test_variance_fractions_sum_to_one(self) -> None:
        series = compute_opr_mode_series(self._probes())
        total = sum(statistics.variance_fraction for statistics in series.mode_statistics)
        assert total == pytest.approx(1.0)

    def test_mode_statistics_match_the_weights(self) -> None:
        probes = self._probes()
        series = compute_opr_mode_series(probes)
        weights = probes.get_opr_weights()

        for mode, statistics in enumerate(series.mode_statistics):
            assert statistics.mean_weight == pytest.approx(weights[:, mode].mean())
            assert statistics.weight_deviation == pytest.approx(weights[:, mode].std())

    def test_without_weights_reports_the_unweighted_probe(self) -> None:
        """No OPR weights names one position whose composed mode is the basis's first."""
        probes = ProbeEnsemble(
            self._probes().get_array(), None, PixelGeometry(width_m=1e-9, height_m=2e-9)
        )
        series = compute_opr_mode_series(probes)

        assert series.num_positions == 1
        numpy.testing.assert_allclose(series.opr_weight, [[1.0, 0.0, 0.0]])
        numpy.testing.assert_allclose(
            series.total_photon_count,
            [probes.get_mean_probe().get_intensity().sum()],
            rtol=1e-6,
        )
        assert series.deviation_photon_count == pytest.approx(0.0)
        assert series.relative_variation == 0.0
        assert series.effective_mode_count == 0

    def test_identical_weight_rows_do_not_vary(self) -> None:
        weights = numpy.broadcast_to(
            numpy.array([1.0, 0.03, -0.02]), (self.NUM_POSITIONS, self.NUM_COHERENT_MODES)
        ).copy()
        series = compute_opr_mode_series(self._probes(weights=weights))

        numpy.testing.assert_allclose(series.deviation_photon_count, 0.0, atol=1e-12)
        assert series.relative_variation == pytest.approx(0.0, abs=1e-12)

    def test_single_coherent_mode(self) -> None:
        rng = numpy.random.default_rng(7)
        shape = (1, 1, 4, 4)
        array = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        weights = rng.normal(size=(5, 1))
        probes = ProbeEnsemble(array, weights, PixelGeometry(width_m=1e-9, height_m=1e-9))
        series = compute_opr_mode_series(probes)

        expected = numpy.array(
            [probes.get_probe(index).get_intensity().sum() for index in range(5)]
        )
        numpy.testing.assert_allclose(series.total_photon_count, expected)
        assert series.secondary_mode_photon_count == pytest.approx(0.0)

    def test_null_sentinel_probe_ensemble(self) -> None:
        """The repository holds a zero-sized sequence until a dataset binds."""
        series = compute_opr_mode_series(ProbeEnsemble(None, None, None))

        numpy.testing.assert_allclose(series.total_photon_count, [0.0])
        assert series.relative_variation == 0.0
        assert series.effective_mode_count == 0

    def test_counts_are_never_negative(self) -> None:
        """A weight row that nearly annihilates the basis must not report negative power.

        Evaluating the quadratic form subtracts large terms where the direct sum of
        squared magnitudes cannot go below zero, so the floor has to be applied.
        """
        rng = numpy.random.default_rng(3)
        base = rng.normal(size=(1, 1, 8, 8)) + 1j * rng.normal(size=(1, 1, 8, 8))
        array = numpy.concatenate([base, base * (1.0 + 1.0e-9)], axis=0)
        weights = numpy.array([[1.0, -1.0], [1.0, -1.0]])
        series = compute_opr_mode_series(
            ProbeEnsemble(array, weights, PixelGeometry(width_m=1e-9, height_m=1e-9))
        )

        assert (series.primary_mode_photon_count >= 0.0).all()
        assert (series.deviation_photon_count >= 0.0).all()

    def test_single_precision_agrees_with_double(self) -> None:
        """The Gram matrix is accumulated in double precision whatever the probe's dtype."""
        single = compute_opr_mode_series(self._probes(dtype=numpy.complex64))
        double = compute_opr_mode_series(self._probes(dtype=numpy.complex128))
        numpy.testing.assert_allclose(
            single.total_photon_count, double.total_photon_count, rtol=1e-6
        )

    @pytest.mark.parametrize('threshold', [0.0, -0.1, 1.5])
    def test_invalid_variance_threshold_is_rejected(self, threshold: float) -> None:
        with pytest.raises(ValueError, match='Variance fraction threshold'):
            compute_opr_mode_series(self._probes(), variance_fraction_threshold=threshold)

    def test_one_dominant_mode_suffices(self) -> None:
        rng = numpy.random.default_rng(11)
        weights = 1.0e-9 * rng.normal(size=(self.NUM_POSITIONS, self.NUM_COHERENT_MODES))
        weights[:, 1] = rng.normal(size=self.NUM_POSITIONS)

        assert compute_opr_mode_series(self._probes(weights=weights)).effective_mode_count == 1

    def test_effective_mode_count_follows_the_threshold(self) -> None:
        """Raising the threshold past one mode's share pulls the next one in.

        The counting runs over the modes ranked by contribution rather than in basis
        order, so the thresholds here are built from the ranked fractions themselves.
        """
        probes = self._probes()
        series = compute_opr_mode_series(probes)
        ranked = sorted(
            (statistics.variance_fraction for statistics in series.mode_statistics),
            reverse=True,
        )

        assert (
            compute_opr_mode_series(
                probes, variance_fraction_threshold=0.5 * ranked[0]
            ).effective_mode_count
            == 1
        )
        assert (
            compute_opr_mode_series(
                probes, variance_fraction_threshold=ranked[0] + 0.5 * ranked[1]
            ).effective_mode_count
            == 2
        )

    def test_save_npz_round_trip(self, tmp_path) -> None:  # noqa: ANN001
        series = compute_opr_mode_series(self._probes())
        file_path = tmp_path / 'opr.npz'
        series.save_npz(file_path)

        with numpy.load(file_path) as contents:
            numpy.testing.assert_allclose(contents['opr_weight'], series.opr_weight)
            numpy.testing.assert_allclose(
                contents['primary_mode_photon_count'], series.primary_mode_photon_count
            )
            numpy.testing.assert_allclose(
                contents['deviation_photon_count'], series.deviation_photon_count
            )
            numpy.testing.assert_allclose(contents['total_photon_count'], series.total_photon_count)
            assert contents['secondary_mode_photon_count'] == pytest.approx(
                series.secondary_mode_photon_count
            )
            numpy.testing.assert_allclose(
                contents['variance_fraction'],
                [statistics.variance_fraction for statistics in series.mode_statistics],
            )
            assert int(contents['effective_mode_count']) == series.effective_mode_count
            assert contents['relative_variation'] == pytest.approx(series.relative_variation)


class TestProbeEnsembleGetProbe:
    """A probe ensemble is addressed by probe position, not as a Python sequence.

    Without OPR weights one probe describes the whole scan, so every position index is
    valid and there is no element count to report; with them the index selects a weight
    row and the valid range is that row count.
    """

    def _ensemble(self, num_positions: int | None) -> ProbeEnsemble:
        array = numpy.arange(2 * 1 * 4 * 4, dtype=numpy.complex128).reshape(2, 1, 4, 4)
        weights = (
            None
            if num_positions is None
            else numpy.arange(num_positions * 2, dtype=float).reshape(num_positions, 2)
        )
        return ProbeEnsemble(array, weights, PIXEL_GEOMETRY)

    def test_without_opr_weights_every_position_yields_the_same_probe(self) -> None:
        ensemble = self._ensemble(None)

        assert ensemble.num_opr_positions is None
        numpy.testing.assert_array_equal(
            ensemble.get_probe(0).get_array(), ensemble.get_probe(999).get_array()
        )

    def test_with_opr_weights_the_count_is_the_row_count(self) -> None:
        assert self._ensemble(3).num_opr_positions == 3

    def test_position_beyond_the_opr_rows_is_refused(self) -> None:
        with pytest.raises(IndexError, match='describing 3 position'):
            self._ensemble(3).get_probe(3)

    def test_negative_position_is_refused(self) -> None:
        """A position index is a non-negative ordinal, so it does not count from the
        end the way a sequence index would."""
        with pytest.raises(IndexError, match='negative'):
            self._ensemble(3).get_probe(-1)

    def test_negative_position_is_refused_without_opr_weights(self) -> None:
        with pytest.raises(IndexError, match='negative'):
            self._ensemble(None).get_probe(-1)

    def test_distinct_positions_compose_distinct_probes(self) -> None:
        ensemble = self._ensemble(3)

        composed = [ensemble.get_probe(index).get_incoherent_mode(0) for index in range(3)]

        assert not numpy.allclose(composed[0], composed[1])
        assert not numpy.allclose(composed[1], composed[2])


class TestProbeEnsembleOPRBasis:
    """The coherent basis and the mixing a weight row performs on it."""

    def _ensemble(self, weights: numpy.ndarray) -> ProbeEnsemble:
        array = numpy.arange(2 * 1 * 4 * 4, dtype=numpy.complex128).reshape(2, 1, 4, 4)
        return ProbeEnsemble(array, weights, PIXEL_GEOMETRY)

    def test_basis_is_the_coherent_stack_at_incoherent_mode_zero(self) -> None:
        ensemble = self._ensemble(numpy.ones((3, 2)))

        basis = ensemble.get_opr_basis()

        assert basis.shape == (2, 4, 4)
        numpy.testing.assert_array_equal(basis, ensemble.get_array()[:, 0, :, :])

    def test_composing_a_stored_row_reproduces_get_probe(self) -> None:
        """The equivalence that lets a caller stop hand-rolling the mix: composing
        position i's own weight row gives exactly what get_probe(i) composes."""
        weights = numpy.array([[1.0, 0.3], [0.4, 1.2], [0.7, 0.9]])
        ensemble = self._ensemble(weights)

        for index in range(3):
            numpy.testing.assert_array_equal(
                ensemble.compose_opr_field(weights[index, :]),
                ensemble.get_probe(index).get_incoherent_mode(0),
            )

    def test_composing_a_deviation_is_the_difference_of_two_fields(self) -> None:
        """A weight vector that is not a stored row is the point of the method."""
        weights = numpy.array([[1.0, 0.3], [0.4, 1.2], [0.7, 0.9]])
        ensemble = self._ensemble(weights)
        mean = weights.mean(axis=0)

        numpy.testing.assert_allclose(
            ensemble.compose_opr_field(weights[0, :] - mean),
            ensemble.compose_opr_field(weights[0, :]) - ensemble.compose_opr_field(mean),
            atol=1e-12,
        )


def test_opr_mode_series_mean_weight_matches_the_row_mean() -> None:
    """get_mean_weight reads the per-mode statistics; it must equal the plain mean
    over weight rows, which is what consumers would otherwise recompute."""
    rng = numpy.random.default_rng(4)
    array = rng.standard_normal((3, 2, 8, 8)) + 1j * rng.standard_normal((3, 2, 8, 8))
    weights = rng.standard_normal((7, 3))
    series = compute_opr_mode_series(ProbeEnsemble(array, weights, PIXEL_GEOMETRY))

    numpy.testing.assert_allclose(
        series.get_mean_weight(), series.opr_weight.mean(axis=0), rtol=0.0, atol=0.0
    )


def _random_modes(num_modes: int, *, seed: int = 0, shape: tuple[int, int] = (12, 10)) -> Probe:
    rng = numpy.random.default_rng(seed)
    array = rng.standard_normal((num_modes, *shape)) + 1j * rng.standard_normal((num_modes, *shape))
    return Probe(array.astype(numpy.complex128), PixelGeometry(width_m=1.0e-8, height_m=1.0e-8))


def _random_unitary(size: int, *, seed: int) -> numpy.ndarray:
    rng = numpy.random.default_rng(seed)
    q, _ = numpy.linalg.qr(
        rng.standard_normal((size, size)) + 1j * rng.standard_normal((size, size))
    )
    return q


class TestOrthogonalizeProbeModes:
    def test_modes_are_orthogonal_and_sorted_by_power(self) -> None:
        orthogonal = orthogonalize_probe_modes(_random_modes(4))
        stacked = orthogonal.get_array().reshape(4, -1)
        gram = stacked @ stacked.conj().T
        powers = numpy.real(numpy.diag(gram))

        numpy.testing.assert_allclose(gram - numpy.diag(numpy.diag(gram)), 0.0, atol=1.0e-9)
        assert numpy.all(numpy.diff(powers) <= 0.0)

    def test_power_and_incoherent_intensity_are_preserved(self) -> None:
        probe = _random_modes(3)
        orthogonal = orthogonalize_probe_modes(probe)

        numpy.testing.assert_allclose(orthogonal.get_intensity(), probe.get_intensity(), rtol=1e-10)
        assert orthogonal.get_pixel_geometry() == probe.get_pixel_geometry()


class TestComputeProbeModeSpectrum:
    def test_single_mode_is_pure(self) -> None:
        spectrum = compute_probe_mode_spectrum(_random_modes(1))

        numpy.testing.assert_allclose(spectrum.relative_power, [1.0])
        assert spectrum.purity == pytest.approx(1.0)
        assert spectrum.von_neumann_entropy == pytest.approx(0.0, abs=1e-12)
        assert spectrum.effective_mode_count == pytest.approx(1.0)

    def test_equal_orthogonal_modes_are_maximally_mixed(self) -> None:
        num_modes = 4
        array = numpy.zeros((num_modes, 8, 8), dtype=numpy.complex128)

        for mode in range(num_modes):
            array[mode, mode, mode] = 2.0

        spectrum = compute_probe_mode_spectrum(
            Probe(array, PixelGeometry(width_m=1.0e-8, height_m=1.0e-8))
        )

        numpy.testing.assert_allclose(spectrum.relative_power, 0.25)
        assert spectrum.purity == pytest.approx(1.0 / num_modes)
        assert spectrum.von_neumann_entropy == pytest.approx(numpy.log(num_modes))
        assert spectrum.effective_mode_count == pytest.approx(num_modes)

    def test_spectrum_is_invariant_under_a_unitary_rotation_of_the_modes(self) -> None:
        probe = _random_modes(3, seed=5)
        rotated_array = numpy.tensordot(_random_unitary(3, seed=6), probe.get_array(), axes=1)
        rotated = Probe(rotated_array, probe.get_pixel_geometry())

        original = compute_probe_mode_spectrum(probe)
        rotated_spectrum = compute_probe_mode_spectrum(rotated)

        numpy.testing.assert_allclose(
            rotated_spectrum.relative_power, original.relative_power, rtol=1e-10
        )
        assert rotated_spectrum.purity == pytest.approx(original.purity)

    def test_powerless_probe_raises(self) -> None:
        probe = Probe(
            numpy.zeros((2, 4, 4), dtype=numpy.complex128),
            PixelGeometry(width_m=1.0e-8, height_m=1.0e-8),
        )

        with pytest.raises(ValueError, match='no power'):
            compute_probe_mode_spectrum(probe)


class TestGetMeanProbe:
    def test_without_opr_returns_the_stored_probe(self) -> None:
        array = _random_modes(2).get_array()[numpy.newaxis]
        ensemble = ProbeEnsemble(array, None, PixelGeometry(width_m=1.0e-8, height_m=1.0e-8))

        numpy.testing.assert_array_equal(ensemble.get_mean_probe().get_array(), array[0])

    def test_with_opr_composes_the_mean_weights_and_keeps_stable_modes(self) -> None:
        rng = numpy.random.default_rng(3)
        array = (rng.standard_normal((3, 2, 6, 6)) + 1j * rng.standard_normal((3, 2, 6, 6))).astype(
            numpy.complex128
        )
        weights = rng.standard_normal((5, 3))
        ensemble = ProbeEnsemble(array, weights, PixelGeometry(width_m=1.0e-8, height_m=1.0e-8))

        mean_probe = ensemble.get_mean_probe().get_array()

        numpy.testing.assert_allclose(
            mean_probe[0], numpy.tensordot(weights.mean(axis=0), array[:, 0], axes=1)
        )
        numpy.testing.assert_array_equal(mean_probe[1], array[0, 1])


def test_coherence_is_the_purity_of_the_orthogonalized_modes() -> None:
    """Two equally powerful orthogonal modes give 1/2; the same span split unevenly too."""
    first = numpy.zeros((8, 8), dtype=complex)
    first[:4] = 1.0
    second = numpy.zeros((8, 8), dtype=complex)
    second[4:] = 1.0
    pixel_geometry = PixelGeometry(width_m=1.0e-8, height_m=1.0e-8)

    orthogonal = Probe(numpy.stack([first, second]), pixel_geometry)
    mixed = Probe(numpy.stack([first + second, first - second]) / numpy.sqrt(2), pixel_geometry)

    assert orthogonal.get_coherence() == pytest.approx(0.5)
    assert mixed.get_coherence() == pytest.approx(0.5)
    assert numpy.isnan(Probe(numpy.zeros((1, 8, 8), dtype=complex), pixel_geometry).get_coherence())
