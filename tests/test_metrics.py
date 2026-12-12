"""Unit tests for ptychodus.api.metrics."""

from __future__ import annotations

from dataclasses import replace
import subprocess
import sys
import warnings

import numpy
import numpy.testing
import pytest

from ptychodus.api.diffraction import BadPixels, DiffractionPatterns
from ptychodus.api.fourier import fourier_shift_2d
from ptychodus.api.geometry import PixelGeometry
from ptychodus.api.simulate.diffraction import generate_diffraction_data
from ptychodus.api.illumination import IlluminationMap, compute_illumination_map
from ptychodus.api.metrics import (
    ApodizationWindow,
    FourierRingCorrelation,
    ReconstructionResiduals,
    SpectralSNRConvention,
    compute_fourier_ring_correlation,
    compute_illumination_scoring_region,
    compute_mean_absolute_error,
    compute_normalized_mutual_information,
    compute_object_comparison,
    compute_peak_signal_to_noise_ratio,
    compute_phase_pixelwise_metrics,
    compute_pixelwise_metrics,
    compute_power_spectral_density,
    compute_probe_comparison,
    compute_product_scoring_region,
    compute_r_factor,
    compute_reconstruction_residuals,
    compute_root_mean_square_error,
    compute_structural_similarity,
)
from ptychodus.api.object import Object, ObjectCenter
from ptychodus.api.probe import ProbeEnsemble, shift_probe
from ptychodus.api.probe_positions import ProbePosition, ProbePositionSequence
from ptychodus.api.product import Product, ProductMetadata
from ptychodus.api.reconstruct import ReconstructionAmbiguities
from ptychodus.api.constants import PI, TWO_PI_J


def _make_frc(
    correlation: list[float],
    *,
    pixels_per_ring: list[int] | None = None,
    freq_step: float = 1.0,
) -> FourierRingCorrelation:
    n = len(correlation)
    return FourierRingCorrelation(
        spatial_frequency_per_m=numpy.arange(n, dtype=float) * freq_step,
        correlation=numpy.asarray(correlation, dtype=float),
        pixels_per_ring=numpy.asarray(
            pixels_per_ring if pixels_per_ring is not None else [1] * n, dtype=numpy.intp
        ),
    )


class TestComputeFourierRingCorrelation:
    def test_identical_arrays_give_unit_correlation(self):
        rng = numpy.random.default_rng(0)
        arr = rng.standard_normal((32, 32)) + 1j * rng.standard_normal((32, 32))

        frc = compute_fourier_ring_correlation(arr, arr, 1e-6, 1e-6)

        populated = frc.pixels_per_ring > 0
        numpy.testing.assert_allclose(frc.correlation[populated], 1.0, atol=1e-12)

    def test_uncorrelated_random_arrays_have_low_correlation(self):
        rng = numpy.random.default_rng(1)
        a = rng.standard_normal((64, 64)) + 1j * rng.standard_normal((64, 64))
        b = rng.standard_normal((64, 64)) + 1j * rng.standard_normal((64, 64))

        frc = compute_fourier_ring_correlation(a, b, 1e-6, 1e-6)

        away_from_dc = frc.correlation[4:]
        assert numpy.nanmean(numpy.abs(away_from_dc)) < 0.3

    def test_output_lengths_match(self):
        rng = numpy.random.default_rng(2)
        arr = rng.standard_normal((24, 24)).astype(complex)

        frc = compute_fourier_ring_correlation(arr, arr, 1e-6, 1e-6)

        expected_len = min(arr.shape) // 2 + 1
        assert len(frc.spatial_frequency_per_m) == expected_len
        assert len(frc.correlation) == expected_len
        assert len(frc.pixels_per_ring) == expected_len

    def test_non_square_shape_uses_min_dim_for_truncation(self):
        rng = numpy.random.default_rng(3)
        arr = rng.standard_normal((16, 32)).astype(complex)

        frc = compute_fourier_ring_correlation(arr, arr, 1e-6, 1e-6)

        assert len(frc.correlation) == 16 // 2 + 1

    def test_spatial_frequencies_monotonic_and_start_at_zero(self):
        rng = numpy.random.default_rng(4)
        arr = rng.standard_normal((16, 16)).astype(complex)

        frc = compute_fourier_ring_correlation(arr, arr, 1e-6, 1e-6)

        assert frc.spatial_frequency_per_m[0] == 0.0
        assert numpy.all(numpy.diff(frc.spatial_frequency_per_m) >= 0.0)

    def test_pixels_per_ring_positive_below_nyquist(self):
        rng = numpy.random.default_rng(5)
        arr = rng.standard_normal((32, 32)).astype(complex)

        frc = compute_fourier_ring_correlation(arr, arr, 1e-6, 1e-6)

        # Ring 0 holds only the DC pixel, which the default mean subtraction
        # drops; every ring that carries structure must still be populated.
        assert frc.pixels_per_ring[0] == 0
        assert numpy.all(frc.pixels_per_ring[1:] > 0)

    def test_dc_ring_is_populated_without_mean_subtraction(self):
        rng = numpy.random.default_rng(5)
        arr = rng.standard_normal((32, 32)).astype(complex)

        frc = compute_fourier_ring_correlation(arr, arr, 1e-6, 1e-6, subtract_mean=False)

        assert numpy.all(frc.pixels_per_ring > 0)

    def test_raises_on_shape_mismatch(self):
        a = numpy.zeros((8, 8), dtype=complex)
        b = numpy.zeros((8, 16), dtype=complex)

        with pytest.raises(ValueError, match='shape'):
            compute_fourier_ring_correlation(a, b, 1e-6, 1e-6)

    def test_raises_on_non_2d_input(self):
        a = numpy.zeros(8, dtype=complex)
        b = numpy.zeros(8, dtype=complex)

        with pytest.raises(ValueError, match='2D'):
            compute_fourier_ring_correlation(a, b, 1e-6, 1e-6)

        a3 = numpy.zeros((4, 4, 4), dtype=complex)
        with pytest.raises(ValueError, match='2D'):
            compute_fourier_ring_correlation(a3, a3, 1e-6, 1e-6)

    def test_pixel_geometry_affects_frequency_scale(self):
        rng = numpy.random.default_rng(6)
        arr = rng.standard_normal((16, 16)).astype(complex)

        frc_small = compute_fourier_ring_correlation(arr, arr, 1e-6, 1e-6)
        frc_big = compute_fourier_ring_correlation(arr, arr, 2e-6, 2e-6)

        # Doubling pixel size halves the FFT frequency step.
        numpy.testing.assert_allclose(
            frc_big.spatial_frequency_per_m, 0.5 * frc_small.spatial_frequency_per_m
        )

    def test_uncorrelated_rings_fluctuate_about_zero(self):
        # The signed-real-part numerator is the statistic the van Heel/Schatz
        # threshold curve was derived for: on uncorrelated rings it is centred
        # on zero with standard deviation 1/sqrt(2N).
        rng = numpy.random.default_rng(11)
        shape = (96, 96)
        a = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
        b = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)

        frc = compute_fourier_ring_correlation(
            a, b, 1e-6, 1e-6, window=ApodizationWindow.NONE, subtract_mean=False
        )

        sampled = frc.pixels_per_ring >= 32
        correlation = frc.correlation[sampled]
        expected_std = 1.0 / numpy.sqrt(2.0 * frc.pixels_per_ring[sampled])

        assert numpy.all(numpy.abs(correlation) < 6.0 * expected_std)
        assert abs(correlation.mean()) < 3.0 * expected_std.mean() / numpy.sqrt(sampled.sum())

    def test_modulus_numerator_would_be_positively_biased(self):
        # Evidence that the signed numerator is a correction, not a taste: the
        # modulus |sum F1 conj(F2)| of the same uncorrelated ring sits near
        # 0.886 / sqrt(N) instead of zero, which reads as resolution.
        num_realizations = 64
        shape = (64, 64)
        frequency = numpy.fft.fftfreq(shape[0])
        radius = numpy.hypot(frequency[:, None], frequency[None, :])
        ring = (radius >= 20.0 / shape[0]) & (radius < 21.0 / shape[0])
        num_pixels = int(ring.sum())

        signed = numpy.empty(num_realizations)
        modulus = numpy.empty(num_realizations)

        for realization in range(num_realizations):
            rng = numpy.random.default_rng(realization)
            fa = numpy.fft.fft2(rng.standard_normal(shape) + 1j * rng.standard_normal(shape))[ring]
            fb = numpy.fft.fft2(rng.standard_normal(shape) + 1j * rng.standard_normal(shape))[ring]
            cross = numpy.sum(fa * numpy.conj(fb))
            denominator = numpy.sqrt(numpy.sum(numpy.abs(fa) ** 2) * numpy.sum(numpy.abs(fb) ** 2))
            signed[realization] = cross.real / denominator
            modulus[realization] = numpy.abs(cross) / denominator

        null_bias = 0.886 / numpy.sqrt(num_pixels)
        assert abs(signed.mean()) < 0.4 * null_bias
        # A Rayleigh modulus has CV 0.52, so 64 realizations give the mean to 0.065.
        assert modulus.mean() == pytest.approx(null_bias, rel=0.25)

    def test_apodization_suppresses_shared_edge_leakage(self):
        # Both images carry the same linear gradient, which is discontinuous at
        # the array wrap. Its leakage is shared, so it correlates the two images
        # at every frequency until the taper removes the discontinuity.
        rng = numpy.random.default_rng(13)
        shape = (64, 64)
        row, column = numpy.mgrid[0 : shape[0], 0 : shape[1]]
        gradient = (column + 2.0 * row).astype(complex)
        a = gradient + 20.0 * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
        b = gradient + 20.0 * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))

        plain = compute_fourier_ring_correlation(a, b, 1e-6, 1e-6, window=ApodizationWindow.NONE)
        tapered = compute_fourier_ring_correlation(a, b, 1e-6, 1e-6, taper_fraction=0.5)

        high = plain.spatial_frequency_per_m > 0.5 * plain.spatial_frequency_per_m.max()
        assert numpy.nanmean(tapered.correlation[high]) < numpy.nanmean(plain.correlation[high])

    def test_anisotropic_pixels_stop_at_the_inscribed_nyquist(self):
        rng = numpy.random.default_rng(14)
        arr = rng.standard_normal((32, 32)).astype(complex)
        pixel_width_m, pixel_height_m = 1e-6, 2e-6

        frc = compute_fourier_ring_correlation(arr, arr, pixel_width_m, pixel_height_m)

        inscribed_nyquist_per_m = min(0.5 / pixel_height_m, 0.5 / pixel_width_m)
        assert frc.spatial_frequency_per_m[-1] == pytest.approx(inscribed_nyquist_per_m)

    def test_num_bins_sets_the_ring_count(self):
        rng = numpy.random.default_rng(15)
        arr = rng.standard_normal((32, 32)).astype(complex)

        frc = compute_fourier_ring_correlation(arr, arr, 1e-6, 1e-6, num_bins=10)

        assert frc.correlation.size == 10
        assert frc.spatial_frequency_per_m[-1] == pytest.approx(0.9 * 0.5 / 1e-6)

    def test_correlation_stays_within_unit_interval(self):
        rng = numpy.random.default_rng(16)
        shape = (48, 48)
        a = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
        b = -a

        frc = compute_fourier_ring_correlation(a, b, 1e-6, 1e-6)

        finite = numpy.isfinite(frc.correlation)
        assert numpy.all(frc.correlation[finite] >= -1.0)
        assert numpy.all(frc.correlation[finite] <= 1.0)
        numpy.testing.assert_allclose(frc.correlation[finite], -1.0, atol=1e-12)


def _band_limited_image(shape: tuple[int, int], seed: int, cutoff: float) -> numpy.ndarray:
    """A smooth periodic complex field whose spectrum vanishes outside ``cutoff``."""
    rng = numpy.random.default_rng(seed)
    ky = numpy.fft.fftfreq(shape[0])
    kx = numpy.fft.fftfreq(shape[1])
    radius = numpy.hypot(ky[:, None], kx[None, :])
    spectrum = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    spectrum[radius > cutoff] = 0.0
    spectrum[0, 0] = 0.0
    return numpy.fft.ifft2(spectrum)


class TestPowerSpectralDensity:
    def test_parseval_round_trip_on_a_band_limited_image(self):
        # Rings outside the inscribed Nyquist circle are dropped, so Parseval
        # can only be checked on an image whose energy lies inside it.
        shape = (64, 64)
        pixel_m = 1e-6
        image = _band_limited_image(shape, seed=21, cutoff=0.3)

        psd = compute_power_spectral_density(image, pixel_m, pixel_m, window=ApodizationWindow.NONE)

        populated = psd.pixels_per_ring > 0
        integrated = numpy.sum(
            psd.power_spectral_density_m2[populated] * psd.pixels_per_ring[populated]
        )
        expected = pixel_m * pixel_m * numpy.sum(numpy.abs(image - image.mean()) ** 2)
        assert integrated == pytest.approx(expected, rel=1e-9)

    def test_window_compensation_preserves_the_level(self):
        shape = (64, 64)
        pixel_m = 1e-6
        image = _band_limited_image(shape, seed=22, cutoff=0.3)

        plain = compute_power_spectral_density(
            image, pixel_m, pixel_m, window=ApodizationWindow.NONE
        )
        tapered = compute_power_spectral_density(image, pixel_m, pixel_m, taper_fraction=0.25)

        def integrate(psd):
            populated = psd.pixels_per_ring > 0
            return numpy.sum(
                psd.power_spectral_density_m2[populated] * psd.pixels_per_ring[populated]
            )

        # Normalized by the window power, the taper keeps the integral within a few percent.
        assert integrate(tapered) == pytest.approx(integrate(plain), rel=0.05)

    def test_white_noise_spectrum_is_flat(self):
        rng = numpy.random.default_rng(23)
        shape = (128, 128)
        noise = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)

        psd = compute_power_spectral_density(noise, 1e-6, 1e-6, window=ApodizationWindow.NONE)

        interior = psd.power_spectral_density_m2[8:-8]
        assert numpy.nanstd(interior) / numpy.nanmean(interior) < 0.2

    def test_sinusoid_peaks_in_its_own_ring(self):
        shape = (64, 64)
        pixel_m = 1e-6
        num_cycles = 8
        column = numpy.arange(shape[1])
        image = numpy.exp(TWO_PI_J * num_cycles * column / shape[1]) * numpy.ones((shape[0], 1))

        psd = compute_power_spectral_density(image, pixel_m, pixel_m, window=ApodizationWindow.NONE)

        assert int(numpy.nanargmax(psd.power_spectral_density_m2)) == num_cycles


def _make_illumination_map(photon_number: numpy.ndarray) -> IlluminationMap:
    return IlluminationMap(
        photon_number=photon_number,
        photon_flux_per_s=1.0e9,
        photon_energy_J=1.6e-15,
        exposure_time_s=1.0,
        mass_attenuation_m2_per_kg=1.0,
        pixel_geometry=PixelGeometry(width_m=1e-6, height_m=1e-6),
        center=ObjectCenter(x_m=0.0, y_m=0.0),
    )


class TestIlluminationScoringRegion:
    def test_region_tracks_the_illuminated_rectangle(self):
        photon_number = numpy.zeros((32, 40))
        photon_number[6:26, 10:34] = 100.0

        region = compute_illumination_scoring_region(
            _make_illumination_map(photon_number), (32, 40)
        )

        assert (region.row_begin, region.row_end) == (6, 26)
        assert (region.column_begin, region.column_end) == (10, 34)
        assert region.weights.shape == (20, 24)

    def test_roundoff_does_not_count_as_illumination(self):
        # The rim sits just under half the illuminated mean; counting the round-off a
        # Fourier shift leaves on the empty canvas would halve that mean and admit it.
        photon_number = numpy.full((32, 32), 1.0e-14)
        photon_number[4:28, 4:28] = 30.0
        photon_number[8:24, 8:24] = 100.0

        region = compute_illumination_scoring_region(
            _make_illumination_map(photon_number), (32, 32), taper_fraction=0.0
        )

        assert (region.row_begin, region.row_end) == (8, 24)
        assert (region.column_begin, region.column_end) == (8, 24)

    def test_erosion_pulls_the_boundary_inward(self):
        photon_number = numpy.zeros((32, 32))
        photon_number[4:28, 4:28] = 100.0

        region = compute_illumination_scoring_region(
            _make_illumination_map(photon_number), (32, 32), erosion_px=3
        )

        assert region.height_px == 24 - 2 * 3
        assert region.width_px == 24 - 2 * 3

    def test_crop_cuts_to_the_rectangle(self):
        photon_number = numpy.zeros((16, 16))
        photon_number[2:12, 3:13] = 50.0
        region = compute_illumination_scoring_region(
            _make_illumination_map(photon_number), (16, 16)
        )
        array = numpy.arange(256, dtype=float).reshape(16, 16)

        numpy.testing.assert_array_equal(region.crop(array), array[2:12, 3:13])
        assert region.weights.shape == (region.height_px, region.width_px)

    def test_crop_rejects_a_mismatched_shape(self):
        photon_number = numpy.zeros((16, 16))
        photon_number[2:12, 3:13] = 50.0
        region = compute_illumination_scoring_region(
            _make_illumination_map(photon_number), (16, 16)
        )

        with pytest.raises(ValueError, match='same shape'):
            region.crop(numpy.zeros((8, 8)))

    def test_raises_when_erosion_consumes_the_mask(self):
        photon_number = numpy.zeros((16, 16))
        photon_number[6:10, 6:10] = 100.0

        with pytest.raises(ValueError, match='degenerate'):
            compute_illumination_scoring_region(
                _make_illumination_map(photon_number), (16, 16), erosion_px=5
            )

    def test_raises_when_the_illuminated_patch_is_tiny(self):
        photon_number = numpy.zeros((32, 32))
        photon_number[10:14, 10:14] = 100.0

        with pytest.raises(ValueError, match='degenerate'):
            compute_illumination_scoring_region(_make_illumination_map(photon_number), (32, 32))

    def test_raises_on_a_dark_illumination_map(self):
        with pytest.raises(ValueError, match='no photons'):
            compute_illumination_scoring_region(
                _make_illumination_map(numpy.zeros((16, 16))), (16, 16)
            )

    def test_raises_when_the_map_is_smaller_than_the_object(self):
        photon_number = numpy.ones((8, 8))

        with pytest.raises(ValueError, match='smaller'):
            compute_illumination_scoring_region(_make_illumination_map(photon_number), (16, 16))


class TestFourierRingCorrelationResolution:
    def test_returns_nan_when_never_crosses(self):
        frc = _make_frc([1.0, 0.9, 0.8])
        assert numpy.isnan(frc.get_resolution_m(0.5))

    def test_returns_nan_when_crosses_at_dc(self):
        # correlation[0] < threshold → first crossing is at DC (freq=0) → nan.
        frc = _make_frc([0.0, 0.8, 0.4])
        assert numpy.isnan(frc.get_resolution_m(0.5))

    def test_no_interpolation_when_previous_bin_only_touches_threshold(self):
        # diff at prev bin is exactly 0 → use freq[first], don't interpolate.
        frc = _make_frc([1.0, 0.5, 0.0])
        # freq = [0, 1, 2] → resolution = 1 / freq[2] = 0.5
        assert frc.get_resolution_m(0.5) == pytest.approx(0.5)

    def test_linear_interpolation_between_bins(self):
        # correlation = [1.0, 0.8, 0.2], threshold = 0.5, freq = [0, 1, 2]
        # diff = [0.5, 0.3, -0.3] → first=2, prev diff=0.3>0, interpolate
        # alpha = 0.3 / (0.3 - (-0.3)) = 0.5 → crossing = 1 + 0.5*(2-1) = 1.5
        # resolution = 1 / 1.5
        frc = _make_frc([1.0, 0.8, 0.2])
        assert frc.get_resolution_m(0.5) == pytest.approx(1.0 / 1.5)

    def test_skips_nan_bins(self):
        # NaN at bin 1 must be ignored; first valid below-threshold bin is 3.
        frc = _make_frc([1.0, float('nan'), 0.8, 0.2])
        # finite[2] is True, diff[2] = 0.3 > 0 → interpolate between 2 and 3.
        # alpha = 0.3 / (0.3 - (-0.3)) = 0.5 → crossing = 2.5
        assert frc.get_resolution_m(0.5) == pytest.approx(1.0 / 2.5)

    def test_skips_nan_bin_when_directly_before_crossing(self):
        # NaN at bin 2 means we can't interpolate across it → use freq[first].
        frc = _make_frc([1.0, 0.8, float('nan'), 0.2])
        # below = [3], finite[2] = False → no interpolation → freq[3] = 3
        assert frc.get_resolution_m(0.5) == pytest.approx(1.0 / 3.0)


class TestBitThresholdResolution:
    HALF_BIT_SIGMA = 0.5 * (numpy.sqrt(2.0) - 1.0)
    HALF_BIT_ASYMPTOTE = HALF_BIT_SIGMA / (HALF_BIT_SIGMA + 1.0)
    ONE_BIT_ASYMPTOTE = 0.5 / 1.5

    def test_half_bit_threshold_at_n1_equals_one(self):
        # DC bin always has 1 pixel; FRC of an array with itself equals 1 there.
        # The threshold curve also evaluates to 1 at N=1, so diff=0 and the
        # code must NOT linearly interpolate a spurious resolution.
        frc = _make_frc(
            [1.0, 0.9, 0.8],
            pixels_per_ring=[1, 10_000, 10_000],
        )
        # 0.9 and 0.8 are both well above the asymptote (~0.172), so resolution
        # should be nan (never crosses).
        assert numpy.isnan(frc.get_resolution_m_at_bit_threshold(0.5))

    def test_half_bit_threshold_asymptote(self):
        # With huge N the per-bin threshold ≈ HALF_BIT_ASYMPTOTE (~0.172).
        # correlation crosses between bin 1 (0.5) and bin 2 (0.0).
        frc = _make_frc(
            [1.0, 0.5, 0.0],
            pixels_per_ring=[1, 10_000, 10_000],
        )
        resolution = frc.get_resolution_m_at_bit_threshold(0.5)
        # crossing should be between freq=1 and freq=2, so resolution in (0.5, 1).
        assert 0.5 < resolution < 1.0

    def test_one_bit_threshold_asymptote(self):
        # 1-bit asymptote = 1/3. correlation crosses between bin 1 (0.5>1/3)
        # and bin 2 (0.2<1/3).
        frc = _make_frc(
            [1.0, 0.5, 0.2],
            pixels_per_ring=[1, 10_000, 10_000],
        )
        resolution = frc.get_resolution_m_at_bit_threshold(1.0)
        assert 0.5 < resolution < 1.0

    def test_returns_nan_when_always_above_threshold(self):
        frc = _make_frc(
            [1.0, 0.99, 0.98],
            pixels_per_ring=[1, 10_000, 10_000],
        )
        assert numpy.isnan(frc.get_resolution_m_at_bit_threshold(0.5))
        assert numpy.isnan(frc.get_resolution_m_at_bit_threshold(1.0))

    def test_handles_zero_pixels_per_ring(self):
        # First two bins have N=0 → threshold is NaN → those bins are skipped.
        # Bin 2 has N=4: half-bit threshold ≈ 0.699, correlation 0.0 < 0.699,
        # so crossing falls at freq[2] (no interp because bin 1 is NaN).
        frc = _make_frc(
            [1.0, 1.0, 0.0],
            pixels_per_ring=[0, 0, 4],
        )
        assert frc.get_resolution_m_at_bit_threshold(0.5) == pytest.approx(0.5)

    def test_round_trip_two_noisy_copies(self):
        # Standard FRC use case: two independent noisy realisations of the same
        # image, where the underlying signal has a smooth low-pass spectrum.
        # The shared low-frequency content dominates near DC (FRC ≈ 1) and the
        # noise dominates near Nyquist (FRC ≈ 0), so the half-bit threshold is
        # crossed somewhere in between.
        rng = numpy.random.default_rng(7)
        shape = (64, 64)
        pixel_size_m = 1e-6
        ky = numpy.fft.fftfreq(shape[0])
        kx = numpy.fft.fftfreq(shape[1])
        radius = numpy.hypot(ky[:, None], kx[None, :])

        spectrum = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
        spectrum *= numpy.exp(-((radius / 0.15) ** 2) / 2.0)
        image = numpy.fft.ifft2(spectrum)

        noise_scale = 0.05 * numpy.abs(image).max()
        noisy_a = image + noise_scale * (
            rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
        )
        noisy_b = image + noise_scale * (
            rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
        )

        frc = compute_fourier_ring_correlation(noisy_a, noisy_b, pixel_size_m, pixel_size_m)
        resolution = frc.get_resolution_m_at_bit_threshold(0.5)

        nyquist_resolution_m = 2.0 * pixel_size_m
        max_resolvable_m = shape[0] * pixel_size_m
        assert numpy.isfinite(resolution)
        assert nyquist_resolution_m < resolution < max_resolvable_m


class TestBitThresholdCurve:
    def test_half_bit_curve_asymptote_at_large_n(self):
        # With huge pixels_per_ring the per-bin threshold tends to
        # HALF_BIT_ASYMPTOTE (~0.172) — same constant guarded by the existing
        # resolution tests above. The 1/sqrt(N) correction at N=1e6 is ~1e-3.
        frc = _make_frc([1.0, 0.5, 0.0], pixels_per_ring=[1, 1_000_000, 1_000_000])
        curve = frc.get_bit_threshold_curve(0.5)
        numpy.testing.assert_allclose(
            curve[1:], TestBitThresholdResolution.HALF_BIT_ASYMPTOTE, atol=2e-3
        )

    def test_one_bit_curve_asymptote_at_large_n(self):
        frc = _make_frc([1.0, 0.5, 0.2], pixels_per_ring=[1, 1_000_000, 1_000_000])
        curve = frc.get_bit_threshold_curve(1.0)
        numpy.testing.assert_allclose(
            curve[1:], TestBitThresholdResolution.ONE_BIT_ASYMPTOTE, atol=2e-3
        )

    def test_zero_pixels_per_ring_gives_nan(self):
        frc = _make_frc([1.0, 1.0, 0.0], pixels_per_ring=[0, 0, 4])
        curve = frc.get_bit_threshold_curve(0.5)
        assert numpy.isnan(curve[0])
        assert numpy.isnan(curve[1])
        assert numpy.isfinite(curve[2])

    def test_output_shape_matches_correlation(self):
        frc = _make_frc([1.0, 0.5, 0.2, 0.0])
        assert frc.get_bit_threshold_curve().shape == frc.correlation.shape


class TestSpectralSignalToNoiseRatio:
    def test_half_correlation_gives_snr_of_two(self):
        # SSNR = 2 * 0.5 / (1 - 0.5) = 2
        frc = _make_frc([0.5, 0.5, 0.5])
        numpy.testing.assert_allclose(frc.get_spectral_signal_to_noise_ratio(), 2.0)

    def test_unit_correlation_gives_positive_infinity(self):
        # FRC == 1 makes the denominator vanish → +inf.
        frc = _make_frc([1.0, 0.5, 0.0])
        ssnr = frc.get_spectral_signal_to_noise_ratio()
        assert numpy.isposinf(ssnr[0])
        assert ssnr[1] == pytest.approx(2.0)
        assert ssnr[2] == pytest.approx(0.0)

    def test_zero_correlation_gives_zero_snr(self):
        frc = _make_frc([0.0, 0.0])
        numpy.testing.assert_allclose(frc.get_spectral_signal_to_noise_ratio(), 0.0)

    def test_negative_correlation_is_clipped_to_zero(self):
        # Anti-correlation from noise is not a physical signal.
        frc = _make_frc([-0.3, -0.1, 0.5])
        ssnr = frc.get_spectral_signal_to_noise_ratio()
        assert ssnr[0] == pytest.approx(0.0)
        assert ssnr[1] == pytest.approx(0.0)
        assert ssnr[2] == pytest.approx(2.0)

    def test_nan_propagates(self):
        frc = _make_frc([1.0, float('nan'), 0.5])
        ssnr = frc.get_spectral_signal_to_noise_ratio()
        assert numpy.isposinf(ssnr[0])
        assert numpy.isnan(ssnr[1])
        assert ssnr[2] == pytest.approx(2.0)

    def test_output_shape_matches_correlation(self):
        frc = _make_frc([1.0, 0.5, 0.2, 0.0])
        assert frc.get_spectral_signal_to_noise_ratio().shape == frc.correlation.shape


class TestAreaUnderCurve:
    def test_constant_unit_frc_normalized_auc_is_one(self):
        # FRC ≡ 1 over freq = [0, 1, 2, 3] → AUC = 3, normalized = 1.
        frc = _make_frc([1.0, 1.0, 1.0, 1.0])
        assert frc.get_area_under_curve() == pytest.approx(1.0)
        assert frc.get_area_under_curve(normalize=False) == pytest.approx(3.0)

    def test_zero_frc_gives_zero_auc(self):
        frc = _make_frc([0.0, 0.0, 0.0])
        assert frc.get_area_under_curve() == pytest.approx(0.0)
        assert frc.get_area_under_curve(normalize=False) == pytest.approx(0.0)

    def test_triangular_ramp_normalized_auc_is_one_half(self):
        # FRC = 1 - f/(N-1) on freq = [0, 1, 2, 3] → AUC = 1.5, normalized = 0.5.
        frc = _make_frc([1.0, 2.0 / 3.0, 1.0 / 3.0, 0.0])
        assert frc.get_area_under_curve() == pytest.approx(0.5)
        assert frc.get_area_under_curve(normalize=False) == pytest.approx(1.5)

    def test_max_frequency_clips_integration_domain(self):
        # Whole curve: freq = [0..4], FRC ≡ 1 → AUC = 4. Clipping to 2.0 → AUC = 2.
        frc = _make_frc([1.0, 1.0, 1.0, 1.0, 1.0])
        assert frc.get_area_under_curve(normalize=False, max_frequency_per_m=2.0) == pytest.approx(
            2.0
        )
        assert frc.get_area_under_curve(max_frequency_per_m=2.0) == pytest.approx(1.0)

    def test_nan_bins_excluded(self):
        # Drop the bin at freq=1 → integrate over freq = [0, 2, 3].
        # Trapezoid on a constant FRC = 1 still gives span = 3, normalized = 1.
        frc = _make_frc([1.0, float('nan'), 1.0, 1.0])
        assert frc.get_area_under_curve(normalize=False) == pytest.approx(3.0)
        assert frc.get_area_under_curve() == pytest.approx(1.0)

    def test_fewer_than_two_finite_points_returns_nan(self):
        frc = _make_frc([1.0, float('nan'), float('nan')])
        assert numpy.isnan(frc.get_area_under_curve())
        assert numpy.isnan(frc.get_area_under_curve(normalize=False))

    def test_zero_span_returns_nan(self):
        # Clipping to a max below the second frequency leaves a single point.
        frc = _make_frc([1.0, 1.0, 1.0])
        assert numpy.isnan(frc.get_area_under_curve(max_frequency_per_m=0.5))


class TestAverageSignalToNoiseRatio:
    def test_constant_half_correlation_averages_to_two(self):
        frc = _make_frc([0.5, 0.5, 0.5])
        assert frc.get_average_signal_to_noise_ratio() == pytest.approx(2.0)

    def test_infinite_ssnr_bins_excluded(self):
        # FRC == 1 at bin 0 → +inf SSNR there; should be dropped from the mean.
        # Remaining bin has FRC = 0.5 → SSNR = 2.
        frc = _make_frc([1.0, 0.5])
        assert frc.get_average_signal_to_noise_ratio() == pytest.approx(2.0)

    def test_all_nan_returns_nan(self):
        frc = _make_frc([float('nan'), float('nan')])
        assert numpy.isnan(frc.get_average_signal_to_noise_ratio())

    def test_all_infinite_returns_nan(self):
        # Every FRC == 1 → every SSNR is +inf → no finite bins.
        frc = _make_frc([1.0, 1.0])
        assert numpy.isnan(frc.get_average_signal_to_noise_ratio())


class TestSpectralSNRConvention:
    def test_default_is_half_split(self):
        assert _make_frc([0.5]).convention is SpectralSNRConvention.HALF_SPLIT
        arr = numpy.random.default_rng(0).standard_normal((16, 16)) + 0j
        frc = compute_fourier_ring_correlation(arr, arr, 1e-6, 1e-6)
        assert frc.convention is SpectralSNRConvention.HALF_SPLIT

    def test_repeat_halves_the_snr_of_half_split(self):
        # A repeat pair reports one image, not the average of two: F / (1 - F).
        half_split = _make_frc([0.5, 0.2, 0.0])
        repeat = replace(half_split, convention=SpectralSNRConvention.REPEAT)
        numpy.testing.assert_allclose(
            repeat.get_spectral_signal_to_noise_ratio(),
            0.5 * half_split.get_spectral_signal_to_noise_ratio(),
        )
        assert repeat.get_average_signal_to_noise_ratio() == pytest.approx(
            0.5 * half_split.get_average_signal_to_noise_ratio()
        )

    def test_repeat_threshold_inverts_to_snr_over_snr_plus_one(self):
        # SSNR = 2 inverts to FRC = 2 / (2 + 1) under the repeat convention.
        frc = replace(_make_frc([1.0, 0.8, 0.5, 0.2]), convention=SpectralSNRConvention.REPEAT)
        assert frc.get_resolution_m_at_signal_to_noise_threshold(2.0) == pytest.approx(
            frc.get_resolution_m(2.0 / 3.0)
        )

    def test_compute_records_the_convention_without_changing_the_correlation(self):
        rng = numpy.random.default_rng(1)
        a = rng.standard_normal((32, 32)) + 1j * rng.standard_normal((32, 32))
        b = a + 0.5 * (rng.standard_normal((32, 32)) + 1j * rng.standard_normal((32, 32)))
        half_split = compute_fourier_ring_correlation(a, b, 1e-6, 1e-6)
        repeat = compute_fourier_ring_correlation(
            a, b, 1e-6, 1e-6, convention=SpectralSNRConvention.REPEAT
        )
        assert repeat.convention is SpectralSNRConvention.REPEAT
        numpy.testing.assert_array_equal(repeat.correlation, half_split.correlation)


class TestResolutionAtSignalToNoiseThreshold:
    def test_snr_two_matches_frc_threshold_one_half(self):
        # SSNR = 2 inverts to FRC = 2 / (2 + 2) = 0.5.
        frc = _make_frc([1.0, 0.8, 0.2])
        snr_resolution = frc.get_resolution_m_at_signal_to_noise_threshold(2.0)
        frc_resolution = frc.get_resolution_m(0.5)
        assert snr_resolution == pytest.approx(frc_resolution)

    def test_snr_zero_matches_frc_threshold_zero(self):
        frc = _make_frc([1.0, 0.5, -0.1])
        snr_resolution = frc.get_resolution_m_at_signal_to_noise_threshold(0.0)
        frc_resolution = frc.get_resolution_m(0.0)
        # Both reach the same below-threshold bin.
        assert (numpy.isnan(snr_resolution) and numpy.isnan(frc_resolution)) or (
            snr_resolution == pytest.approx(frc_resolution)
        )

    def test_negative_snr_raises(self):
        frc = _make_frc([1.0, 0.5, 0.0])
        with pytest.raises(ValueError, match='non-negative'):
            frc.get_resolution_m_at_signal_to_noise_threshold(-1.0)

    def test_round_trip_two_noisy_copies(self):
        # On a realistic noisy spectrum, the SNR=2 resolution should land
        # between Nyquist and the full image span — the same window as the
        # half-bit resolution in the existing round-trip test.
        rng = numpy.random.default_rng(7)
        shape = (64, 64)
        pixel_size_m = 1e-6
        ky = numpy.fft.fftfreq(shape[0])
        kx = numpy.fft.fftfreq(shape[1])
        radius = numpy.hypot(ky[:, None], kx[None, :])

        spectrum = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
        spectrum *= numpy.exp(-((radius / 0.15) ** 2) / 2.0)
        image = numpy.fft.ifft2(spectrum)

        noise_scale = 0.05 * numpy.abs(image).max()
        noisy_a = image + noise_scale * (
            rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
        )
        noisy_b = image + noise_scale * (
            rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
        )

        frc = compute_fourier_ring_correlation(noisy_a, noisy_b, pixel_size_m, pixel_size_m)
        resolution = frc.get_resolution_m_at_signal_to_noise_threshold(2.0)

        nyquist_resolution_m = 2.0 * pixel_size_m
        max_resolvable_m = shape[0] * pixel_size_m
        assert numpy.isfinite(resolution)
        assert nyquist_resolution_m < resolution < max_resolvable_m


class TestComputeRootMeanSquareError:
    def test_identical_arrays_give_zero(self) -> None:
        rng = numpy.random.default_rng(0)
        arr = rng.standard_normal((8, 12)) + 1j * rng.standard_normal((8, 12))
        assert compute_root_mean_square_error(arr, arr) == pytest.approx(0.0)

    def test_constant_offset_matches_hand_computed(self) -> None:
        reference = numpy.zeros((4, 4), dtype=numpy.float64)
        test = numpy.full((4, 4), 3.0)
        # |3 - 0| everywhere → RMSE = 3.
        assert compute_root_mean_square_error(reference, test) == pytest.approx(3.0)

    def test_complex_uses_modulus_not_real_part(self) -> None:
        # Pure imaginary difference: real-part-only metric would give 0;
        # the modulus distance gives 2 everywhere → RMSE = 2.
        reference = numpy.zeros((4, 4), dtype=numpy.complex128)
        test = numpy.full((4, 4), 2j, dtype=numpy.complex128)
        assert compute_root_mean_square_error(reference, test) == pytest.approx(2.0)

    def test_raises_on_shape_mismatch(self) -> None:
        a = numpy.zeros((4, 4))
        b = numpy.zeros((4, 5))
        with pytest.raises(ValueError, match='shape'):
            compute_root_mean_square_error(a, b)


class TestComputeMeanAbsoluteError:
    def test_identical_arrays_give_zero(self) -> None:
        rng = numpy.random.default_rng(0)
        arr = rng.standard_normal((8, 12)) + 1j * rng.standard_normal((8, 12))
        assert compute_mean_absolute_error(arr, arr) == pytest.approx(0.0)

    def test_constant_offset_matches_hand_computed(self) -> None:
        reference = numpy.zeros((4, 4), dtype=numpy.float64)
        test = numpy.full((4, 4), -2.5)
        assert compute_mean_absolute_error(reference, test) == pytest.approx(2.5)

    def test_complex_uses_modulus(self) -> None:
        # 3 + 4j → modulus 5 → MAE 5.
        reference = numpy.zeros((4, 4), dtype=numpy.complex128)
        test = numpy.full((4, 4), 3.0 + 4.0j)
        assert compute_mean_absolute_error(reference, test) == pytest.approx(5.0)

    def test_raises_on_shape_mismatch(self) -> None:
        a = numpy.zeros((4, 4))
        b = numpy.zeros((4, 5))
        with pytest.raises(ValueError, match='shape'):
            compute_mean_absolute_error(a, b)


class TestComputeRFactor:
    def test_identical_arrays_give_zero(self) -> None:
        rng = numpy.random.default_rng(0)
        arr = rng.standard_normal((8, 12)) + 1j * rng.standard_normal((8, 12))
        assert compute_r_factor(arr, arr) == pytest.approx(0.0)

    def test_known_value_matches_hand_computed(self) -> None:
        # |ref| = 2 everywhere, |test - ref| = 1 everywhere
        #   → R = (1 * N) / (2 * N) = 0.5
        reference = numpy.full((4, 4), 2.0)
        test = numpy.full((4, 4), 3.0)
        assert compute_r_factor(reference, test) == pytest.approx(0.5)

    def test_complex_uses_modulus(self) -> None:
        # ref = 4 + 0j → |ref| = 4; diff = 3j → |diff| = 3 → R = 3/4 = 0.75
        reference = numpy.full((4, 4), 4.0 + 0.0j)
        test = numpy.full((4, 4), 4.0 + 3.0j)
        assert compute_r_factor(reference, test) == pytest.approx(0.75)

    def test_zero_reference_returns_nan(self) -> None:
        reference = numpy.zeros((4, 4), dtype=numpy.complex128)
        test = numpy.ones((4, 4), dtype=numpy.complex128)
        assert numpy.isnan(compute_r_factor(reference, test))

    def test_raises_on_shape_mismatch(self) -> None:
        a = numpy.zeros((4, 4))
        b = numpy.zeros((4, 5))
        with pytest.raises(ValueError, match='shape'):
            compute_r_factor(a, b)


_SKIMAGE_METRICS_PROBE = """
import sys

import ptychodus.api.analyze

print(sorted(name for name in sys.modules if name.startswith('skimage.metrics.')))
"""


def test_importing_the_metrics_loads_no_skimage_metrics_submodule() -> None:
    """skimage.metrics loads its submodules on first use, so importing the reports must not."""
    completed = subprocess.run(
        [sys.executable, '-c', _SKIMAGE_METRICS_PROBE],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == '[]'


class TestComputePeakSignalToNoiseRatio:
    def test_identical_arrays_give_positive_infinity(self) -> None:
        rng = numpy.random.default_rng(0)
        arr = rng.standard_normal((16, 16))
        assert numpy.isposinf(compute_peak_signal_to_noise_ratio(arr, arr))

    def test_known_value_matches_hand_computed(self) -> None:
        # reference = 0..15 reshaped, test differs by 1.0 everywhere.
        # MSE = 1.0; data_range inferred = 15 - 0 = 15.
        # PSNR = 20 * log10(15) ≈ 23.5218 dB.
        reference = numpy.arange(16, dtype=numpy.float64).reshape(4, 4)
        test = reference + 1.0
        psnr = compute_peak_signal_to_noise_ratio(reference, test)
        assert psnr == pytest.approx(20.0 * numpy.log10(15.0), rel=1e-9)

    def test_explicit_data_range_overrides_inferred(self) -> None:
        reference = numpy.arange(16, dtype=numpy.float64).reshape(4, 4)
        test = reference + 1.0
        # Same MSE = 1, but force data_range = 1 → PSNR = 0 dB.
        psnr = compute_peak_signal_to_noise_ratio(reference, test, data_range=1.0)
        assert psnr == pytest.approx(0.0, abs=1e-12)

    def test_raises_on_shape_mismatch(self) -> None:
        a = numpy.zeros((4, 4))
        b = numpy.zeros((4, 5))
        with pytest.raises(ValueError, match='shape'):
            compute_peak_signal_to_noise_ratio(a, b)


class TestComputeStructuralSimilarity:
    def test_identical_arrays_give_one(self) -> None:
        rng = numpy.random.default_rng(0)
        arr = rng.standard_normal((32, 32))
        assert compute_structural_similarity(arr, arr) == pytest.approx(1.0)

    def test_uncorrelated_random_arrays_score_low(self) -> None:
        rng = numpy.random.default_rng(1)
        a = rng.standard_normal((64, 64))
        b = rng.standard_normal((64, 64))
        assert compute_structural_similarity(a, b) < 0.3

    def test_explicit_data_range_is_honored(self) -> None:
        # Same inputs, different data_range → SSIM changes (the regularization
        # constants C1 and C2 in scikit-image scale with data_range).
        rng = numpy.random.default_rng(2)
        a = rng.standard_normal((32, 32))
        b = a + 0.05 * rng.standard_normal((32, 32))
        ssim_small = compute_structural_similarity(a, b, data_range=1.0)
        ssim_large = compute_structural_similarity(a, b, data_range=100.0)
        assert ssim_small != pytest.approx(ssim_large)

    def test_raises_on_shape_mismatch(self) -> None:
        a = numpy.zeros((8, 8))
        b = numpy.zeros((8, 9))
        with pytest.raises(ValueError, match='shape'):
            compute_structural_similarity(a, b)


class TestComputeNormalizedMutualInformation:
    def test_identical_arrays_give_two(self) -> None:
        rng = numpy.random.default_rng(0)
        arr = rng.standard_normal((32, 32))
        assert compute_normalized_mutual_information(arr, arr) == pytest.approx(2.0)

    def test_uncorrelated_random_arrays_score_near_one(self) -> None:
        rng = numpy.random.default_rng(1)
        a = rng.standard_normal((128, 128))
        b = rng.standard_normal((128, 128))
        nmi = compute_normalized_mutual_information(a, b)
        # The 100-bin histogram estimate lifts independent 128x128 arrays to about 1.02.
        assert nmi == pytest.approx(1.0, abs=0.05)

    def test_invariant_to_affine_remapping(self) -> None:
        # NMI's signature property vs SSIM/PSNR: an affine intensity remap of
        # `test` leaves the joint-histogram structure intact (same per-axis
        # bin partition) so the score should be essentially unchanged.
        rng = numpy.random.default_rng(2)
        reference = rng.standard_normal((64, 64))
        test = reference + 0.1 * rng.standard_normal((64, 64))
        nmi_raw = compute_normalized_mutual_information(reference, test)
        nmi_scaled = compute_normalized_mutual_information(reference, 3.0 * test + 5.0)
        assert nmi_scaled == pytest.approx(nmi_raw, rel=1e-6)

    @pytest.mark.filterwarnings('error')
    def test_reference_constant_to_rounding_is_constant(self) -> None:
        # A pure-phase object's amplitude in single precision varies only by rounding,
        # a few ULPs, which collapses every histogram bin.
        rng = numpy.random.default_rng(4)
        phase = 0.3 * rng.standard_normal((64, 64))
        amplitude = numpy.abs(numpy.exp(1j * phase).astype(numpy.complex64))
        assert numpy.ptp(amplitude) > 0.0
        assert numpy.isnan(compute_normalized_mutual_information(amplitude, amplitude))

    def test_floor_is_relative_to_the_reference_magnitude(self) -> None:
        rng = numpy.random.default_rng(5)
        arr = 1e-9 * rng.standard_normal((32, 32))
        assert compute_normalized_mutual_information(arr, arr) == pytest.approx(2.0)

    def test_explicit_bins_is_honored(self) -> None:
        rng = numpy.random.default_rng(3)
        a = rng.standard_normal((32, 32))
        b = a + 0.05 * rng.standard_normal((32, 32))
        nmi_few = compute_normalized_mutual_information(a, b, bins=8)
        nmi_many = compute_normalized_mutual_information(a, b, bins=256)
        assert nmi_few != pytest.approx(nmi_many)

    def test_raises_on_shape_mismatch(self) -> None:
        a = numpy.zeros((8, 8))
        b = numpy.zeros((8, 9))
        with pytest.raises(ValueError, match='shape'):
            compute_normalized_mutual_information(a, b)


_PIXEL_M = 1.0e-9
_OBJ_HEIGHT_PX = 32
_OBJ_WIDTH_PX = 40
_PROBE_HEIGHT_PX = 8
_PROBE_WIDTH_PX = 8


def _metadata() -> ProductMetadata:
    return ProductMetadata(
        name='test',
        comments='',
        detector_distance_m=1.0,
        photon_energy_eV=10_000.0,
        probe_photon_count=1.0,
        exposure_time_s=1.0,
        mass_attenuation_m2_per_kg=0.0,
        tomography_angle_deg=0.0,
    )


def _make_object(
    *,
    num_layers: int = 1,
    seed: int = 0,
    dtype: numpy.dtype = numpy.dtype(numpy.complex128),
    pixel_m: float = _PIXEL_M,
) -> Object:
    rng = numpy.random.default_rng(seed)
    real = rng.standard_normal((num_layers, _OBJ_HEIGHT_PX, _OBJ_WIDTH_PX))
    imag = rng.standard_normal((num_layers, _OBJ_HEIGHT_PX, _OBJ_WIDTH_PX))
    array = (real + 1j * imag).astype(dtype)
    return Object(
        array=array,
        pixel_geometry=PixelGeometry(width_m=pixel_m, height_m=pixel_m),
        center=ObjectCenter(x_m=0.0, y_m=0.0),
        layer_spacing_m=[1.0e-6] * (num_layers - 1),
    )


def _make_probes() -> ProbeEnsemble:
    rng = numpy.random.default_rng(1)
    shape = (1, 1, _PROBE_HEIGHT_PX, _PROBE_WIDTH_PX)
    array = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(numpy.complex128)
    return ProbeEnsemble(
        array=array,
        opr_weights=None,
        pixel_geometry=PixelGeometry(width_m=_PIXEL_M, height_m=_PIXEL_M),
    )


def _make_positions() -> ProbePositionSequence:
    points = [
        ProbePosition(index=i, x_m=x, y_m=y)
        for i, (x, y) in enumerate(
            [(0.0, 0.0), (3 * _PIXEL_M, -2 * _PIXEL_M), (-4 * _PIXEL_M, 1 * _PIXEL_M)]
        )
    ]
    return ProbePositionSequence(points)


def _make_product(
    *,
    num_layers: int = 1,
    seed: int = 0,
    dtype: numpy.dtype = numpy.dtype(numpy.complex128),
    pixel_m: float = _PIXEL_M,
) -> Product:
    return Product(
        metadata=_metadata(),
        probe_positions=_make_positions(),
        probes=_make_probes(),
        object_=_make_object(num_layers=num_layers, seed=seed, dtype=dtype, pixel_m=pixel_m),
        losses=[],
    )


def _apply_ambiguity_to_object(obj: Object, ambiguities: ReconstructionAmbiguities) -> Object:
    coords = obj.get_geometry().get_transverse_coordinates()
    ramp = (
        ambiguities.phase_ramp_x_rad_per_m * coords.x_m
        + ambiguities.phase_ramp_y_rad_per_m * coords.y_m
    )
    factor = ambiguities.object_scale_factor * numpy.exp(1j * (ambiguities.phase_offset_rad + ramp))
    new_array = obj.get_array().copy()
    new_array[0] = (new_array[0] * factor).astype(new_array.dtype)
    return Object(
        array=new_array,
        pixel_geometry=obj.get_pixel_geometry().copy(),
        center=obj.get_center().copy(),
        layer_spacing_m=list(obj.layer_spacing_m),
    )


class TestObjectComparison:
    def test_identical_products_yield_identity_ambiguities(self) -> None:
        product = _make_product()
        comparison = compute_object_comparison(reference=product, test=product)

        assert comparison.ambiguities.object_scale_factor == pytest.approx(1.0, abs=1e-10)
        assert comparison.ambiguities.phase_offset_rad == pytest.approx(0.0, abs=1e-10)
        # rad/m: against the 1e8 rad/m ramps the other tests apply, 1e-2 is roundoff.
        assert comparison.ambiguities.phase_ramp_x_rad_per_m == pytest.approx(0.0, abs=1e-2)
        assert comparison.ambiguities.phase_ramp_y_rad_per_m == pytest.approx(0.0, abs=1e-2)
        numpy.testing.assert_allclose(
            comparison.test_complex, comparison.reference_complex, rtol=1e-10, atol=1e-12
        )

    def test_pixel_geometry_passed_through(self) -> None:
        product = _make_product()
        comparison = compute_object_comparison(reference=product, test=product)
        assert comparison.pixel_geometry == PixelGeometry(width_m=_PIXEL_M, height_m=_PIXEL_M)

    def test_constant_phase_offset_recovered(self) -> None:
        reference = _make_product()
        applied = ReconstructionAmbiguities(
            object_scale_factor=1.0,
            phase_offset_rad=0.4,
            phase_ramp_x_rad_per_m=0.0,
            phase_ramp_y_rad_per_m=0.0,
        )
        perturbed = replace(
            reference, object_=_apply_ambiguity_to_object(reference.object_, applied)
        )

        comparison = compute_object_comparison(reference=reference, test=perturbed)

        assert comparison.ambiguities.phase_offset_rad == pytest.approx(0.4, abs=1e-6)
        numpy.testing.assert_allclose(
            comparison.test_complex,
            reference.object_.get_layers_flattened(),
            rtol=1e-8,
            atol=1e-10,
        )

    def test_scale_factor_recovered(self) -> None:
        reference = _make_product()
        applied = ReconstructionAmbiguities(
            object_scale_factor=2.5,
            phase_offset_rad=0.0,
            phase_ramp_x_rad_per_m=0.0,
            phase_ramp_y_rad_per_m=0.0,
        )
        perturbed = replace(
            reference, object_=_apply_ambiguity_to_object(reference.object_, applied)
        )

        comparison = compute_object_comparison(reference=reference, test=perturbed)

        assert comparison.ambiguities.object_scale_factor == pytest.approx(2.5, rel=1e-6)
        numpy.testing.assert_allclose(
            comparison.test_complex,
            reference.object_.get_layers_flattened(),
            rtol=1e-6,
            atol=1e-10,
        )

    def test_phase_ramp_recovered(self) -> None:
        reference = _make_product()
        applied = ReconstructionAmbiguities(
            object_scale_factor=1.0,
            phase_offset_rad=0.0,
            phase_ramp_x_rad_per_m=1.0e8,
            phase_ramp_y_rad_per_m=-2.0e8,
        )
        perturbed = replace(
            reference, object_=_apply_ambiguity_to_object(reference.object_, applied)
        )

        comparison = compute_object_comparison(reference=reference, test=perturbed)

        # The estimator works in the object array's intrinsic coordinate frame,
        # so recovered ramps should match the applied ramps to high precision.
        assert comparison.ambiguities.phase_ramp_x_rad_per_m == pytest.approx(1.0e8, rel=1e-6)
        assert comparison.ambiguities.phase_ramp_y_rad_per_m == pytest.approx(-2.0e8, rel=1e-6)
        numpy.testing.assert_allclose(
            comparison.test_complex,
            reference.object_.get_layers_flattened(),
            rtol=1e-6,
            atol=1e-8,
        )

    def test_sub_pixel_shift_recovered_on_interior(self) -> None:
        # Make a smooth band-limited reference so the shifted test object
        # matches the reference content well after re-registration. Pure noise
        # objects don't admit a clean sub-pixel shift recovery test because
        # phase_cross_correlation needs a structure to lock onto.
        rng = numpy.random.default_rng(7)
        ky = numpy.fft.fftfreq(_OBJ_HEIGHT_PX)
        kx = numpy.fft.fftfreq(_OBJ_WIDTH_PX)
        radius = numpy.hypot(ky[:, None], kx[None, :])
        spectrum = rng.standard_normal((_OBJ_HEIGHT_PX, _OBJ_WIDTH_PX)) + 1j * rng.standard_normal(
            (_OBJ_HEIGHT_PX, _OBJ_WIDTH_PX)
        )
        spectrum *= numpy.exp(-((radius / 0.15) ** 2) / 2.0)
        smooth = numpy.fft.ifft2(spectrum).astype(numpy.complex128)

        reference_obj = Object(
            array=smooth,
            pixel_geometry=PixelGeometry(width_m=_PIXEL_M, height_m=_PIXEL_M),
            center=ObjectCenter(x_m=0.0, y_m=0.0),
        )
        reference = Product(
            metadata=_metadata(),
            probe_positions=_make_positions(),
            probes=_make_probes(),
            object_=reference_obj,
            losses=[],
        )

        shift_dx, shift_dy = 0.37, -0.62
        shifted = fourier_shift_2d(reference_obj.get_array(), dx=shift_dx, dy=shift_dy)
        shifted_obj = Object(
            array=shifted,
            pixel_geometry=PixelGeometry(width_m=_PIXEL_M, height_m=_PIXEL_M),
            center=ObjectCenter(x_m=0.0, y_m=0.0),
        )
        test = replace(reference, object_=shifted_obj)

        comparison = compute_object_comparison(reference=reference, test=test)

        # Crop off a few pixels at every edge — the Fourier shift wraps content
        # there and re-aligning back doesn't fully undo the wrap. The remaining
        # residual is dominated by phase_cross_correlation's ~1/upsample_factor
        # quantization, so demand only that the recovered pair agrees to ~1e-3.
        margin = 4
        ref_inner = comparison.reference_complex[margin:-margin, margin:-margin]
        test_inner = comparison.test_complex[margin:-margin, margin:-margin]
        numpy.testing.assert_allclose(test_inner, ref_inner, atol=1e-3)

    def test_dtype_promotion_to_complex128(self) -> None:
        reference = _make_product(dtype=numpy.dtype(numpy.complex64), seed=0)
        test = _make_product(dtype=numpy.dtype(numpy.complex128), seed=0)

        comparison = compute_object_comparison(reference=reference, test=test)

        assert comparison.reference_complex.dtype == numpy.dtype(numpy.complex128)
        assert comparison.test_complex.dtype == numpy.dtype(numpy.complex128)

    def test_mismatched_shapes_are_trimmed_to_common_shape(self) -> None:
        """Mismatched shapes no longer raise; align_objects trims both to the common shape.

        Verifies the pixel-geometry-preserving trim of the reference plus the aligned test
        produces an ObjectComparison whose reference/test arrays share the min-in-each-axis
        shape and pixel grid.
        """
        reference = _make_product()
        # Center-crop the reference's own object array to build a mismatched-shape test object
        # that shares the pixel grid — non-zero content is required for the ambiguity fit.
        target_h = _OBJ_HEIGHT_PX - 2
        target_w = _OBJ_WIDTH_PX - 4
        ref_array = reference.object_.get_array()
        cropped_test_array = ref_array[..., 1 : 1 + target_h, 2 : 2 + target_w].copy()
        small_object = Object(
            array=cropped_test_array,
            pixel_geometry=PixelGeometry(width_m=_PIXEL_M, height_m=_PIXEL_M),
            center=ObjectCenter(x_m=0.0, y_m=0.0),
        )
        test = replace(reference, object_=small_object)

        comparison = compute_object_comparison(reference=reference, test=test)
        assert comparison.reference_complex.shape == (target_h, target_w)
        assert comparison.test_complex.shape == (target_h, target_w)

    def test_pixel_geometry_mismatch_raises(self) -> None:
        reference = _make_product()
        test = _make_product(pixel_m=2.0 * _PIXEL_M)

        with pytest.raises(ValueError, match='pixel geometry'):
            compute_object_comparison(reference=reference, test=test)

    def test_amplitude_and_phase_properties(self) -> None:
        product = _make_product()
        comparison = compute_object_comparison(reference=product, test=product)

        numpy.testing.assert_array_equal(
            comparison.reference_amplitude, numpy.absolute(comparison.reference_complex)
        )
        numpy.testing.assert_array_equal(
            comparison.test_amplitude, numpy.absolute(comparison.test_complex)
        )
        numpy.testing.assert_array_equal(
            comparison.reference_phase, numpy.angle(comparison.reference_complex)
        )
        numpy.testing.assert_array_equal(
            comparison.test_phase, numpy.angle(comparison.test_complex)
        )


def _replace_object_array(obj: Object, array: numpy.ndarray) -> Object:
    return Object(
        array=array,
        pixel_geometry=obj.get_pixel_geometry().copy(),
        center=obj.get_center().copy(),
        layer_spacing_m=list(obj.layer_spacing_m),
    )


class TestIlluminationWeightedAmbiguities:
    """Fit the ambiguities where the sample was scanned, not over the initializer border."""

    _ROWS = slice(6, 26)
    _COLUMNS = slice(8, 32)

    def _products(self) -> tuple[Product, Product, ReconstructionAmbiguities]:
        reference = _make_product()
        reference_array = numpy.ones((1, _OBJ_HEIGHT_PX, _OBJ_WIDTH_PX), dtype=complex)
        reference_array[0, self._ROWS, self._COLUMNS] = reference.object_.get_array()[
            0, self._ROWS, self._COLUMNS
        ]
        reference = replace(
            reference, object_=_replace_object_array(reference.object_, reference_array)
        )
        applied = ReconstructionAmbiguities(
            object_scale_factor=1.7,
            phase_offset_rad=0.3,
            phase_ramp_x_rad_per_m=1.0e8,
            phase_ramp_y_rad_per_m=-5.0e7,
        )
        # Only the scanned region carries the ambiguity; the border is the initializer,
        # identical in both products, as an unscanned region is.
        perturbed = _apply_ambiguity_to_object(reference.object_, applied).get_array()
        test_array = reference_array.copy()
        test_array[0, self._ROWS, self._COLUMNS] = perturbed[0, self._ROWS, self._COLUMNS]
        test = replace(reference, object_=_replace_object_array(reference.object_, test_array))
        return reference, test, applied

    def test_the_unscanned_border_biases_an_unweighted_estimate(self) -> None:
        reference, test, applied = self._products()

        estimate = compute_object_comparison(reference=reference, test=test).ambiguities

        # The border pulls the scale 32 % low; the weighted estimate below recovers it to 1e-6.
        assert estimate.object_scale_factor != pytest.approx(applied.object_scale_factor, rel=1e-2)

    def test_illumination_weights_recover_the_ambiguities(self) -> None:
        reference, test, applied = self._products()
        photon_number = numpy.zeros((_OBJ_HEIGHT_PX, _OBJ_WIDTH_PX))
        photon_number[self._ROWS, self._COLUMNS] = 100.0
        region = compute_illumination_scoring_region(
            _make_illumination_map(photon_number), (_OBJ_HEIGHT_PX, _OBJ_WIDTH_PX)
        )

        estimate = compute_object_comparison(
            reference=reference, test=test, weights=region.get_array_weights()
        ).ambiguities

        assert estimate.object_scale_factor == pytest.approx(applied.object_scale_factor, rel=1e-6)
        assert estimate.phase_offset_rad == pytest.approx(applied.phase_offset_rad, abs=1e-6)
        assert estimate.phase_ramp_x_rad_per_m == pytest.approx(
            applied.phase_ramp_x_rad_per_m, rel=1e-6
        )
        assert estimate.phase_ramp_y_rad_per_m == pytest.approx(
            applied.phase_ramp_y_rad_per_m, rel=1e-6
        )

    def test_array_weights_embed_the_region_in_place(self) -> None:
        photon_number = numpy.zeros((32, 40))
        photon_number[6:26, 10:34] = 100.0
        region = compute_illumination_scoring_region(
            _make_illumination_map(photon_number), (32, 40)
        )

        array_weights = region.get_array_weights()

        assert array_weights.shape == (32, 40)
        numpy.testing.assert_array_equal(region.crop(array_weights), region.weights)
        assert array_weights.sum() == pytest.approx(region.weights.sum())


_CMP_PROBE_PX = 32


def _structured_modes(num_modes: int, *, seed: int = 4) -> numpy.ndarray:
    """Smooth, structured, linearly independent modes on a half-integer centered grid."""
    rng = numpy.random.default_rng(seed)
    coordinate = numpy.arange(_CMP_PROBE_PX) - (_CMP_PROBE_PX - 1) / 2
    y, x = numpy.meshgrid(coordinate, coordinate, indexing='ij')
    envelope = numpy.exp(-(x**2 + y**2) / (2 * 5.0**2))
    modes = []

    for _ in range(num_modes):
        coefficients = rng.standard_normal(6) + 1j * rng.standard_normal(6)
        polynomial = sum(
            c * x**a * y**b / 5.0 ** (a + b)
            for c, (a, b) in zip(coefficients, [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)])
        )
        modes.append(envelope * polynomial)

    return numpy.stack(modes)


def _probe_product(modes: numpy.ndarray, *, opr_weights: numpy.ndarray | None = None) -> Product:
    array = modes if modes.ndim == 4 else modes[numpy.newaxis]
    return replace(
        _make_product(),
        probes=ProbeEnsemble(
            array=array.astype(numpy.complex128),
            opr_weights=opr_weights,
            pixel_geometry=PixelGeometry(width_m=_PIXEL_M, height_m=_PIXEL_M),
        ),
    )


class TestProbeComparison:
    @pytest.mark.parametrize('blank_is_reference', [False, True])
    def test_a_probe_with_no_power_is_refused_before_any_registration(
        self, blank_is_reference: bool
    ) -> None:
        """A run that has written nothing leaves an empty probe and object; registering
        either would warn that there is nothing to correlate before the refusal."""
        structured = _probe_product(_structured_modes(2))
        blank = replace(
            _probe_product(numpy.zeros_like(_structured_modes(2))),
            object_=Object(
                array=numpy.zeros_like(structured.object_.get_array()),
                pixel_geometry=structured.object_.get_pixel_geometry(),
                center=structured.object_.get_center(),
            ),
        )
        reference, test = (blank, structured) if blank_is_reference else (structured, blank)

        with warnings.catch_warnings():
            warnings.simplefilter('error')

            with pytest.raises(ValueError, match='carries no power'):
                compute_probe_comparison(reference, test)

    def test_identical_probes_agree(self) -> None:
        product = _probe_product(_structured_modes(3))

        comparison = compute_probe_comparison(product, product)

        assert comparison.normalized_fidelity == pytest.approx(1.0, abs=1e-10)
        assert comparison.normalized_rms_error == pytest.approx(0.0, abs=1e-5)

    def test_the_mode_decomposition_does_not_matter(self) -> None:
        """A unitary remix (which also reorders and rephases), and an isometry onto more
        modes, describe the same density matrix, so they must compare as identical."""
        modes = _structured_modes(2)
        rng = numpy.random.default_rng(9)
        unitary, _ = numpy.linalg.qr(rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2)))
        isometry, _ = numpy.linalg.qr(
            rng.standard_normal((3, 2)) + 1j * rng.standard_normal((3, 2))
        )
        reference = _probe_product(modes)

        for remixed in (
            numpy.tensordot(unitary, modes, axes=1),
            modes[::-1] * numpy.exp(1j * numpy.array([0.4, -1.1]))[:, None, None],
            numpy.tensordot(isometry, modes, axes=1),
        ):
            comparison = compute_probe_comparison(reference, _probe_product(remixed))

            assert comparison.normalized_fidelity == pytest.approx(1.0, abs=1e-9)
            assert comparison.normalized_rms_error == pytest.approx(0.0, abs=1e-4)

    def test_a_single_mode_reduces_to_the_phase_aligned_rms_error(self) -> None:
        reference_mode = _structured_modes(1, seed=1)
        test_mode = reference_mode * numpy.exp(0.7j) + 0.2 * _structured_modes(1, seed=2)

        comparison = compute_probe_comparison(
            _probe_product(reference_mode), _probe_product(test_mode)
        )

        p = reference_mode.ravel()
        q = comparison.test_probe.get_array().ravel()
        overlap = numpy.vdot(q, p)
        aligned_error = numpy.linalg.norm(p - q * overlap / abs(overlap)) / numpy.linalg.norm(p)
        assert comparison.normalized_rms_error == pytest.approx(aligned_error, rel=1e-6)

    def test_orthogonal_probes_have_zero_fidelity(self) -> None:
        """Equal intensities register at zero shift, and an odd sign flip is orthogonal."""
        coordinate = numpy.arange(_CMP_PROBE_PX) - (_CMP_PROBE_PX - 1) / 2
        symmetric = numpy.exp(-(coordinate[None, :] ** 2 + coordinate[:, None] ** 2) / 50.0)
        reference_mode = symmetric[numpy.newaxis].astype(complex)
        test_mode = reference_mode * numpy.sign(coordinate)[None, None, :]

        comparison = compute_probe_comparison(
            _probe_product(reference_mode), _probe_product(test_mode)
        )

        assert comparison.normalized_fidelity == pytest.approx(0.0, abs=1e-12)
        assert comparison.normalized_rms_error == pytest.approx(numpy.sqrt(2.0), rel=1e-9)

    def test_a_probe_shift_is_recovered_apart_from_the_object_shift(self) -> None:
        modes = _structured_modes(2)
        reference = _probe_product(modes)
        pixel_geometry = PixelGeometry(width_m=_PIXEL_M, height_m=_PIXEL_M)
        shifted = shift_probe(
            reference.probes.get_mean_probe(), shift_y_px=1.3, shift_x_px=-0.7
        ).get_array()
        test = replace(
            reference,
            probes=ProbeEnsemble(
                array=shifted[numpy.newaxis], opr_weights=None, pixel_geometry=pixel_geometry
            ),
        )

        comparison = compute_probe_comparison(reference, test)

        # Registration is upsampled 100 times, so a shift lands on a 0.01 px grid: one step.
        assert comparison.probe_shift_x_px == pytest.approx(0.7, abs=0.011)
        assert comparison.probe_shift_y_px == pytest.approx(-1.3, abs=0.011)
        # Both products share one object, which registers at exactly zero shift.
        assert comparison.object_shift_x_px == pytest.approx(0.0, abs=1e-9)
        assert comparison.object_shift_y_px == pytest.approx(0.0, abs=1e-9)
        assert comparison.normalized_fidelity == pytest.approx(1.0, abs=1e-3)

    def test_the_coupled_scale_and_ramp_are_removed_first(self) -> None:
        """The object carries the ambiguity and the probe its complement, as a solver leaves them."""
        reference = _probe_product(_structured_modes(2))
        applied = ReconstructionAmbiguities(
            object_scale_factor=2.0,
            phase_offset_rad=0.5,
            phase_ramp_x_rad_per_m=8.0e7,
            phase_ramp_y_rad_per_m=-6.0e7,
        )
        probe_coords = reference.probes.get_geometry().get_transverse_coordinates()
        probe_ramp = (
            applied.phase_ramp_x_rad_per_m * probe_coords.x_m
            + applied.phase_ramp_y_rad_per_m * probe_coords.y_m
        )
        complement = numpy.exp(-1j * (applied.phase_offset_rad + probe_ramp)) / 2.0
        test = replace(
            reference,
            object_=_apply_ambiguity_to_object(reference.object_, applied),
            probes=ProbeEnsemble(
                array=reference.probes.get_array() * complement,
                opr_weights=None,
                pixel_geometry=reference.probes.get_pixel_geometry(),
            ),
        )

        comparison = compute_probe_comparison(reference, test)

        assert comparison.normalized_fidelity == pytest.approx(1.0, abs=1e-8)
        assert comparison.normalized_rms_error == pytest.approx(0.0, abs=1e-4)

    def test_an_opr_ensemble_is_represented_by_its_mean_probe(self) -> None:
        basis = _structured_modes(2)
        ensemble = _probe_product(
            basis[:, numpy.newaxis], opr_weights=numpy.array([[1.0, 0.0], [0.0, 1.0]])
        )
        mean_probe = _probe_product(0.5 * (basis[0] + basis[1])[numpy.newaxis])

        comparison = compute_probe_comparison(mean_probe, ensemble)

        assert comparison.normalized_fidelity == pytest.approx(1.0, abs=1e-10)

    def test_mismatched_probe_shapes_raise(self) -> None:
        small = _probe_product(_structured_modes(1)[:, :16, :16])
        large = _probe_product(_structured_modes(1))

        with pytest.raises(ValueError, match='shape mismatch'):
            compute_probe_comparison(small, large)


class TestObjectComparisonMetricsIntegration:
    """End-to-end plumbing check: build a Product pair, prepare an ObjectComparison,
    and feed it through every metric. Catches breakage in the metric / dataclass
    contract without re-testing the math each metric covers in isolation."""

    def test_all_metrics_return_finite_scalars_of_expected_sign(self) -> None:
        reference = _make_product(seed=0)
        # Different seed → slightly different object so metrics aren't degenerate
        # (RMSE > 0, SSIM < 1).
        test = _make_product(seed=42)
        comparison = compute_object_comparison(reference=reference, test=test)

        rmse = compute_root_mean_square_error(comparison.reference_complex, comparison.test_complex)
        mae = compute_mean_absolute_error(comparison.reference_complex, comparison.test_complex)
        r = compute_r_factor(comparison.reference_complex, comparison.test_complex)
        assert numpy.isfinite(rmse) and rmse > 0.0
        assert numpy.isfinite(mae) and mae > 0.0
        assert numpy.isfinite(r) and r > 0.0

        psnr_amp = compute_peak_signal_to_noise_ratio(
            comparison.reference_amplitude, comparison.test_amplitude
        )
        ssim_amp = compute_structural_similarity(
            comparison.reference_amplitude, comparison.test_amplitude
        )
        assert numpy.isfinite(psnr_amp)
        assert -1.0 <= ssim_amp <= 1.0

        psnr_phase = compute_peak_signal_to_noise_ratio(
            comparison.reference_phase, comparison.test_phase
        )
        ssim_phase = compute_structural_similarity(
            comparison.reference_phase, comparison.test_phase
        )
        assert numpy.isfinite(psnr_phase)
        assert -1.0 <= ssim_phase <= 1.0

        nmi_amp = compute_normalized_mutual_information(
            comparison.reference_amplitude, comparison.test_amplitude
        )
        nmi_phase = compute_normalized_mutual_information(
            comparison.reference_phase, comparison.test_phase
        )
        # Studholme NMI is bounded in [1, 2] in theory; allow a small slack on
        # the lower end since histogram noise on small arrays can dip below.
        assert 0.95 <= nmi_amp <= 2.0
        assert 0.95 <= nmi_phase <= 2.0

        frc = compute_fourier_ring_correlation(
            comparison.reference_complex,
            comparison.test_complex,
            pixel_width_m=comparison.pixel_geometry.width_m,
            pixel_height_m=comparison.pixel_geometry.height_m,
        )
        assert isinstance(frc, FourierRingCorrelation)
        assert frc.correlation.shape == frc.spatial_frequency_per_m.shape


def _simulate_measured(product: Product) -> DiffractionPatterns:
    return generate_diffraction_data(product).get_patterns()


def _no_bad_pixels(measured: DiffractionPatterns) -> BadPixels:
    """An all-good detector mask shaped to match one frame of *measured*."""
    return numpy.zeros(measured.shape[1:], dtype=bool)


class TestComputeReconstructionResiduals:
    def test_self_consistent_inputs_yield_zero_residuals(self) -> None:
        product = _make_product()
        measured = _simulate_measured(product)
        bad_pixels = _no_bad_pixels(measured)

        result = compute_reconstruction_residuals(product, measured, bad_pixels)

        assert isinstance(result, ReconstructionResiduals)
        # Finite pixels are the well-defined R-factor region; NaN marks "no data".
        recip_finite = numpy.isfinite(result.reciprocal_space_error_map)
        assert recip_finite.any()
        numpy.testing.assert_allclose(
            result.reciprocal_space_error_map[recip_finite], 0.0, atol=1e-12
        )
        real_finite = numpy.isfinite(result.real_space_error_map)
        assert real_finite.any()
        numpy.testing.assert_allclose(result.real_space_error_map[real_finite], 0.0, atol=1e-12)

    def test_constant_offset_gives_expected_r_factor_reciprocal(self) -> None:
        product = _make_product()
        baseline = _simulate_measured(product)
        offset = 0.25
        measured = baseline + offset
        bad_pixels = _no_bad_pixels(measured)

        result = compute_reconstruction_residuals(product, measured, bad_pixels)

        # Amplitude R-factor per detector pixel:
        #   R_F(q) = Σ_n |√I_meas,n − √I_pred,n| / Σ_n √I_meas,n
        # with predicted == baseline and measured == baseline + offset.
        meas_amp = numpy.sqrt(numpy.maximum(measured, 0.0))
        pred_amp = numpy.sqrt(numpy.maximum(baseline, 0.0))
        numerator = numpy.absolute(meas_amp - pred_amp).sum(axis=0)
        denominator = meas_amp.sum(axis=0)
        expected_reciprocal = numpy.where(denominator > 0.0, numerator / denominator, numpy.nan)
        numpy.testing.assert_allclose(
            result.reciprocal_space_error_map, expected_reciprocal, atol=1e-10, equal_nan=True
        )

    def test_un_illuminated_pixels_are_nan(self) -> None:
        product = _make_product()
        measured = _simulate_measured(product) + 0.5
        bad_pixels = _no_bad_pixels(measured)

        result = compute_reconstruction_residuals(product, measured, bad_pixels)

        # Wherever no probe lands, the splat never touches the canvas; the illumination map
        # has the same zero footprint, so we can use it as the "no-data" mask.
        illumination = compute_illumination_map(product).photon_number
        un_illuminated = illumination == 0.0
        assert un_illuminated.any(), 'test setup expects at least one un-illuminated pixel'
        assert numpy.all(numpy.isnan(result.real_space_error_map[un_illuminated]))

    def test_bad_pixels_are_masked_in_reciprocal_map(self) -> None:
        product = _make_product()
        baseline = _simulate_measured(product)
        offset = 0.5
        measured = baseline + offset
        bad_pixels = _no_bad_pixels(measured)
        bad_pixels[0, 0] = True

        result = compute_reconstruction_residuals(product, measured, bad_pixels)

        assert numpy.isnan(result.reciprocal_space_error_map[0, 0])
        good = ~bad_pixels
        meas_amp = numpy.sqrt(numpy.maximum(measured, 0.0))
        pred_amp = numpy.sqrt(numpy.maximum(baseline, 0.0))
        numerator = numpy.absolute(meas_amp - pred_amp).sum(axis=0)
        denominator = meas_amp.sum(axis=0)
        expected_r = numpy.where(denominator > 0.0, numerator / denominator, numpy.nan)
        numpy.testing.assert_allclose(
            result.reciprocal_space_error_map[good], expected_r[good], atol=1e-10, equal_nan=True
        )

    def test_geometry_passthrough_matches_product(self) -> None:
        product = _make_product()
        measured = _simulate_measured(product)
        bad_pixels = _no_bad_pixels(measured)

        result = compute_reconstruction_residuals(product, measured, bad_pixels)

        object_geometry = product.object_.get_geometry()
        assert result.real_space_error_map.shape == (
            object_geometry.height_px,
            object_geometry.width_px,
        )
        assert result.reciprocal_space_error_map.shape == measured.shape[1:]
        assert result.object_pixel_geometry == object_geometry.get_pixel_geometry()
        assert result.object_center == object_geometry.get_center()

    def test_shape_mismatch_raises(self) -> None:
        product = _make_product()
        measured = _simulate_measured(product)
        bad_pixels = numpy.zeros((measured.shape[1] + 1, measured.shape[2]), dtype=bool)

        with pytest.raises(ValueError, match='shape'):
            compute_reconstruction_residuals(product, measured, bad_pixels)

    def test_real_space_map_is_invariant_to_scan_density(self) -> None:
        # Duplicating every probe position doubles both the amplitude-residual
        # splat and the measured-amplitude splat at every covered pixel, so
        # their ratio — the real-space R_F map — is unchanged. This is the
        # scan-density invariance the normalization is designed to provide.
        product = _make_product()
        baseline = _simulate_measured(product)
        measured = baseline + 0.5
        bad_pixels = _no_bad_pixels(measured)

        positions = list(product.probe_positions)
        doubled_positions = ProbePositionSequence(positions + positions)
        doubled_product = replace(product, probe_positions=doubled_positions)
        doubled_measured = numpy.concatenate([measured, measured], axis=0)

        baseline_result = compute_reconstruction_residuals(product, measured, bad_pixels)
        doubled_result = compute_reconstruction_residuals(
            doubled_product, doubled_measured, bad_pixels
        )

        numpy.testing.assert_allclose(
            doubled_result.real_space_error_map,
            baseline_result.real_space_error_map,
            atol=1e-10,
            equal_nan=True,
        )
        numpy.testing.assert_allclose(
            doubled_result.reciprocal_space_error_map,
            baseline_result.reciprocal_space_error_map,
            atol=1e-10,
            equal_nan=True,
        )


class TestPixelwiseMetrics:
    def test_identical_images_agree_perfectly(self) -> None:
        image = _band_limited_image((32, 32), seed=3, cutoff=0.2).real

        metrics = compute_pixelwise_metrics(image, image)

        assert metrics.root_mean_square_error == 0.0
        assert metrics.mean_absolute_error == 0.0
        assert metrics.peak_signal_to_noise_ratio_dB == numpy.inf
        assert metrics.structural_similarity == pytest.approx(1.0)
        assert metrics.normalized_mutual_information == pytest.approx(2.0)

    def test_mask_restricts_the_scored_pixels(self) -> None:
        reference = numpy.zeros((16, 16))
        test = reference.copy()
        test[:, 8:] = 1.0
        mask = numpy.zeros((16, 16), dtype=bool)
        mask[:, :8] = True

        metrics = compute_pixelwise_metrics(reference, test, mask=mask, data_range=1.0)

        assert metrics.root_mean_square_error == 0.0
        assert metrics.mean_absolute_error == 0.0

    @pytest.mark.parametrize('noise', [0.0, 0.01])
    def test_constant_reference_leaves_range_metrics_undefined(self, noise: float) -> None:
        reference = numpy.full((16, 16), 0.7)
        test = reference + noise * numpy.random.default_rng(0).standard_normal(reference.shape)

        with warnings.catch_warnings():
            warnings.simplefilter('error')
            metrics = compute_pixelwise_metrics(reference, test)

        assert metrics.root_mean_square_error == pytest.approx(
            numpy.sqrt(numpy.mean(numpy.square(test - reference)))
        )
        assert numpy.isnan(metrics.peak_signal_to_noise_ratio_dB)
        assert numpy.isnan(metrics.structural_similarity)
        assert numpy.isnan(metrics.normalized_mutual_information)

    def test_structural_similarity_is_nan_below_its_window(self) -> None:
        image = numpy.arange(30.0).reshape(5, 6)

        metrics = compute_pixelwise_metrics(image, image)

        assert numpy.isnan(metrics.structural_similarity)

    def test_empty_mask_raises(self) -> None:
        image = numpy.ones((8, 8))

        with pytest.raises(ValueError, match='empty'):
            compute_pixelwise_metrics(image, image, mask=numpy.zeros((8, 8), dtype=bool))

    def test_phase_wrap_is_not_an_error(self) -> None:
        reference = numpy.full((16, 16), numpy.exp(1j * (PI - 1.0e-3)))
        test = numpy.full((16, 16), numpy.exp(1j * (-PI + 1.0e-3)))

        metrics = compute_phase_pixelwise_metrics(reference, test)

        assert metrics.root_mean_square_error == pytest.approx(2.0e-3, rel=1e-6)
        assert metrics.mean_absolute_error == pytest.approx(2.0e-3, rel=1e-6)


class TestProductScoringRegion:
    def test_dark_probe_yields_no_region(self) -> None:
        product = _probe_product(numpy.zeros((1, _CMP_PROBE_PX, _CMP_PROBE_PX)))

        with pytest.raises(ValueError):
            compute_product_scoring_region(product, (_OBJ_HEIGHT_PX, _OBJ_WIDTH_PX))

    def test_erosion_divisor_must_be_positive(self) -> None:
        with pytest.raises(ValueError, match='erosion_divisor'):
            compute_product_scoring_region(
                _make_product(), (_OBJ_HEIGHT_PX, _OBJ_WIDTH_PX), erosion_divisor=0
            )


class TestProbeComparisonReferenceProbe:
    def test_reference_probe_is_the_opr_mean(self) -> None:
        rng = numpy.random.default_rng(8)
        modes = _structured_modes(2)
        array = numpy.stack([modes, 0.1 * _structured_modes(2, seed=9)])
        weights = numpy.column_stack((1.0 + 0.1 * rng.standard_normal(4), rng.standard_normal(4)))
        product = _probe_product(array, opr_weights=weights)

        comparison = compute_probe_comparison(product, product)

        numpy.testing.assert_allclose(
            comparison.reference_probe.get_array(),
            product.probes.get_mean_probe().get_array(),
        )
