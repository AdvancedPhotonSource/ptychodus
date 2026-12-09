"""Tests for ptychodus.api.object.

Currently covers:
  - align_objects: sub-pixel alignment with probe-position-consistent center adjustment.
  - resample_object / resample_object_to_pixel_size: transverse regridding.
"""

from __future__ import annotations

import numpy
import numpy.testing
import pytest

from ptychodus.api.geometry import PixelGeometry
from ptychodus.api.object import (
    RegistrationQuantity,
    Object,
    ObjectCenter,
    ObjectGeometry,
    align_objects,
    compute_object_geometry,
    estimate_object_alignment_shift,
    resample_object,
    resample_object_to_pixel_size,
    unwrap_finite_phase_rad,
)
from ptychodus.api.probe import ProbeGeometry
from ptychodus.api.probe_positions import ProbePosition
from ptychodus.api.constants import TWO_PI, TWO_PI_J


def _make_gaussian_feature(
    shape: tuple[int, int, int],
    center_yx: tuple[float, float],
    sigma_px: float = 1.5,
) -> numpy.ndarray:
    """Build a complex array with a single Gaussian feature for alignment tests."""
    _, height, width = shape
    y = numpy.arange(height)[:, None]
    x = numpy.arange(width)[None, :]
    cy, cx = center_yx
    amplitude = numpy.exp(-((y - cy) ** 2 + (x - cx) ** 2) / (2 * sigma_px**2))
    array = numpy.zeros(shape, dtype=numpy.complex128)
    array[0] = amplitude.astype(numpy.complex128)
    return array


def _fft_shift_2d(array_2d: numpy.ndarray, shift_yx: tuple[float, float]) -> numpy.ndarray:
    """Apply a sub-pixel real-space shift via FFT phase ramp (matches align_objects)."""
    height, width = array_2d.shape
    ky = numpy.fft.fftfreq(height)
    kx = numpy.fft.fftfreq(width)
    ky_grid, kx_grid = numpy.meshgrid(ky, kx, indexing='ij')
    phase_ramp = numpy.exp(-TWO_PI_J * (shift_yx[0] * ky_grid + shift_yx[1] * kx_grid))
    return numpy.fft.ifft2(numpy.fft.fft2(array_2d) * phase_ramp)


def _shifted_crops(
    canvas: numpy.ndarray,
    shift_yx: tuple[float, float],
    reference_shape: tuple[int, int],
    moving_shape: tuple[int, int] | None = None,
) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Central crops of *canvas* and of *canvas* shifted by *shift_yx*.

    Neither crop is periodic, as two reconstructions of one sample are not; a
    whole-array circular shift would let an untapered correlation be exact by
    construction.
    """
    moving_shape = reference_shape if moving_shape is None else moving_shape
    shifted = _fft_shift_2d(canvas, shift_yx)
    crops = []

    for array, (height, width) in ((canvas, reference_shape), (shifted, moving_shape)):
        row = canvas.shape[0] // 2 - height // 2
        column = canvas.shape[1] // 2 - width // 2
        crops.append(array[row : row + height, column : column + width])

    return crops[0], crops[1]


def test_align_objects_identity_returns_unchanged_array_and_center() -> None:
    rng = numpy.random.default_rng(42)
    array = (rng.standard_normal((1, 16, 16)) + 1j * rng.standard_normal((1, 16, 16))).astype(
        numpy.complex128
    )
    pixel_geom = PixelGeometry(width_m=1.0e-9, height_m=2.0e-9)
    center = ObjectCenter(x_m=5.0e-6, y_m=-3.0e-6)
    obj = Object(array=array, pixel_geometry=pixel_geom, center=center)

    cropped_reference, aligned = align_objects(obj, obj)

    assert cropped_reference.get_array().shape == array.shape
    numpy.testing.assert_allclose(cropped_reference.get_array(), array, atol=1.0e-15)
    numpy.testing.assert_allclose(aligned.get_center().x_m, center.x_m, atol=1.0e-15)
    numpy.testing.assert_allclose(aligned.get_center().y_m, center.y_m, atol=1.0e-15)
    numpy.testing.assert_allclose(aligned.get_array(), array, atol=1.0e-10)


def test_align_objects_integer_pixel_shift_y_axis_recovers_feature_position() -> None:
    """Moving has feature offset by +2 px in y; alignment must bring it back to reference."""
    reference_array = _make_gaussian_feature((1, 32, 32), center_yx=(16.0, 16.0))
    moving_array = _make_gaussian_feature((1, 32, 32), center_yx=(18.0, 16.0))
    pixel_geom = PixelGeometry(width_m=1.0e-9, height_m=2.0e-9)
    center = ObjectCenter(x_m=0.0, y_m=0.0)

    reference = Object(array=reference_array, pixel_geometry=pixel_geom, center=center)
    moving = Object(array=moving_array, pixel_geometry=pixel_geom, center=center)

    _, aligned = align_objects(reference, moving)
    aligned_amplitude = numpy.abs(aligned.get_array()[0])
    peak_idx = numpy.unravel_index(numpy.argmax(aligned_amplitude), aligned_amplitude.shape)

    assert peak_idx == (16, 16)
    # shift_yx = (-2, 0), so new_center.y = 0 - (-2) * 2e-9 = 4e-9
    numpy.testing.assert_allclose(aligned.get_center().y_m, 4.0e-9, atol=1.0e-15)
    numpy.testing.assert_allclose(aligned.get_center().x_m, 0.0, atol=1.0e-15)


def test_align_objects_integer_pixel_shift_x_axis_recovers_feature_position() -> None:
    """Same as the y-axis test but along x, with a different pixel pitch to catch axis swaps."""
    reference_array = _make_gaussian_feature((1, 32, 32), center_yx=(16.0, 16.0))
    moving_array = _make_gaussian_feature((1, 32, 32), center_yx=(16.0, 19.0))
    pixel_geom = PixelGeometry(width_m=3.0e-9, height_m=1.0e-9)
    center = ObjectCenter(x_m=0.0, y_m=0.0)

    reference = Object(array=reference_array, pixel_geometry=pixel_geom, center=center)
    moving = Object(array=moving_array, pixel_geometry=pixel_geom, center=center)

    _, aligned = align_objects(reference, moving)
    aligned_amplitude = numpy.abs(aligned.get_array()[0])
    peak_idx = numpy.unravel_index(numpy.argmax(aligned_amplitude), aligned_amplitude.shape)

    assert peak_idx == (16, 16)
    # shift_yx = (0, -3), so new_center.x = 0 - (-3) * 3e-9 = 9e-9
    numpy.testing.assert_allclose(aligned.get_center().x_m, 9.0e-9, atol=1.0e-15)
    numpy.testing.assert_allclose(aligned.get_center().y_m, 0.0, atol=1.0e-15)


def test_align_objects_subpixel_shift_recovered_within_upsample_tolerance() -> None:
    """A 1.5-px shift should be recovered to ~1/upsample_factor precision."""
    reference_array = _make_gaussian_feature((1, 64, 64), center_yx=(32.0, 32.0), sigma_px=3.0)
    moving_layer = _fft_shift_2d(reference_array[0], shift_yx=(1.5, -0.75))
    moving_array = moving_layer[numpy.newaxis]
    pixel_geom = PixelGeometry(width_m=1.0e-9, height_m=1.0e-9)
    center = ObjectCenter(x_m=0.0, y_m=0.0)

    reference = Object(array=reference_array, pixel_geometry=pixel_geom, center=center)
    moving = Object(array=moving_array, pixel_geometry=pixel_geom, center=center)

    upsample_factor = 100
    _, aligned = align_objects(reference, moving, upsample_factor=upsample_factor)

    # After alignment, the moving array should resemble the reference (up to FFT roundtrip noise).
    residual = numpy.abs(aligned.get_array()[0] - reference_array[0]).max()
    assert residual < 1.0e-3

    # Recovered center should agree with the analytical formula to within sub-pixel precision.
    # shift_yx = (-1.5, +0.75), so new_center = (0,0) - (-1.5, 0.75) * (height, width)
    expected_y_m = -(-1.5) * pixel_geom.height_m
    expected_x_m = -(0.75) * pixel_geom.width_m
    tolerance_m = pixel_geom.width_m / upsample_factor
    numpy.testing.assert_allclose(aligned.get_center().y_m, expected_y_m, atol=tolerance_m)
    numpy.testing.assert_allclose(aligned.get_center().x_m, expected_x_m, atol=tolerance_m)


def test_align_objects_probe_position_consistency_world_coordinate_invariant() -> None:
    """A probe position that addressed content in moving should still address it after alignment.

    This is the load-bearing invariant the new center logic provides.
    """
    moving_feature_yx = (20.0, 12.0)
    reference_feature_yx = (16.0, 16.0)
    moving_array = _make_gaussian_feature((1, 32, 32), center_yx=moving_feature_yx)
    reference_array = _make_gaussian_feature((1, 32, 32), center_yx=reference_feature_yx)
    pixel_geom = PixelGeometry(width_m=2.0e-9, height_m=3.0e-9)
    moving_center = ObjectCenter(x_m=7.0e-9, y_m=-5.0e-9)

    reference = Object(
        array=reference_array,
        pixel_geometry=pixel_geom,
        center=ObjectCenter(x_m=0.0, y_m=0.0),
    )
    moving = Object(array=moving_array, pixel_geometry=pixel_geom, center=moving_center)

    moving_geometry = moving.get_geometry()
    # World coord of the moving feature, by moving's own coordinate frame:
    rx_px = (moving.width_px - 1) / 2
    ry_px = (moving.height_px - 1) / 2
    feature_world_x = moving_center.x_m + (moving_feature_yx[1] - rx_px) * pixel_geom.width_m
    feature_world_y = moving_center.y_m + (moving_feature_yx[0] - ry_px) * pixel_geom.height_m

    probe_at_feature = ProbePosition(index=0, x_m=feature_world_x, y_m=feature_world_y)

    # Sanity check: in moving's frame, this probe maps to the feature pixel.
    pre_align_pos = moving_geometry.map_coordinates_probe_to_object(probe_at_feature)
    numpy.testing.assert_allclose(pre_align_pos.y_px, moving_feature_yx[0], atol=1e-9)
    numpy.testing.assert_allclose(pre_align_pos.x_px, moving_feature_yx[1], atol=1e-9)

    _, aligned = align_objects(reference, moving)
    aligned_geometry = aligned.get_geometry()
    post_align_pos = aligned_geometry.map_coordinates_probe_to_object(probe_at_feature)

    # The aligned array now has the feature at the reference's pixel location; the same probe
    # (in world coordinates) must map to that new pixel location.
    numpy.testing.assert_allclose(post_align_pos.y_px, reference_feature_yx[0], atol=1e-9)
    numpy.testing.assert_allclose(post_align_pos.x_px, reference_feature_yx[1], atol=1e-9)

    # And the aligned-array amplitude at that pixel should be near the peak of the moving feature
    # (i.e. the probe still "sees" the same physical content).
    aligned_amplitude = numpy.abs(aligned.get_array()[0])
    peak_value = aligned_amplitude.max()
    value_at_probe = aligned_amplitude[
        int(round(post_align_pos.y_px)),
        int(round(post_align_pos.x_px)),
    ]
    assert value_at_probe > 0.99 * peak_value


def test_align_objects_preserves_complex_phase() -> None:
    """The FFT phase-ramp shift must preserve complex phase content, not just amplitude."""
    height, width = 32, 32
    # Smooth complex pattern on a larger canvas: amplitude AND non-trivial phase.
    y = numpy.arange(3 * height)[:, None]
    x = numpy.arange(3 * width)[None, :]
    amplitude = numpy.exp(-(((y - 48) ** 2 + (x - 48) ** 2) / 50.0))
    phase = 0.5 * numpy.sin(TWO_PI * y / height) + 0.3 * numpy.cos(TWO_PI * x / width)
    canvas = (amplitude * numpy.exp(1j * phase)).astype(numpy.complex128)
    shift_yx = (2.0, -3.0)  # integer pixels keeps interpolation noise low
    reference_layer, moving_layer = _shifted_crops(canvas, shift_yx, (height, width))
    amplitude = numpy.abs(reference_layer)

    pixel_geom = PixelGeometry(width_m=1.0e-9, height_m=1.0e-9)
    center = ObjectCenter(x_m=0.0, y_m=0.0)
    reference = Object(
        array=reference_layer[numpy.newaxis], pixel_geometry=pixel_geom, center=center
    )
    moving = Object(array=moving_layer[numpy.newaxis], pixel_geometry=pixel_geom, center=center)

    # The feature fades out before the frame edge, so no taper is needed, and without one
    # the estimate is exact; this test is about the shift preserving phase, not the estimate.
    _, aligned = align_objects(reference, moving, taper_fraction=0.0)
    aligned_layer = aligned.get_array()[0]

    # Reference and aligned should match in both amplitude and phase across the support region.
    support = amplitude > 0.05
    numpy.testing.assert_allclose(
        numpy.abs(aligned_layer)[support], numpy.abs(reference_layer)[support], atol=1.0e-6
    )
    numpy.testing.assert_allclose(
        numpy.angle(aligned_layer)[support],
        numpy.angle(reference_layer)[support],
        atol=1.0e-5,
    )


def test_align_objects_new_center_independent_of_reference_center() -> None:
    """Regression test: the aligned object's center must come from moving's center, not reference's.

    Previously the function set ``center=reference.get_center()``, which silently produced an
    internally inconsistent product whenever the two centers disagreed.
    """
    reference_array = _make_gaussian_feature((1, 32, 32), center_yx=(16.0, 16.0))
    moving_array = _make_gaussian_feature((1, 32, 32), center_yx=(18.0, 16.0))
    pixel_geom = PixelGeometry(width_m=1.0e-9, height_m=1.0e-9)

    reference_center = ObjectCenter(x_m=100.0e-9, y_m=200.0e-9)
    moving_center = ObjectCenter(x_m=7.0e-9, y_m=-5.0e-9)

    reference = Object(array=reference_array, pixel_geometry=pixel_geom, center=reference_center)
    moving = Object(array=moving_array, pixel_geometry=pixel_geom, center=moving_center)

    _, aligned = align_objects(reference, moving)
    # shift_yx = (-2, 0), so expected new_center = moving.center - shift_yx * pixel
    expected_y_m = moving_center.y_m - (-2.0) * pixel_geom.height_m
    expected_x_m = moving_center.x_m - 0.0 * pixel_geom.width_m

    numpy.testing.assert_allclose(aligned.get_center().x_m, expected_x_m, atol=1.0e-15)
    numpy.testing.assert_allclose(aligned.get_center().y_m, expected_y_m, atol=1.0e-15)
    # Crucially, the result is NOT just reference's center.
    assert aligned.get_center() != reference_center


def test_align_objects_preserves_multi_layer_count_and_spacing() -> None:
    """Multi-layer moving objects must round-trip layer count, layer_spacing_m, and per-layer shift."""
    reference_layer = _make_gaussian_feature((1, 32, 32), center_yx=(16.0, 16.0))[0]
    moving_layer_a = _make_gaussian_feature((1, 32, 32), center_yx=(18.0, 17.0))[0]
    moving_layer_b = _make_gaussian_feature((1, 32, 32), center_yx=(18.0, 17.0))[0] * (1.0 + 0.5j)

    reference_array = numpy.stack([reference_layer, reference_layer], axis=0)
    moving_array = numpy.stack([moving_layer_a, moving_layer_b], axis=0)

    pixel_geom = PixelGeometry(width_m=1.0e-9, height_m=1.0e-9)
    center = ObjectCenter(x_m=0.0, y_m=0.0)
    layer_spacing_m = [1.5e-6]

    reference = Object(
        array=reference_array,
        pixel_geometry=pixel_geom,
        center=center,
        layer_spacing_m=layer_spacing_m,
    )
    moving = Object(
        array=moving_array,
        pixel_geometry=pixel_geom,
        center=center,
        layer_spacing_m=layer_spacing_m,
    )

    _, aligned = align_objects(reference, moving)

    assert aligned.num_layers == 2
    assert list(aligned.layer_spacing_m) == layer_spacing_m

    # Both aligned layers should have their peak at (16, 16) — the same shift applied to both.
    for layer_idx in range(2):
        amplitude = numpy.abs(aligned.get_array()[layer_idx])
        peak = numpy.unravel_index(numpy.argmax(amplitude), amplitude.shape)
        assert peak == (16, 16)

    # Layer B's complex scale (1 + 0.5j) must be preserved.
    peak_b = aligned.get_array()[1, 16, 16]
    numpy.testing.assert_allclose(numpy.angle(peak_b), numpy.angle(1.0 + 0.5j), atol=1.0e-3)


def test_align_objects_raises_on_pixel_geometry_mismatch() -> None:
    array = _make_gaussian_feature((1, 16, 16), center_yx=(8.0, 8.0))
    center = ObjectCenter(x_m=0.0, y_m=0.0)
    reference = Object(
        array=array, pixel_geometry=PixelGeometry(width_m=1.0e-9, height_m=1.0e-9), center=center
    )
    moving = Object(
        array=array, pixel_geometry=PixelGeometry(width_m=2.0e-9, height_m=1.0e-9), center=center
    )
    with pytest.raises(ValueError, match='pixel geometry mismatch'):
        align_objects(reference, moving)


def test_align_objects_trims_to_common_shape_even_delta() -> None:
    """Even shape differences: both outputs share the min shape, reference center unchanged."""
    reference_array = _make_gaussian_feature((1, 32, 32), center_yx=(16.0, 16.0))
    moving_array = _make_gaussian_feature((1, 34, 36), center_yx=(17.0, 18.0))
    pixel_geom = PixelGeometry(width_m=1.0e-9, height_m=2.0e-9)
    reference_center = ObjectCenter(x_m=5.0e-9, y_m=-3.0e-9)
    moving_center = ObjectCenter(x_m=5.0e-9, y_m=-3.0e-9)

    reference = Object(array=reference_array, pixel_geometry=pixel_geom, center=reference_center)
    moving = Object(array=moving_array, pixel_geometry=pixel_geom, center=moving_center)

    cropped_reference, aligned_moving = align_objects(reference, moving)

    assert cropped_reference.get_array().shape == (1, 32, 32)
    assert aligned_moving.get_array().shape == (1, 32, 32)
    # Reference had no crop; center preserved exactly.
    numpy.testing.assert_allclose(
        cropped_reference.get_center().x_m, reference_center.x_m, atol=1.0e-15
    )
    numpy.testing.assert_allclose(
        cropped_reference.get_center().y_m, reference_center.y_m, atol=1.0e-15
    )
    # Moving had an even shape delta; the crop preserves its center exactly, then the sub-pixel
    # correlator adjusts it. Verify the aligned peak lands at reference's peak pixel.
    aligned_amplitude = numpy.abs(aligned_moving.get_array()[0])
    peak_idx = numpy.unravel_index(numpy.argmax(aligned_amplitude), aligned_amplitude.shape)
    assert peak_idx == (16, 16)


def test_align_objects_trims_to_common_shape_odd_delta_adjusts_center() -> None:
    """Odd shape difference: cropped center shifts by half a pixel on the odd axis."""
    reference_array = _make_gaussian_feature((1, 33, 32), center_yx=(16.0, 16.0))
    moving_array = _make_gaussian_feature((1, 32, 32), center_yx=(16.0, 16.0))
    pixel_geom = PixelGeometry(width_m=1.0e-9, height_m=2.0e-9)
    reference_center = ObjectCenter(x_m=5.0e-9, y_m=-3.0e-9)
    moving_center = ObjectCenter(x_m=5.0e-9, y_m=-3.0e-9)

    reference = Object(array=reference_array, pixel_geometry=pixel_geom, center=reference_center)
    moving = Object(array=moving_array, pixel_geometry=pixel_geom, center=moving_center)

    cropped_reference, _ = align_objects(reference, moving)

    # Reference height: 33 → 32, delta 1, h_start = 0; center shift = 0 - 0.5 = -0.5 px in y.
    expected_reference_y_m = reference_center.y_m + (-0.5) * pixel_geom.height_m
    numpy.testing.assert_allclose(
        cropped_reference.get_center().y_m, expected_reference_y_m, atol=1.0e-15
    )
    # x axis: delta 0, no shift.
    numpy.testing.assert_allclose(
        cropped_reference.get_center().x_m, reference_center.x_m, atol=1.0e-15
    )
    assert cropped_reference.get_array().shape == (1, 32, 32)


def test_align_objects_subpixel_alignment_survives_trimming() -> None:
    """A sub-pixel shift on a mismatched-shape pair is still recovered after trim.

    Builds moving as a Fourier-shifted copy of the reference (so the two arrays
    represent the same signal up to a known sub-pixel shift), embeds it in a
    slightly larger array to force the trim path, and checks that
    align_objects recovers the reference after center-cropping to the common
    shape and applying the sub-pixel Fourier shift.
    """
    canvas = _make_gaussian_feature((1, 96, 96), center_yx=(48.0, 48.0), sigma_px=3.0)[0]
    # Same content as reference, shifted sub-pixel, cropped one pixel wider on every side
    # so center-cropping to 32x32 recovers the shifted content exactly.
    shift_yx = (0.5, -0.25)
    reference_layer, moving_layer = _shifted_crops(canvas, shift_yx, (32, 32), (34, 34))
    moving_layer_full = moving_layer[numpy.newaxis]

    pixel_geom = PixelGeometry(width_m=1.0e-9, height_m=1.0e-9)
    center = ObjectCenter(x_m=0.0, y_m=0.0)
    reference = Object(
        array=reference_layer[numpy.newaxis], pixel_geometry=pixel_geom, center=center
    )
    moving = Object(array=moving_layer_full, pixel_geometry=pixel_geom, center=center)

    upsample_factor = 100
    cropped_reference, aligned_moving = align_objects(
        reference, moving, upsample_factor=upsample_factor
    )

    assert cropped_reference.get_array().shape == (1, 32, 32)
    assert aligned_moving.get_array().shape == (1, 32, 32)

    # After trim + sub-pixel alignment, the aligned moving array must resemble the reference
    # in the support region (Fourier-shift wrap-around at the border is expected).
    support = numpy.abs(reference_layer) > 0.05
    residual = numpy.abs(aligned_moving.get_array()[0] - reference_layer)[support].max()
    assert residual < 5.0e-3


def _phase_contrast_object(shape: tuple[int, int], seed: int) -> numpy.ndarray:
    """A unit-modulus object: all of its contrast lives in the phase."""
    rng = numpy.random.default_rng(seed)
    ky = numpy.fft.fftfreq(shape[0])
    kx = numpy.fft.fftfreq(shape[1])
    radius = numpy.hypot(ky[:, None], kx[None, :])
    spectrum = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    spectrum[radius > 0.12] = 0.0
    phase = numpy.fft.ifft2(spectrum).real
    phase *= 1.0 / numpy.abs(phase).max()
    return numpy.exp(1j * phase)


@pytest.mark.parametrize(
    'quantity', [s for s in RegistrationQuantity if s is not RegistrationQuantity.AMPLITUDE]
)
def test_estimate_shift_on_a_phase_only_object(quantity: RegistrationQuantity) -> None:
    """Amplitude is flat here, so a quantity that only sees it cannot register."""
    shift_yx = (-1.5, 0.75)
    reference_layer, moving_layer = _shifted_crops(
        _phase_contrast_object((192, 192), seed=3), shift_yx, (64, 64)
    )

    pixel_geom = PixelGeometry(width_m=1.0e-9, height_m=1.0e-9)
    center = ObjectCenter(x_m=0.0, y_m=0.0)
    reference = Object(
        array=reference_layer[numpy.newaxis], pixel_geometry=pixel_geom, center=center
    )
    moving = Object(array=moving_layer[numpy.newaxis], pixel_geometry=pixel_geom, center=center)

    estimated = estimate_object_alignment_shift(reference, moving, registration_quantity=quantity)

    # align_objects shifts the moving object back onto the reference, so the
    # estimate is the negative of the shift that produced it.
    numpy.testing.assert_allclose(estimated, (-shift_yx[0], -shift_yx[1]), atol=0.2)


def _particles_on_vacuum(size: int, seed: int) -> numpy.ndarray:
    """Weakly absorbing, phase-shifting particles scattered on vacuum near the canvas center."""
    rng = numpy.random.default_rng(seed)
    y, x = numpy.mgrid[:size, :size]
    log_transmission = numpy.zeros((size, size), dtype=numpy.complex128)

    for _ in range(30):
        center_y, center_x = rng.uniform(size / 3 - 8, 2 * size / 3 + 8, size=2)
        radius = rng.uniform(2.0, 5.0)
        log_transmission += (-0.3 + 1.0j) * numpy.exp(
            -((y - center_y) ** 2 + (x - center_x) ** 2) / (2 * radius**2)
        )

    return numpy.exp(log_transmission)


@pytest.mark.parametrize('quantity', [RegistrationQuantity.COMPLEX, RegistrationQuantity.AMPLITUDE])
def test_estimate_shift_on_particles_on_vacuum(quantity: RegistrationQuantity) -> None:
    """Vacuum is a background both frames share at zero shift; it must not hold the estimate there.

    Plain correlation of these broad blobs lands within a few tenths of a pixel; a
    background left in, or a whitened spectrum, keeps the estimate near zero.
    """
    shift_yx = (2.4, -1.7)
    reference_layer, moving_layer = _shifted_crops(
        _particles_on_vacuum(192, seed=0), shift_yx, (64, 64)
    )
    pixel_geom = PixelGeometry(width_m=1.0e-9, height_m=1.0e-9)
    center = ObjectCenter(x_m=0.0, y_m=0.0)
    reference = Object(
        array=reference_layer[numpy.newaxis], pixel_geometry=pixel_geom, center=center
    )
    moving = Object(array=moving_layer[numpy.newaxis], pixel_geometry=pixel_geom, center=center)

    estimated = estimate_object_alignment_shift(reference, moving, registration_quantity=quantity)

    # Both quantities land 0.28-0.31 px short along y and 0.18-0.19 px along x. An estimate
    # held at zero misses by 1.7 px or more, so the bound separates the two with room for
    # the blob draw, not with room for a defect.
    numpy.testing.assert_allclose(estimated, (-shift_yx[0], -shift_yx[1]), atol=0.4)


@pytest.mark.parametrize(
    'quantity', [s for s in RegistrationQuantity if s is not RegistrationQuantity.PHASE]
)
def test_estimate_shift_is_invariant_to_a_global_phase_offset(
    quantity: RegistrationQuantity,
) -> None:
    """A global phase offset is a reconstruction ambiguity; it must not move the estimate."""
    reference_layer, moving_layer = _shifted_crops(
        _particles_on_vacuum(192, seed=1), (1.3, 0.6), (64, 64)
    )
    pixel_geom = PixelGeometry(width_m=1.0e-9, height_m=1.0e-9)
    center = ObjectCenter(x_m=0.0, y_m=0.0)
    reference = Object(
        array=reference_layer[numpy.newaxis], pixel_geometry=pixel_geom, center=center
    )
    estimates = [
        estimate_object_alignment_shift(
            reference,
            Object(
                array=moving_layer[numpy.newaxis] * numpy.exp(1j * offset_rad),
                pixel_geometry=pixel_geom,
                center=center,
            ),
            registration_quantity=quantity,
        )
        for offset_rad in (0.0, 0.7, 2.0, -2.9)
    ]

    for estimate in estimates[1:]:
        numpy.testing.assert_allclose(estimate, estimates[0], atol=1.0e-12)


def test_amplitude_quantity_cannot_register_a_phase_only_object() -> None:
    shape = (64, 64)
    reference_layer = _phase_contrast_object(shape, seed=3)
    shift_yx = (-1.5, 0.75)
    moving_layer = _fft_shift_2d(reference_layer, shift_yx=shift_yx)

    pixel_geom = PixelGeometry(width_m=1.0e-9, height_m=1.0e-9)
    center = ObjectCenter(x_m=0.0, y_m=0.0)
    reference = Object(
        array=reference_layer[numpy.newaxis], pixel_geometry=pixel_geom, center=center
    )
    moving = Object(array=moving_layer[numpy.newaxis], pixel_geometry=pixel_geom, center=center)

    estimated = estimate_object_alignment_shift(
        reference, moving, registration_quantity=RegistrationQuantity.AMPLITUDE
    )

    assert numpy.hypot(*numpy.subtract(estimated, (-shift_yx[0], -shift_yx[1]))) > 0.2


@pytest.mark.parametrize('quantity', [s for s in RegistrationQuantity if s.is_ramp_invariant])
def test_ramp_invariant_quantity_does_not_see_a_phase_ramp(
    quantity: RegistrationQuantity,
) -> None:
    """A quantity flagged is_ramp_invariant must not see the ambiguity it exists to ignore."""
    shape = (64, 64)
    reference_layer = _phase_contrast_object(shape, seed=5)
    shift_yx = (2.0, -1.0)
    moving_layer = _fft_shift_2d(reference_layer, shift_yx=shift_yx)

    row, column = numpy.mgrid[0 : shape[0], 0 : shape[1]]
    ramp = numpy.exp(TWO_PI_J * (3.0 * column / shape[1] - 2.0 * row / shape[0]))

    pixel_geom = PixelGeometry(width_m=1.0e-9, height_m=1.0e-9)
    center = ObjectCenter(x_m=0.0, y_m=0.0)
    reference = Object(
        array=reference_layer[numpy.newaxis], pixel_geometry=pixel_geom, center=center
    )
    plain = Object(array=moving_layer[numpy.newaxis], pixel_geometry=pixel_geom, center=center)
    ramped = Object(
        array=(moving_layer * ramp * 2.5)[numpy.newaxis],
        pixel_geometry=pixel_geom,
        center=center,
    )

    without_ramp = estimate_object_alignment_shift(reference, plain, registration_quantity=quantity)
    with_ramp = estimate_object_alignment_shift(reference, ramped, registration_quantity=quantity)

    assert without_ramp == pytest.approx(with_ramp)


def test_every_registration_quantity_is_a_distinct_member() -> None:
    """Equal Enum values silently alias members together; nothing else would catch it."""
    assert [s.name for s in RegistrationQuantity] == list(RegistrationQuantity.__members__)


def test_exactly_one_registration_quantity_is_shift_exact() -> None:
    """COMPLEX is the default because it alone is a linear functional of the object."""
    exact = [s for s in RegistrationQuantity if s.is_shift_exact]
    assert exact == [RegistrationQuantity.COMPLEX]


def test_at_least_one_registration_quantity_is_ramp_invariant() -> None:
    """compute_object_comparison bootstraps on one; without it the loop cannot start."""
    assert RegistrationQuantity.VARIATION.is_ramp_invariant


def _make_positions(*coords_xy_m: tuple[float, float]) -> list[ProbePosition]:
    return [ProbePosition(index=i, x_m=x, y_m=y) for i, (x, y) in enumerate(coords_xy_m)]


def _make_probe_geometry(width_px: int = 64, pixel_m: float = 1.0e-8) -> ProbeGeometry:
    return ProbeGeometry(
        width_px=width_px,
        height_px=width_px,
        pixel_width_m=pixel_m,
        pixel_height_m=pixel_m,
    )


class TestComputeObjectGeometry:
    def test_empty_positions_raise_value_error(self) -> None:
        with pytest.raises(ValueError, match='empty'):
            compute_object_geometry([], _make_probe_geometry())

    def test_single_position_covers_probe_extent_at_that_point(self) -> None:
        probe = _make_probe_geometry(width_px=32, pixel_m=1.0e-8)
        positions = _make_positions((5.0e-7, -3.0e-7))

        geometry = compute_object_geometry(positions, probe)

        # A single probe position has zero bounding-box extent, so the object is the probe
        # canvas centered on that point, plus one pixel per even axis: the probe's axis,
        # pixel N // 2, leaves it half a pixel longer before the axis than after.
        assert geometry.width_px == 33
        assert geometry.height_px == 33
        numpy.testing.assert_allclose(geometry.center_x_m, 5.0e-7)
        numpy.testing.assert_allclose(geometry.center_y_m, -3.0e-7)
        numpy.testing.assert_allclose(geometry.pixel_width_m, 1.0e-8)
        numpy.testing.assert_allclose(geometry.pixel_height_m, 1.0e-8)

    def test_bounding_box_arithmetic_expands_canvas_by_position_span(self) -> None:
        probe = _make_probe_geometry(width_px=32, pixel_m=1.0e-8)
        # scan spans 200 nm in x, 100 nm in y around (100 nm, 50 nm)
        positions = _make_positions(
            (0.0, 0.0),
            (2.0e-7, 1.0e-7),
        )

        geometry = compute_object_geometry(positions, probe)

        # width_m = position_span + probe_width = 2e-7 + 32 * 1e-8 = 5.2e-7 -> 52 px, + 1
        # height_m = position_span + probe_height = 1e-7 + 32 * 1e-8 = 4.2e-7 -> 42 px, + 1
        assert geometry.width_px == 53
        assert geometry.height_px == 43
        numpy.testing.assert_allclose(geometry.center_x_m, 1.0e-7)
        numpy.testing.assert_allclose(geometry.center_y_m, 5.0e-8)

    def test_an_odd_probe_needs_no_extra_pixel(self) -> None:
        probe = _make_probe_geometry(width_px=31, pixel_m=1.0e-8)

        geometry = compute_object_geometry(_make_positions((0.0, 0.0)), probe)

        assert geometry.width_px == 31

    def test_padding_widens_the_canvas_on_both_sides(self) -> None:
        probe = _make_probe_geometry(width_px=32, pixel_m=1.0e-8)
        positions = _make_positions((0.0, 0.0))

        no_padding = compute_object_geometry(positions, probe)
        with_padding = compute_object_geometry(positions, probe, padding_px=5)

        # 5 pixels per side on each axis; 10 pixels total per dimension.
        assert with_padding.width_px == no_padding.width_px + 10
        assert with_padding.height_px == no_padding.height_px + 10
        # Center is unchanged by symmetric padding.
        numpy.testing.assert_allclose(with_padding.center_x_m, no_padding.center_x_m)
        numpy.testing.assert_allclose(with_padding.center_y_m, no_padding.center_y_m)


class TestObjectGeometryMapCoordinates:
    """Cover the centered-pixel convention shared by map_coordinates_* and get_transverse_coordinates."""

    def _make_geometry(self, width_px: int, height_px: int) -> ObjectGeometry:
        return ObjectGeometry(
            width_px=width_px,
            height_px=height_px,
            pixel_width_m=2.0e-9,
            pixel_height_m=3.0e-9,
            center_x_m=7.0e-9,
            center_y_m=-5.0e-9,
        )

    def test_probe_at_world_center_maps_to_centered_pixel_even(self) -> None:
        geometry = self._make_geometry(width_px=64, height_px=32)
        world_center = ProbePosition(index=0, x_m=geometry.center_x_m, y_m=geometry.center_y_m)
        pixel_position = geometry.map_coordinates_probe_to_object(world_center)
        numpy.testing.assert_allclose(pixel_position.x_px, 31.5)
        numpy.testing.assert_allclose(pixel_position.y_px, 15.5)

    def test_probe_at_world_center_maps_to_centered_pixel_odd(self) -> None:
        geometry = self._make_geometry(width_px=65, height_px=33)
        world_center = ProbePosition(index=0, x_m=geometry.center_x_m, y_m=geometry.center_y_m)
        pixel_position = geometry.map_coordinates_probe_to_object(world_center)
        numpy.testing.assert_allclose(pixel_position.x_px, 32.0)
        numpy.testing.assert_allclose(pixel_position.y_px, 16.0)

    @pytest.mark.parametrize('shape', [(64, 32), (65, 33), (8, 8), (9, 9)])
    def test_round_trip_probe_object_probe(self, shape: tuple[int, int]) -> None:
        width_px, height_px = shape
        geometry = self._make_geometry(width_px=width_px, height_px=height_px)
        rng = numpy.random.default_rng(0)

        for _ in range(5):
            x_m = geometry.center_x_m + rng.uniform(-1.0, 1.0) * 1.0e-8
            y_m = geometry.center_y_m + rng.uniform(-1.0, 1.0) * 1.0e-8
            probe = ProbePosition(index=0, x_m=x_m, y_m=y_m)
            round_trip = geometry.map_coordinates_object_to_probe(
                geometry.map_coordinates_probe_to_object(probe)
            )
            numpy.testing.assert_allclose(round_trip.x_m, x_m, atol=1.0e-20)
            numpy.testing.assert_allclose(round_trip.y_m, y_m, atol=1.0e-20)

    @pytest.mark.parametrize('shape', [(64, 32), (65, 33)])
    def test_map_coordinates_agrees_with_get_transverse_coordinates(
        self, shape: tuple[int, int]
    ) -> None:
        """A random object-pixel index, converted via get_transverse_coordinates to a
        physical position and then back via map_coordinates_probe_to_object, must round
        trip to the original pixel index exactly."""
        width_px, height_px = shape
        geometry = self._make_geometry(width_px=width_px, height_px=height_px)
        coords = geometry.get_transverse_coordinates()
        rng = numpy.random.default_rng(1)

        for _ in range(5):
            ix = int(rng.integers(0, width_px))
            iy = int(rng.integers(0, height_px))
            probe = ProbePosition(
                index=0,
                x_m=float(coords.x_m[iy, ix]) + geometry.center_x_m,
                y_m=float(coords.y_m[iy, ix]) + geometry.center_y_m,
            )
            pixel_position = geometry.map_coordinates_probe_to_object(probe)
            numpy.testing.assert_allclose(pixel_position.x_px, float(ix))
            numpy.testing.assert_allclose(pixel_position.y_px, float(iy))


class TestObjectGeometryStr:
    def test_renders_pixel_count_and_center_with_si_prefixes(self) -> None:
        geometry = ObjectGeometry(
            width_px=1024,
            height_px=1024,
            pixel_width_m=8.06e-9,
            pixel_height_m=8.06e-9,
            center_x_m=1.234e-6,
            center_y_m=-3.456e-6,
        )
        rendered = str(geometry)
        assert rendered.startswith('1024 x 1024 px around ')
        assert 'µm' in rendered  # SI prefix selected by magnitude


# ---------------------------------------------------------------------------
# resample_object / resample_object_to_pixel_size
# ---------------------------------------------------------------------------


def _make_smooth_object(
    pixel_m: float = 2.0e-8,
    width_px: int = 64,
    height_px: int = 64,
    center: ObjectCenter | None = ObjectCenter(x_m=1.0e-6, y_m=-2.0e-6),
) -> Object:
    """A band-limited complex object, the content resampling is expected to preserve."""
    y, x = numpy.mgrid[:height_px, :width_px]
    amplitude = 1.0 - 0.1 * numpy.cos(TWO_PI * x / 40.0)
    phase = 0.01 * (x + y)
    array = (amplitude * numpy.exp(1j * phase))[numpy.newaxis, ...]
    return Object(
        array=array.astype(numpy.complex128),
        pixel_geometry=PixelGeometry(width_m=pixel_m, height_m=pixel_m),
        center=center,
    )


def test_resample_to_the_same_pixel_size_returns_the_input_itself() -> None:
    obj = _make_smooth_object()
    same = resample_object_to_pixel_size(obj, PixelGeometry(width_m=2.0e-8, height_m=2.0e-8))
    # Identity, not equality: the spline at its own nodes is exact only to round-off, so the
    # tolerance guard is what makes a repeated rebuild non-destructive.
    assert same is obj


def test_resample_tolerates_float_noise_in_the_pixel_size() -> None:
    obj = _make_smooth_object()
    noisy = PixelGeometry(width_m=2.0e-8 * (1.0 + 1.0e-12), height_m=2.0e-8)
    assert resample_object_to_pixel_size(obj, noisy) is obj


def test_resample_preserves_extent_and_center_while_changing_the_pixel_count() -> None:
    obj = _make_smooth_object()
    resampled = resample_object_to_pixel_size(obj, PixelGeometry(width_m=1.0e-8, height_m=1.0e-8))

    source = obj.get_geometry()
    target = resampled.get_geometry()

    assert (target.width_px, target.height_px) == (128, 128)
    assert target.width_m == pytest.approx(source.width_m)
    assert target.height_m == pytest.approx(source.height_m)
    assert target.center_x_m == pytest.approx(source.center_x_m)
    assert target.center_y_m == pytest.approx(source.center_y_m)


def test_resample_round_trip_recovers_smooth_content() -> None:
    obj = _make_smooth_object()
    fine = resample_object_to_pixel_size(obj, PixelGeometry(width_m=1.0e-8, height_m=1.0e-8))
    back = resample_object_to_pixel_size(fine, PixelGeometry(width_m=2.0e-8, height_m=2.0e-8))

    assert back.get_array().shape == obj.get_array().shape
    # The fine grid reaches half a pixel past the source into the vacuum fill, and the cubic
    # spline spreads that sliver a few pixels inward, decaying about fourfold per pixel, so
    # compare from four pixels in.
    error = numpy.abs(back.get_array() - obj.get_array())[:, 4:-4, 4:-4]
    assert error.max() < 1.0e-4


def test_resample_commutes_with_a_global_phase() -> None:
    """A reconstruction's global phase is arbitrary, so resampling must not depend on it."""
    obj = _make_smooth_object()
    phase = numpy.exp(0.9j)
    rotated = Object(
        array=phase * obj.get_array(),
        pixel_geometry=obj.get_pixel_geometry(),
        center=obj.get_center(),
    )
    target = ObjectGeometry(
        width_px=80,
        height_px=80,
        pixel_width_m=1.3e-8,
        pixel_height_m=1.3e-8,
        center_x_m=1.0e-6,
        center_y_m=-2.0e-6,
    )

    numpy.testing.assert_allclose(
        resample_object(rotated, target).get_array(),
        phase * resample_object(obj, target).get_array(),
        atol=1e-12,
    )


def test_resample_keeps_fringes() -> None:
    """A strain-like phase grating, compared with the field itself at the target pitch."""
    pixel_m = 2.0e-8

    def grating(x_px: numpy.ndarray, y_px: numpy.ndarray) -> numpy.ndarray:
        return numpy.exp(1.5j * numpy.sin(TWO_PI * (x_px + 0.3 * y_px) / 9.0))

    y, x = numpy.mgrid[:64, :64] - 31.5
    obj = Object(
        array=grating(x, y)[numpy.newaxis, ...],
        pixel_geometry=PixelGeometry(width_m=pixel_m, height_m=pixel_m),
        center=ObjectCenter(x_m=0.0, y_m=0.0),
    )
    target = ObjectGeometry(
        width_px=48,
        height_px=48,
        pixel_width_m=0.73 * pixel_m,
        pixel_height_m=0.73 * pixel_m,
        center_x_m=0.0,
        center_y_m=0.0,
    )
    target_y, target_x = 0.73 * (numpy.mgrid[:48, :48] - 23.5)

    resampled = resample_object(obj, target).get_array()[0]
    expected = grating(target_x, target_y)
    error = numpy.linalg.norm(resampled - expected) / numpy.linalg.norm(expected)

    assert error < 2.0e-2


def test_resample_passes_through_an_object_without_a_pixel_geometry() -> None:
    obj = Object(array=_make_smooth_object().get_array(), pixel_geometry=None, center=None)
    assert resample_object_to_pixel_size(obj, PixelGeometry(width_m=1.0e-8, height_m=1.0e-8)) is obj


def test_resample_without_a_center_does_not_invent_one() -> None:
    obj = _make_smooth_object(center=None)
    resampled = resample_object_to_pixel_size(obj, PixelGeometry(width_m=1.0e-8, height_m=1.0e-8))

    assert resampled.get_array().shape == (1, 128, 128)
    assert resampled.get_pixel_geometry().width_m == pytest.approx(1.0e-8)

    with pytest.raises(ValueError):
        resampled.get_center()


def test_resample_handles_a_two_pixel_axis() -> None:
    array = numpy.ones((1, 2, 2), dtype=numpy.complex128)
    obj = Object(
        array=array,
        pixel_geometry=PixelGeometry(width_m=2.0e-8, height_m=2.0e-8),
        center=ObjectCenter(x_m=0.0, y_m=0.0),
    )
    resampled = resample_object_to_pixel_size(obj, PixelGeometry(width_m=1.0e-8, height_m=1.0e-8))
    assert resampled.get_array().shape == (1, 4, 4)


def test_resample_leaves_an_axis_too_short_to_interpolate_alone() -> None:
    obj = Object(
        array=numpy.ones((1, 1, 1), dtype=numpy.complex128),
        pixel_geometry=PixelGeometry(width_m=2.0e-8, height_m=2.0e-8),
        center=ObjectCenter(x_m=0.0, y_m=0.0),
    )
    assert resample_object_to_pixel_size(obj, PixelGeometry(width_m=1.0e-8, height_m=1.0e-8)) is obj


def test_resample_object_carries_every_layer_and_its_spacing() -> None:
    array = numpy.stack(
        [_make_smooth_object().get_array()[0] * scale for scale in (1.0, 0.5, 0.25)]
    )
    obj = Object(
        array=array,
        pixel_geometry=PixelGeometry(width_m=2.0e-8, height_m=2.0e-8),
        center=ObjectCenter(x_m=0.0, y_m=0.0),
        layer_spacing_m=[1.0e-6, 2.0e-6],
    )

    resampled = resample_object_to_pixel_size(obj, PixelGeometry(width_m=1.0e-8, height_m=1.0e-8))

    assert resampled.get_array().shape == (3, 128, 128)
    assert list(resampled.layer_spacing_m) == [1.0e-6, 2.0e-6]
    # The layers differ by a constant factor, which the resampling must not disturb.
    # Only in the interior: the vacuum fill beyond the source is unit transmission in
    # every layer, so it is deliberately not proportional to the entrance layer.
    numpy.testing.assert_allclose(
        resampled.get_array()[1, 1:-1, 1:-1],
        resampled.get_array()[0, 1:-1, 1:-1] * 0.5,
        rtol=1.0e-12,
    )


def test_resample_object_onto_a_shifted_grid_fills_outside_the_source() -> None:
    obj = _make_smooth_object(center=ObjectCenter(x_m=0.0, y_m=0.0))
    source = obj.get_geometry()
    # Slide the target a full half-width to the right: its right half sees no source.
    target = ObjectGeometry(
        width_px=source.width_px,
        height_px=source.height_px,
        pixel_width_m=source.pixel_width_m,
        pixel_height_m=source.pixel_height_m,
        center_x_m=source.width_m,
        center_y_m=0.0,
    )

    resampled = resample_object(obj, target, fill_value=1.0)
    array = resampled.get_array()

    assert resampled.get_geometry().center_x_m == pytest.approx(source.width_m)
    numpy.testing.assert_allclose(array[0, :, -1], 1.0)


def _wrapped_ramp_rad(height_px: int, width_px: int) -> numpy.ndarray:
    """A phase rising 20 rad across the columns, wrapped into (-pi, pi]."""
    ramp_rad = numpy.tile(numpy.linspace(0.0, 20.0, width_px), (height_px, 1))
    return numpy.angle(numpy.exp(1j * ramp_rad))


def test_unwrap_finite_phase_rad_unwraps_a_finite_phase() -> None:
    unwrapped = unwrap_finite_phase_rad(_wrapped_ramp_rad(16, 64))

    # Unwrapping recovers the ramp up to a whole number of turns.
    numpy.testing.assert_allclose(numpy.diff(unwrapped, axis=1), 20.0 / 63, atol=1e-9)


def test_unwrap_finite_phase_rad_leaves_non_finite_pixels_nan() -> None:
    # skimage's unwrap_phase does not return on a NaN, so a diverged object would hang
    # every caller that unwraps it.
    phase_rad = _wrapped_ramp_rad(16, 64)
    phase_rad[3, 4] = numpy.nan
    phase_rad[10, 40] = numpy.inf

    unwrapped = unwrap_finite_phase_rad(phase_rad)

    assert numpy.argwhere(~numpy.isfinite(unwrapped)).tolist() == [[3, 4], [10, 40]]
    assert numpy.isnan(unwrapped[3, 4]) and numpy.isnan(unwrapped[10, 40])
    numpy.testing.assert_allclose(numpy.diff(unwrapped[0], axis=0), 20.0 / 63, atol=1e-9)
