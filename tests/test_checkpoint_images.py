"""Tests for the checkpoint PNG previews in ptychodus.api.checkpoint_images."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy
import pytest
from PIL import Image
from PIL.PngImagePlugin import PngImageFile

from ptychodus.api.checkpoint_images import (
    compute_probe_position_region,
    crop_object_for_display,
    crop_object_layers_for_display,
    save_loss_plot,
    save_object_images,
    save_object_layer_images,
    save_probe_images,
    standardize_layers_for_display,
    standardize_product_for_display,
)
from ptychodus.api.constants import PI
from ptychodus.api.geometry import PixelGeometry
from ptychodus.api.io import CheckpointImage
from ptychodus.api.object import Object, ObjectCenter
from ptychodus.api.probe import ProbeEnsemble
from ptychodus.api.probe_positions import ProbePosition, ProbePositionSequence
from ptychodus.api.product import LossValue, Product, ProductMetadata

PIXEL_M = 10.0e-9
OBJECT_HEIGHT_PX = 64
OBJECT_WIDTH_PX = 80
PROBE_EXTENT_PX = 16
PROGRESS = 200


def _sample_phase_rad() -> numpy.ndarray:
    """A smooth, centered bump, whose mean gradient over a centered region is zero."""
    y, x = numpy.mgrid[:OBJECT_HEIGHT_PX, :OBJECT_WIDTH_PX]
    y = y - (OBJECT_HEIGHT_PX - 1) / 2
    x = x - (OBJECT_WIDTH_PX - 1) / 2
    return 0.5 * numpy.exp(-(x**2 + y**2) / (2 * 8.0**2))


def _probes(num_modes: int = 2) -> ProbeEnsemble:
    y, x = numpy.mgrid[:PROBE_EXTENT_PX, :PROBE_EXTENT_PX] - PROBE_EXTENT_PX // 2
    gaussian = numpy.exp(-(x**2 + y**2) / (2 * 3.0**2)) * numpy.exp(0.1j * x)
    modes = numpy.stack([gaussian / (mode + 1) for mode in range(num_modes)])
    return ProbeEnsemble(
        array=modes[numpy.newaxis].astype(numpy.complex64),
        opr_weights=None,
        pixel_geometry=PixelGeometry(width_m=PIXEL_M, height_m=PIXEL_M),
    )


def _grid_positions(step_px: float = 4.0, num_side: int = 6) -> ProbePositionSequence:
    offsets_px = (numpy.arange(num_side) - (num_side - 1) / 2) * step_px
    return ProbePositionSequence(
        [
            ProbePosition(index=iy * num_side + ix, x_m=ox * PIXEL_M, y_m=oy * PIXEL_M)
            for iy, oy in enumerate(offsets_px)
            for ix, ox in enumerate(offsets_px)
        ]
    )


def _product(
    object_array: numpy.ndarray, positions: ProbePositionSequence | None = None
) -> Product:
    if object_array.ndim == 2:
        object_array = object_array[numpy.newaxis]

    return Product(
        metadata=ProductMetadata(
            name='test',
            comments='',
            detector_distance_m=2.0,
            photon_energy_eV=10_000.0,
            probe_photon_count=1.0e6,
            exposure_time_s=1.0,
            mass_attenuation_m2_per_kg=0.0,
            tomography_angle_deg=0.0,
        ),
        probe_positions=_grid_positions() if positions is None else positions,
        probes=_probes(),
        object_=Object(
            array=object_array.astype(numpy.complex64),
            pixel_geometry=PixelGeometry(width_m=PIXEL_M, height_m=PIXEL_M),
            center=ObjectCenter(x_m=0.0, y_m=0.0),
            layer_spacing_m=[1.0e-6] * (object_array.shape[0] - 1),
        ),
        losses=[],
    )


def _read_png(path: Path) -> tuple[numpy.ndarray, dict[str, str]]:
    with Image.open(path) as image:
        assert isinstance(image, PngImageFile)
        return numpy.asarray(image.convert('RGBA')), dict(image.text)


def _color_range(text: dict[str, str]) -> tuple[float, float]:
    lower, upper = text['ColorRange'].split()
    return float(lower), float(upper)


def test_probe_position_region_spans_the_probe_centers() -> None:
    product = _product(numpy.ones((OBJECT_HEIGHT_PX, OBJECT_WIDTH_PX)))
    geometry = product.object_.get_geometry()
    x_px = geometry.map_probe_positions_to_object_x_px(product.probe_positions)
    y_px = geometry.map_probe_positions_to_object_y_px(product.probe_positions)

    region = compute_probe_position_region(product.object_, product.probe_positions)

    assert (region.row_begin, region.row_end) == (
        int(numpy.floor(y_px.min())),
        int(numpy.ceil(y_px.max())) + 1,
    )
    assert (region.column_begin, region.column_end) == (
        int(numpy.floor(x_px.min())),
        int(numpy.ceil(x_px.max())) + 1,
    )
    assert region.weights.shape == (region.height_px, region.width_px)


def test_probe_position_region_is_clamped_to_the_array() -> None:
    positions = _grid_positions(step_px=40.0)
    product = _product(numpy.ones((OBJECT_HEIGHT_PX, OBJECT_WIDTH_PX)), positions)

    region = compute_probe_position_region(product.object_, positions)

    assert (region.row_begin, region.row_end) == (0, OBJECT_HEIGHT_PX)
    assert (region.column_begin, region.column_end) == (0, OBJECT_WIDTH_PX)


def test_probe_position_region_refuses_positions_off_the_array() -> None:
    far = ProbePositionSequence([ProbePosition(index=0, x_m=1.0, y_m=1.0)])
    product = _product(numpy.ones((OBJECT_HEIGHT_PX, OBJECT_WIDTH_PX)), far)

    with pytest.raises(ValueError):
        compute_probe_position_region(product.object_, far)

    # The display then falls back to the whole array.
    assert crop_object_for_display(product).shape == (OBJECT_HEIGHT_PX, OBJECT_WIDTH_PX)


def test_standardization_removes_the_phase_offset_and_ramp() -> None:
    sample_rad = _sample_phase_rad()
    y, x = numpy.mgrid[:OBJECT_HEIGHT_PX, :OBJECT_WIDTH_PX]
    tilted_rad = sample_rad + 1.3 + 0.4 * x - 0.25 * y
    product = _product(numpy.exp(1j * tilted_rad))

    cropped = crop_object_for_display(standardize_product_for_display(product))
    region = compute_probe_position_region(product.object_, product.probe_positions)
    expected_rad = region.crop(sample_rad)
    shown_rad = numpy.angle(cropped)

    # Up to a constant: what is left is the sample, not the tilt.
    residual_rad = shown_rad - expected_rad
    assert numpy.ptp(residual_rad - residual_rad.mean()) < 0.05


def test_a_multislice_object_is_shown_as_its_layer_product() -> None:
    rng = numpy.random.default_rng(0)
    layers = numpy.exp(1j * rng.uniform(-0.3, 0.3, (3, OBJECT_HEIGHT_PX, OBJECT_WIDTH_PX)))
    product = _product(layers)
    region = compute_probe_position_region(product.object_, product.probe_positions)

    numpy.testing.assert_allclose(
        crop_object_for_display(product),
        region.crop(product.object_.get_layers_flattened()),
    )


def test_a_diverged_product_is_shown_unstandardized() -> None:
    object_array = numpy.ones((OBJECT_HEIGHT_PX, OBJECT_WIDTH_PX), dtype=complex)
    object_array[30, 40] = numpy.nan
    product = _product(object_array)

    assert standardize_product_for_display(product) is product


def test_object_images_map_the_percentiles_and_record_them(tmp_path: Path) -> None:
    rng = numpy.random.default_rng(1)
    cropped = numpy.exp(1j * rng.uniform(-1.0, 1.0, (20, 30))) * rng.uniform(0.8, 1.0, (20, 30))
    pixel_geometry = PixelGeometry(width_m=PIXEL_M, height_m=PIXEL_M)

    records = save_object_images(tmp_path, PROGRESS, cropped, pixel_geometry)

    assert [record.image for record in records] == [
        CheckpointImage.OBJECT_PHASE,
        CheckpointImage.OBJECT_AMPLITUDE,
    ]
    rgba, text = _read_png(tmp_path / 'images' / 'object_amplitude.000200.png')
    assert rgba.shape == (20, 30, 4)
    numpy.testing.assert_allclose(
        _color_range(text), numpy.percentile(numpy.abs(cropped), [1.0, 99.0]), rtol=1e-6
    )
    assert text['Colormap'] == 'gray'
    assert text['NonFinitePixels'] == '0'
    assert text['Progress'] == str(PROGRESS)
    assert (tmp_path / 'images' / 'object_phase.000200.png').is_file()


def test_non_finite_object_pixels_are_transparent_and_counted(tmp_path: Path) -> None:
    rng = numpy.random.default_rng(2)
    cropped = numpy.exp(1j * rng.uniform(-1.0, 1.0, (20, 30))) * rng.uniform(0.8, 1.0, (20, 30))
    cropped[4, 7] = numpy.nan
    cropped[12, 3] = numpy.inf
    pixel_geometry = PixelGeometry(width_m=PIXEL_M, height_m=PIXEL_M)

    records = save_object_images(tmp_path, PROGRESS, cropped, pixel_geometry)

    assert [record.num_nonfinite_pixels for record in records] == [2, 2]
    rgba, text = _read_png(tmp_path / 'images' / 'object_amplitude.000200.png')
    assert rgba[4, 7, 3] == 0 and rgba[12, 3, 3] == 0
    assert numpy.count_nonzero(rgba[..., 3] == 0) == 2
    finite = numpy.abs(cropped)[numpy.isfinite(cropped)]
    numpy.testing.assert_allclose(
        _color_range(text), numpy.percentile(finite, [1.0, 99.0]), rtol=1e-6
    )
    assert text['NonFinitePixels'] == '2'


def test_an_all_non_finite_image_is_not_written(tmp_path: Path) -> None:
    cropped = numpy.full((5, 6), numpy.nan, dtype=complex)

    records = save_object_images(
        tmp_path, PROGRESS, cropped, PixelGeometry(width_m=PIXEL_M, height_m=PIXEL_M)
    )

    assert [record.is_written for record in records] == [False, False]
    assert not (tmp_path / 'images').exists()


def test_probe_images_show_the_mean_probe_modes_side_by_side(tmp_path: Path) -> None:
    probes = _probes(num_modes=3)

    save_probe_images(tmp_path, PROGRESS, probes)

    amplitude_rgba, amplitude_text = _read_png(tmp_path / 'images' / 'probe_amplitude.000200.png')
    phase_rgba, phase_text = _read_png(tmp_path / 'images' / 'probe_phase.000200.png')
    expected_shape = probes.get_mean_probe().get_incoherent_modes_flattened().shape
    assert amplitude_rgba.shape[:2] == expected_shape == (PROBE_EXTENT_PX, 3 * PROBE_EXTENT_PX)
    assert phase_rgba.shape[:2] == expected_shape

    lower, upper = _color_range(amplitude_text)
    assert lower == 0.0
    assert upper == pytest.approx(float(numpy.abs(probes.get_array()).max()), rel=1e-6)
    assert _color_range(phase_text) == pytest.approx((-PI, PI), rel=1e-8)
    assert phase_text['Colormap'] == 'cyclic_grey_15_85_c0_s25'


def test_the_loss_plot_needs_a_finite_loss(tmp_path: Path) -> None:
    assert not save_loss_plot(tmp_path, PROGRESS, [LossValue(epoch=1, value=float('nan'))])
    assert not (tmp_path / 'images').exists()

    losses = [LossValue(epoch=epoch, value=1.0 / epoch) for epoch in range(1, 11)]
    losses.append(LossValue(epoch=11, value=float('inf')))

    assert save_loss_plot(tmp_path, PROGRESS, losses)
    assert (tmp_path / 'images' / 'loss.000200.png').is_file()


def test_a_standardized_product_keeps_its_positions_and_losses() -> None:
    product = replace(
        _product(numpy.exp(1j * _sample_phase_rad())), losses=[LossValue(epoch=1, value=0.5)]
    )

    standardized = standardize_product_for_display(product)

    assert standardized.probe_positions is product.probe_positions
    assert standardized.losses == product.losses


def test_layers_are_cropped_like_the_layer_product() -> None:
    rng = numpy.random.default_rng(3)
    layers = numpy.exp(1j * rng.uniform(-0.3, 0.3, (3, OBJECT_HEIGHT_PX, OBJECT_WIDTH_PX)))
    product = _product(layers)

    cropped = crop_object_layers_for_display(product)

    assert cropped.shape == (3, *crop_object_for_display(product).shape)


def test_each_layer_loses_its_own_ramp() -> None:
    sample_rad = _sample_phase_rad()
    y, x = numpy.mgrid[:OBJECT_HEIGHT_PX, :OBJECT_WIDTH_PX]
    tilts_rad = [0.3 * x, -0.2 * y, 0.1 * x + 0.15 * y]
    layers = numpy.stack([numpy.exp(1j * (sample_rad + tilt)) for tilt in tilts_rad])
    product = _product(layers)
    region = compute_probe_position_region(product.object_, product.probe_positions)

    standardized = standardize_layers_for_display(product)

    for number in range(3):
        residual_rad = numpy.angle(region.crop(standardized.get_layer(number))) - region.crop(
            sample_rad
        )
        assert numpy.ptp(residual_rad - residual_rad.mean()) < 0.05

    assert list(standardized.layer_spacing_m) == list(product.object_.layer_spacing_m)


def test_a_non_finite_layer_is_left_as_reconstructed() -> None:
    layers = numpy.ones((2, OBJECT_HEIGHT_PX, OBJECT_WIDTH_PX), dtype=complex)
    layers[1, 30, 40] = numpy.nan
    product = _product(layers)

    standardized = standardize_layers_for_display(product)

    numpy.testing.assert_array_equal(standardized.get_layer(1), product.object_.get_layer(1))


def test_layer_images_share_one_color_range(tmp_path: Path) -> None:
    rng = numpy.random.default_rng(4)
    cropped_layers = rng.uniform(0.5, 1.0, (3, 20, 30)) * numpy.exp(
        1j * rng.uniform(-1.0, 1.0, (3, 20, 30))
    )
    cropped_layers[1, 2, 3] = numpy.nan

    records = save_object_layer_images(
        tmp_path, PROGRESS, cropped_layers, PixelGeometry(width_m=PIXEL_M, height_m=PIXEL_M)
    )

    names = sorted(path.name for path in (tmp_path / 'images').glob('*.png'))
    assert names == sorted(
        f'object_layer{number:02d}_{quantity}.000200.png'
        for number in range(3)
        for quantity in ('phase', 'amplitude')
    )
    finite_amplitudes = numpy.abs(cropped_layers)[numpy.isfinite(cropped_layers)]
    expected = numpy.percentile(finite_amplitudes, [1.0, 99.0])

    for number in range(3):
        _, text = _read_png(tmp_path / 'images' / f'object_layer{number:02d}_amplitude.000200.png')
        numpy.testing.assert_allclose(_color_range(text), expected, rtol=1e-6)
        assert text['Title'] == f'object_layer{number:02d}_amplitude'

    counts = {record.label: record.num_nonfinite_pixels for record in records}
    assert counts['object_layer01_amplitude'] == 1
    assert counts['object_layer00_amplitude'] == 0
