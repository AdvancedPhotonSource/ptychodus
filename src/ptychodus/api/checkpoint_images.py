"""PNG previews of a reconstruction checkpoint: object and probe images, loss and probe positions.

The images are for viewing only; the checkpoint product written at the same progress holds the
values. Object and probe images are bare, one PNG pixel per array pixel, and each records in
its PNG text metadata how its values map to gray levels, since it carries no colorbar. A
non-finite value becomes a fully transparent pixel and takes no part in any statistic, so a
diverging reconstruction still renders and shows where it diverged.

Figures are built through :class:`~matplotlib.figure.Figure` rather than ``pyplot``, whose
global registry a long reconstruction loop would otherwise have to clear after every image.
"""

from __future__ import annotations
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
import logging
import math

from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import matplotlib.image
import numpy

from ptychodus import VERSION_STRING

from .affine import AffineTransformComponents
from .analyze import ProbePositionsComparisonReport
from .constants import PI
from .geometry import PixelGeometry
from .io import CheckpointImage
from .metrics import (
    ScoringRegion,
    compute_product_scoring_region,
    estimate_reconstruction_ambiguities,
)
from .object import Object
from .probe import ProbeEnsemble
from .probe_positions import ProbePositionSequence
from .product import LossValue, Product
from .typing import ComplexArrayType, RealArrayType
from .visualize import ComplexComponent, visualize_real_values

__all__ = [
    'CheckpointImageRecord',
    'compute_probe_position_region',
    'crop_object_for_display',
    'crop_object_layers_for_display',
    'save_affine_history_plot',
    'save_loss_plot',
    'save_object_images',
    'save_object_layer_images',
    'save_probe_images',
    'save_probe_positions_plot',
    'standardize_layers_for_display',
    'standardize_product_for_display',
]

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CheckpointImageRecord:
    """What one object or probe image held: its pixel count and how many were non-finite.

    An image whose every pixel is non-finite is not written, as it would show nothing.
    """

    image: CheckpointImage
    num_pixels: int
    num_nonfinite_pixels: int
    layer_number: int | None = None

    @property
    def is_written(self) -> bool:
        return self.num_nonfinite_pixels < self.num_pixels

    @property
    def label(self) -> str:
        """The image's file name without progress or extension, e.g. ``object_layer01_phase``."""
        path = self.image.checkpoint_path(Path(), 0, layer_number=self.layer_number)
        return path.name.partition('.')[0]


def compute_probe_position_region(
    object_: Object, positions: ProbePositionSequence
) -> ScoringRegion:
    """Return the bounding box of the probe positions in `object_`'s pixels, with unit weights.

    The box spans the probe centers, clamped to the object array, so it shows the whole
    scanned field whatever the scan's shape. Non-finite positions are left out.

    Raises:
        ValueError: If no position is finite, or the box covers no pixel of the array.
    """
    geometry = object_.get_geometry()
    x_px = geometry.map_probe_positions_to_object_x_px(positions)
    y_px = geometry.map_probe_positions_to_object_y_px(positions)
    finite = numpy.logical_and(numpy.isfinite(x_px), numpy.isfinite(y_px))

    if not finite.any():
        raise ValueError('No finite probe position to bound.')

    row_begin = max(0, math.floor(float(numpy.min(y_px[finite]))))
    row_end = min(object_.height_px, math.ceil(float(numpy.max(y_px[finite]))) + 1)
    column_begin = max(0, math.floor(float(numpy.min(x_px[finite]))))
    column_end = min(object_.width_px, math.ceil(float(numpy.max(x_px[finite]))) + 1)

    if row_end <= row_begin or column_end <= column_begin:
        raise ValueError('The probe positions bound no pixel of the object.')

    return ScoringRegion(
        array_shape=(object_.height_px, object_.width_px),
        row_begin=row_begin,
        row_end=row_end,
        column_begin=column_begin,
        column_end=column_end,
        weights=numpy.ones((row_end - row_begin, column_end - column_begin)),
    )


def standardize_product_for_display(product: Product, *, erosion_divisor: int = 8) -> Product:
    """Remove the object's phase offset and linear phase ramp, estimated over its converged region.

    The ramp is fitted over :func:`~ptychodus.api.metrics.compute_product_scoring_region`, and
    the probe takes the complementary correction, so the two stay consistent. Where no
    region or no finite estimate exists -- an unilluminated or diverged product -- the
    product is returned unchanged.

    Args:
        product: The product to standardize.
        erosion_divisor: See :func:`~ptychodus.api.metrics.compute_product_scoring_region`.
    """
    obj = product.object_

    try:
        region = compute_product_scoring_region(
            product, (obj.height_px, obj.width_px), erosion_divisor=erosion_divisor
        )
        ambiguities = estimate_reconstruction_ambiguities(
            product, weights=region.get_array_weights()
        )
    except ValueError as exc:
        logger.debug('Showing the object unstandardized: %s', exc)
        return product

    return ambiguities.standardize_product(product)


def crop_object_for_display(product: Product) -> ComplexArrayType:
    """Return the object's layer product, cropped to :func:`compute_probe_position_region`.

    A multislice object is shown as the product of its layers, its total transmission. When
    the probe positions bound no region, the whole array is returned.
    """
    flattened = product.object_.get_layers_flattened()

    try:
        region = compute_probe_position_region(product.object_, product.probe_positions)
    except ValueError as exc:
        logger.debug('Showing the whole object array: %s', exc)
        return flattened

    return region.crop(flattened)


def standardize_layers_for_display(product: Product, *, erosion_divisor: int = 8) -> Object:
    """Remove each layer's own phase offset and linear phase ramp, for showing layers apart.

    :func:`standardize_product_for_display` corrects the layer product through layer 0
    alone, which is exact for the product but leaves any ramp the other layers carry. Each
    layer is instead estimated and corrected as a one-layer object over the same converged
    region. A layer with no finite estimate is left as reconstructed, as is every layer
    when the product has no converged region.

    Args:
        product: The product whose layers are standardized.
        erosion_divisor: See :func:`~ptychodus.api.metrics.compute_product_scoring_region`.
    """
    obj = product.object_

    try:
        weights = compute_product_scoring_region(
            product, (obj.height_px, obj.width_px), erosion_divisor=erosion_divisor
        ).get_array_weights()
    except ValueError as exc:
        logger.debug('Showing the layers unstandardized: %s', exc)
        return obj

    layers: list[ComplexArrayType] = []

    for number in range(obj.num_layers):
        layer_product = replace(
            product,
            object_=Object(
                array=obj.get_layer(number),
                pixel_geometry=obj.get_pixel_geometry(),
                center=obj.get_center(),
            ),
        )

        try:
            ambiguities = estimate_reconstruction_ambiguities(layer_product, weights=weights)
        except ValueError as exc:
            logger.debug('Showing layer %d unstandardized: %s', number, exc)
            layers.append(obj.get_layer(number))
        else:
            standardized = ambiguities.standardize_product(layer_product)
            layers.append(standardized.object_.get_layer(0))

    return Object(
        array=numpy.stack(layers),
        pixel_geometry=obj.get_pixel_geometry(),
        center=obj.get_center(),
        layer_spacing_m=list(obj.layer_spacing_m),
    )


def crop_object_layers_for_display(product: Product) -> ComplexArrayType:
    """Return every layer of the object, cropped to :func:`compute_probe_position_region`.

    The result is ``(layers, height, width)``, the crop :func:`crop_object_for_display`
    takes of the layer product. When the probe positions bound no region, the whole
    arrays are returned.
    """
    array = product.object_.get_array()

    try:
        region = compute_probe_position_region(product.object_, product.probe_positions)
    except ValueError as exc:
        logger.debug('Showing the whole object arrays: %s', exc)
        return array

    return region.crop(array)


def save_object_images(
    directory: Path,
    progress: int,
    cropped: ComplexArrayType,
    pixel_geometry: PixelGeometry,
    *,
    colormap: str = 'gray',
    percentile_low: float = 1.0,
    percentile_high: float = 99.0,
) -> list[CheckpointImageRecord]:
    """Write the unwrapped phase and the amplitude of `cropped` as checkpoint images.

    Each color range runs from the `percentile_low` to the `percentile_high` percentile of
    the image's finite values, clipped, so a few outlying pixels do not wash out the rest.

    Args:
        directory: The reconstruction's output directory.
        progress: The checkpoint's progress, which numbers the files.
        cropped: The complex object to show, as :func:`crop_object_for_display` returns it.
        pixel_geometry: The object's pixel size.
        colormap: Colormap for both images.
        percentile_low: Percentile mapped to black.
        percentile_high: Percentile mapped to white.
    """
    records: list[CheckpointImageRecord] = []
    valid = _invalidate_nonfinite(cropped)

    for image, component, units in (
        (CheckpointImage.OBJECT_PHASE, ComplexComponent.UNWRAPPED_PHASE_RAD, 'rad'),
        (CheckpointImage.OBJECT_AMPLITUDE, ComplexComponent.AMPLITUDE, 'dimensionless'),
    ):
        values = component.extract_component(valid)
        value_min, value_max = _compute_percentile_range(values, percentile_low, percentile_high)
        records.append(
            _save_component_image(
                image.checkpoint_path(directory, progress),
                image,
                component,
                values,
                pixel_geometry,
                units=units,
                colormap=colormap,
                value_min=value_min,
                value_max=value_max,
                progress=progress,
            )
        )

    return records


def save_object_layer_images(
    directory: Path,
    progress: int,
    cropped_layers: ComplexArrayType,
    pixel_geometry: PixelGeometry,
    *,
    colormap: str = 'gray',
    percentile_low: float = 1.0,
    percentile_high: float = 99.0,
) -> list[CheckpointImageRecord]:
    """Write the unwrapped phase and the amplitude of each layer as checkpoint images.

    Each quantity's color range is taken over the finite values of every layer together,
    so equal gray levels mean equal values from one layer to the next. Layer 00 is the
    entrance layer.

    Args:
        directory: The reconstruction's output directory.
        progress: The checkpoint's progress, which numbers the files.
        cropped_layers: The ``(layers, height, width)`` object to show, as
            :func:`crop_object_layers_for_display` returns it.
        pixel_geometry: The object's pixel size.
        colormap: Colormap for every image.
        percentile_low: Percentile mapped to black.
        percentile_high: Percentile mapped to white.
    """
    records: list[CheckpointImageRecord] = []
    valid = _invalidate_nonfinite(cropped_layers)

    for image, component, units in (
        (CheckpointImage.OBJECT_LAYER_PHASE, ComplexComponent.UNWRAPPED_PHASE_RAD, 'rad'),
        (CheckpointImage.OBJECT_LAYER_AMPLITUDE, ComplexComponent.AMPLITUDE, 'dimensionless'),
    ):
        # Unwrapping is spatial, so each layer is extracted on its own.
        values = numpy.stack([component.extract_component(layer) for layer in valid])
        value_min, value_max = _compute_percentile_range(values, percentile_low, percentile_high)

        for number, layer_values in enumerate(values):
            records.append(
                _save_component_image(
                    image.checkpoint_path(directory, progress, layer_number=number),
                    image,
                    component,
                    layer_values,
                    pixel_geometry,
                    units=units,
                    colormap=colormap,
                    value_min=value_min,
                    value_max=value_max,
                    progress=progress,
                    layer_number=number,
                )
            )

    return records


def save_probe_images(
    directory: Path,
    progress: int,
    probes: ProbeEnsemble,
    *,
    amplitude_colormap: str = 'gray',
    phase_colormap: str = 'cyclic_grey_15_85_c0_s25',
) -> list[CheckpointImageRecord]:
    """Write the amplitude and the wrapped phase of the probe standing for the scan.

    The probe is :meth:`~ptychodus.api.probe.ProbeEnsemble.get_mean_probe`, its incoherent
    modes side by side. The amplitude runs linearly from zero to the largest value across
    all modes, so their powers compare. The phase is not unwrapped, since outside the
    probe's support it is noise, and spans a fixed -pi to pi through a cyclic colormap, so a
    wrap shows no edge.

    Args:
        directory: The reconstruction's output directory.
        progress: The checkpoint's progress, which numbers the files.
        probes: The probes to show.
        amplitude_colormap: Colormap for the amplitude.
        phase_colormap: Colormap for the phase; a cyclic one keeps wraps seamless.
    """
    probe = probes.get_mean_probe()
    modes = _invalidate_nonfinite(probe.get_incoherent_modes_flattened())
    pixel_geometry = probe.get_pixel_geometry()
    return [
        _save_component_image(
            CheckpointImage.PROBE_AMPLITUDE.checkpoint_path(directory, progress),
            CheckpointImage.PROBE_AMPLITUDE,
            ComplexComponent.AMPLITUDE,
            ComplexComponent.AMPLITUDE.extract_component(modes),
            pixel_geometry,
            units='dimensionless',
            colormap=amplitude_colormap,
            value_min=0.0,
            value_max=None,
            progress=progress,
        ),
        _save_component_image(
            CheckpointImage.PROBE_PHASE.checkpoint_path(directory, progress),
            CheckpointImage.PROBE_PHASE,
            ComplexComponent.PHASE_RAD,
            ComplexComponent.PHASE_RAD.extract_component(modes),
            pixel_geometry,
            units='rad',
            colormap=phase_colormap,
            value_min=-PI,
            value_max=PI,
            progress=progress,
        ),
    ]


def save_loss_plot(directory: Path, progress: int, losses: Sequence[LossValue]) -> bool:
    """Plot the loss against epoch on a log scale; return whether a plot was written.

    Only finite losses are plotted and summarized. Nothing is written when there are none.
    """
    epochs = numpy.array([loss.epoch for loss in losses], dtype=float)
    values = numpy.array([loss.value for loss in losses], dtype=float)
    finite = numpy.logical_and(numpy.isfinite(values), values > 0.0)

    if not finite.any():
        return False

    title = f'Min loss {numpy.min(values[finite]):.3e}; final loss {values[finite][-1]:.3e}'
    num_omitted = values.size - int(numpy.count_nonzero(finite))

    if num_omitted > 0:
        title += f' ({num_omitted} non-finite or non-positive omitted)'

    figure, axes = _create_figure()
    axes.plot(epochs[finite], values[finite], '.-')
    axes.set_yscale('log')
    axes.set_xlabel('Epoch')
    axes.set_ylabel('Loss')
    axes.set_title(title)
    axes.grid(True)
    _save_figure(figure, CheckpointImage.LOSS, directory, progress)
    return True


def save_probe_positions_plot(
    directory: Path, progress: int, report: ProbePositionsComparisonReport
) -> None:
    """Plot the initial and the refined probe positions on shared axes.

    `report` compares the initial positions (its reference) with the refined ones (its
    test), paired by scan index. Axes are in micrometers with y inverted, as the GUI draws
    positions.
    """
    initial_xy_um = report.reference_xy_m * 1e6
    refined_xy_um = (report.reference_xy_m + report.displacement_xy_m) * 1e6
    rms_nm = report.scalars.rms_magnitude_m * 1e9

    figure, axes = _create_figure()
    axes.plot(initial_xy_um[:, 0], initial_xy_um[:, 1], '.', markersize=2, label='Initial')
    axes.plot(refined_xy_um[:, 0], refined_xy_um[:, 1], '.', markersize=2, label='Refined')
    axes.invert_yaxis()
    axes.set_aspect('equal')
    axes.set_xlabel('x [\N{MICRO SIGN}m]')
    axes.set_ylabel('y [\N{MICRO SIGN}m]')
    axes.set_title(f'RMS displacement {rms_nm:.2f} nm')
    axes.legend()
    axes.grid(True)
    _save_figure(figure, CheckpointImage.PROBE_POSITIONS, directory, progress)


def save_affine_history_plot(
    directory: Path,
    progress: int,
    progresses: Sequence[int],
    components: Sequence[AffineTransformComponents],
) -> None:
    """Plot how the affine part of the position refinement evolved across checkpoints.

    `components` holds one fit per entry of `progresses`; each panel is one of its four
    numbers, with asymmetry in percent and the angles in degrees.
    """
    panels = (
        ('Scale', [c.scale for c in components]),
        ('Asymmetry [%]', [100.0 * c.asymmetry for c in components]),
        ('Rotation [deg]', [math.degrees(c.rotation_rad) for c in components]),
        ('Shear [deg]', [math.degrees(c.shear_rad) for c in components]),
    )
    figure = Figure(figsize=(8.0, 6.4), dpi=100, layout='constrained')
    FigureCanvasAgg(figure)

    for number, (label, values) in enumerate(panels):
        axes = figure.add_subplot(2, 2, number + 1)
        axes.plot(progresses, values, 'o-')
        axes.set_xlabel('Progress')
        axes.set_ylabel(label)
        axes.grid(True)

    _save_figure(figure, CheckpointImage.PROBE_POSITIONS_AFFINE, directory, progress)


def _save_component_image(
    path: Path,
    image: CheckpointImage,
    component: ComplexComponent,
    values: RealArrayType,
    pixel_geometry: PixelGeometry,
    *,
    units: str,
    colormap: str,
    value_min: float | None,
    value_max: float | None,
    progress: int,
    layer_number: int | None = None,
) -> CheckpointImageRecord:
    finite = numpy.isfinite(values)
    record = CheckpointImageRecord(
        image=image,
        num_pixels=int(values.size),
        num_nonfinite_pixels=int(values.size - numpy.count_nonzero(finite)),
        layer_number=layer_number,
    )

    if not record.is_written:
        return record

    # Non-finite pixels are given a finite placeholder that cannot widen the color range,
    # then made transparent, so the rendering never sees them.
    placeholder = float(numpy.min(values[finite]))
    visualization = visualize_real_values(
        component.display_name,
        numpy.where(finite, values, placeholder),
        pixel_geometry,
        colormap,
        value_min=value_min,
        value_max=value_max,
        clip=True,
    )
    rgba = numpy.array(visualization.get_image_rgba(), dtype=float)
    rgba[numpy.logical_not(finite)] = 0.0
    color_range = visualization.get_color_value_range()

    path.parent.mkdir(parents=True, exist_ok=True)
    matplotlib.image.imsave(
        path,
        rgba,
        format='png',
        metadata={
            'Software': VERSION_STRING,
            'Title': record.label,
            'Description': f'{component.display_name} [{units}], colormap {colormap}',
            'Colormap': colormap,
            'ColorRange': f'{color_range.lower:.9g} {color_range.upper:.9g}',
            'PixelSize': f'{pixel_geometry.width_m:.9g} {pixel_geometry.height_m:.9g}',
            'Progress': str(progress),
            'NonFinitePixels': str(record.num_nonfinite_pixels),
        },
    )
    return record


def _compute_percentile_range(
    values: RealArrayType, percentile_low: float, percentile_high: float
) -> tuple[float | None, float | None]:
    finite_values = values[numpy.isfinite(values)]

    if finite_values.size == 0:
        return None, None

    value_low, value_high = numpy.percentile(finite_values, [percentile_low, percentile_high])
    return float(value_low), float(value_high)


def _invalidate_nonfinite(array: ComplexArrayType) -> ComplexArrayType:
    # A complex value with an infinite part has a finite angle -- the phase of inf + 0j is
    # zero -- so every component would otherwise draw a pixel that holds no value.
    return numpy.where(numpy.isfinite(array), array, numpy.nan + 0j).astype(array.dtype)


def _create_figure() -> tuple[Figure, Axes]:
    figure = Figure(figsize=(6.4, 4.8), dpi=100, layout='constrained')
    FigureCanvasAgg(figure)
    return figure, figure.add_subplot(111)


def _save_figure(figure: Figure, image: CheckpointImage, directory: Path, progress: int) -> None:
    path = image.checkpoint_path(directory, progress)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        path,
        format='png',
        metadata={
            'Software': VERSION_STRING,
            'Title': image.name.lower(),
            'Progress': str(progress),
        },
    )
