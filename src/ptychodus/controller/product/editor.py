from __future__ import annotations

from enum import Enum, IntEnum
from typing import Any, Final
import logging

from PyQt5.QtCore import (
    QAbstractItemModel,
    QAbstractTableModel,
    QModelIndex,
    QObject,
    QSortFilterProxyModel,
    Qt,
)
from PyQt5.QtGui import QBrush
from PyQt5.QtWidgets import (
    QComboBox,
    QMessageBox,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QWidget,
)

from ptychodus.api.constants import LengthUnit
from ptychodus.api.diffraction import Polarization
from ptychodus.api.defocus import DefocusEstimate, DefocusMethod
from ptychodus.api.propagate import ExitWavePropagation
from ptychodus.api.scattering.geometry import ScatteringIssue, find_scattering_issues
from ptychodus.model.observer import Observable, Observer

from ...model.diffraction import (
    AssembledDiffractionDataset,
    DiffractionDatasetRepository,
    DiffractionDatasetRepositoryObserver,
)
from ..diffraction.dataset import UNBOUND_DATASET, DiffractionDatasetComboModel
from ...model.product import ProductAPI, ProductRepositoryItem
from ...view.product import ProductEditorDialog
from ..helpers import create_brush_for_editable_cell

logger = logging.getLogger(__name__)


class _Row(Enum):
    """Every row of ProductPropertyTableModel: its order, its label and whether it edits.

    The member value pairs the display label with editability, and the position comes
    from declaration order rather than being written out, so a row cannot be added to
    the ordering and forgotten in the labels or the editable set. Those were three
    structures that had to be kept aligned by hand, and nothing could pin that
    alignment: CLAUDE.md puts this file outside the tested surface.

    An enum rather than module-level ints so that ``match`` arms are value patterns:
    a bare name would be a capture pattern that swallows every row.
    """

    PHOTON_WAVELENGTH_NM = ('Photon Wavelength [nm]', False)
    PROBE_WAVENUMBER_PER_NM = ('Probe Wavenumber [1/nm]', False)
    PROBE_ANGULAR_WAVENUMBER_RAD_PER_NM = ('Probe Angular Wavenumber [rad/nm]', False)
    PROBE_PHOTON_FLUX_PER_S = ('Probe Photon Flux [ph/s]', False)
    PROBE_POWER_W = ('Probe Power [W]', False)
    OBJECT_PLANE_PIXEL_WIDTH_NM = ('Object Plane Pixel Width [nm]', False)
    OBJECT_PLANE_PIXEL_HEIGHT_NM = ('Object Plane Pixel Height [nm]', False)
    EXPOSURE_TIME_S = ('Exposure Time [s]', True)
    I0_PHOTONS_PER_COUNT = ('I0 Calibration [photons/count]', True)
    MASS_ATTENUATION_M2_PER_KG = ('Mass Attenuation [m\u00b2/kg]', True)
    TOMOGRAPHY_ANGLE_DEG = ('Tomography Angle [deg]', True)
    TILT_ANGLE_DEG = ('XMCD Tilt Angle [deg]', True)
    POLARIZATION = ('Polarization', True)
    FRESNEL_NUMBER = ('Fresnel Number', False)
    DETECTOR_NUMERICAL_APERTURE = ('Detector Numerical Aperture', False)
    DEPTH_OF_FIELD_NM = ('Depth of Field [nm]', False)
    MAGNIFICATION = ('Magnification', False)
    OBJECT_PLANE_PROPAGATION_DISTANCE_MM = ('Object-Plane Propagation Distance [mm]', False)
    DIFFRACTION_DATASET = ('Diffraction Dataset', True)
    FOCUS_OBJECT_DISTANCE_MM = ('Focus-Object Distance [mm]', True)
    DEFOCUS_DISTANCE_MM = ('Defocus Distance [mm]', True)
    EXIT_WAVE_PROPAGATION = ('Exit Wave Propagation', True)
    TWO_THETA_DEG = ('Two Theta [deg]', True)
    DETECTOR_GAMMA_DEG = ('Detector Gamma [deg]', True)
    INCIDENCE_ANGLE_DEG = ('Incidence Angle [deg]', True)
    SCATTERING_GEOMETRY = ('Scattering Geometry', False)

    def __init__(self, label: str, editable: bool) -> None:
        self.label = label
        self.editable = editable
        # Members already defined when this one is constructed, which is its position.
        self.index = len(self.__class__.__members__)

    @classmethod
    def from_index(cls, index: int) -> _Row:
        """The row at `index`.

        Raises:
            IndexError: for a row outside the table, which the model's own
                ``rowCount`` makes impossible and so would be a bug rather than input.
        """
        if index < 0:
            raise IndexError(f'Row index {index} is negative.')

        return list(cls)[index]


# The cell reads as a named choice rather than the stored enum value.
EXIT_WAVE_PROPAGATION_CHOICES: Final[dict[ExitWavePropagation, str]] = {
    ExitWavePropagation.FRAUNHOFER: 'Fraunhofer (far field)',
    ExitWavePropagation.FRESNEL_TRANSFORM: 'Fresnel transform',
    ExitWavePropagation.ANGULAR_SPECTRUM: 'Angular spectrum (near field)',
}


def parse_exit_wave_propagation_label(text: str) -> ExitWavePropagation | None:
    """The propagation an `EXIT_WAVE_PROPAGATION_CHOICES` label names, or None for another text."""
    for propagation, label in EXIT_WAVE_PROPAGATION_CHOICES.items():
        if label == text:
            return propagation

    return None


class _Col(IntEnum):
    """Column order of ProductPropertyTableModel.

    An enum for the same reason as _Row: bare names in a ``match`` arm are capture
    patterns, not value patterns.
    """

    PROPERTY = 0
    VALUE = 1


class ProductPropertyTableModel(QAbstractTableModel):
    def __init__(
        self,
        product_item: ProductRepositoryItem,
        diffraction_repository: DiffractionDatasetRepository,
        editable_item_brush: QBrush,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._product_item = product_item
        self._diffraction_repository = diffraction_repository
        self._editable_item_brush = editable_item_brush
        self._header = ['Property', 'Value']

    def flags(self, index: QModelIndex) -> Qt.ItemFlags:
        value = super().flags(index)

        # Only the Value column is editable: the Property column holds the row's
        # read-only label, and setData keys off the row alone.
        if index.isValid() and index.column() == _Col.VALUE:
            if _Row.from_index(index.row()).editable:
                value |= Qt.ItemFlag.ItemIsEditable

        return value

    def headerData(  # noqa: N802
        self,
        section: int,
        orientation: Qt.Orientation,
        role: int = Qt.ItemDataRole.DisplayRole,
    ) -> Any:
        if orientation == Qt.Orientation.Horizontal and role == Qt.ItemDataRole.DisplayRole:
            return self._header[section]

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        if index.isValid():
            if role == Qt.ItemDataRole.DisplayRole:
                match index.column():
                    case _Col.PROPERTY:
                        return _Row.from_index(index.row()).label
                    case _Col.VALUE:
                        metadata_item = self._product_item.get_metadata_item()
                        geometry = self._product_item.get_geometry()
                        values = geometry.get_derived_values()
                        nm_per_m = LengthUnit.NANOMETER.meters_per_unit

                        match _Row.from_index(index.row()):
                            case _Row.PHOTON_WAVELENGTH_NM:
                                return f'{LengthUnit.NANOMETER.convert(geometry.photon_wavelength_m):.4g}'
                            case _Row.PROBE_WAVENUMBER_PER_NM:
                                return f'{values.probe_wavenumber_per_m * nm_per_m:.4g}'
                            case _Row.PROBE_ANGULAR_WAVENUMBER_RAD_PER_NM:
                                return f'{values.probe_angular_wavenumber_rad_per_m * nm_per_m:.4g}'
                            case _Row.PROBE_PHOTON_FLUX_PER_S:
                                return f'{values.probe_photon_flux_per_s:.4g}'
                            case _Row.PROBE_POWER_W:
                                return f'{values.probe_power_W:.4g}'
                            case _Row.OBJECT_PLANE_PIXEL_WIDTH_NM:
                                width_m = values.object_plane_pixel_geometry.width_m
                                return f'{LengthUnit.NANOMETER.convert(width_m):.4g}'
                            case _Row.OBJECT_PLANE_PIXEL_HEIGHT_NM:
                                height_m = values.object_plane_pixel_geometry.height_m
                                return f'{LengthUnit.NANOMETER.convert(height_m):.4g}'
                            case _Row.EXPOSURE_TIME_S:
                                return f'{metadata_item.exposure_time_s.get_value():.4g}'
                            case _Row.I0_PHOTONS_PER_COUNT:
                                return f'{metadata_item.i0_photons_per_count.get_value():.4g}'
                            case _Row.MASS_ATTENUATION_M2_PER_KG:
                                return f'{metadata_item.mass_attenuation_m2_per_kg.get_value():.4g}'
                            case _Row.TOMOGRAPHY_ANGLE_DEG:
                                return f'{metadata_item.tomography_angle_deg.get_value():.4g}'
                            case _Row.TILT_ANGLE_DEG:
                                return f'{metadata_item.tilt_angle_deg.get_value():.4g}'
                            case _Row.POLARIZATION:
                                raw = metadata_item.polarization.get_value()
                                return raw if raw else '(unset)'
                            case _Row.FRESNEL_NUMBER:
                                # Already degrades to 0.0, which is the correct
                                # object-plane limit as z -> 0.
                                return f'{values.fresnel_number:.4g}'
                            case _Row.DETECTOR_NUMERICAL_APERTURE:
                                return f'{values.detector_numerical_aperture:.4g}'
                            case _Row.DEPTH_OF_FIELD_NM:
                                # Diverges as the aperture vanishes, and formats as 'inf'.
                                depth_m = values.depth_of_field_m
                                return f'{LengthUnit.NANOMETER.convert(depth_m):.4g}'
                            case _Row.MAGNIFICATION:
                                return f'{values.magnification:.4g}'
                            case _Row.OBJECT_PLANE_PROPAGATION_DISTANCE_MM:
                                # Diverges at zero magnification, and formats as 'inf'.
                                distance_m = values.object_plane_propagation_distance_m
                                return f'{LengthUnit.MILLIMETER.convert(distance_m):.4g}'
                            case _Row.DIFFRACTION_DATASET:
                                dataset = self._product_item.get_dataset()
                                return UNBOUND_DATASET if dataset is None else dataset.get_name()
                            case _Row.FOCUS_OBJECT_DISTANCE_MM:
                                distance_m = metadata_item.focus_object_distance_m.get_value()
                                return f'{LengthUnit.MILLIMETER.convert(distance_m):.4g}'
                            case _Row.DEFOCUS_DISTANCE_MM:
                                # The focus position restated in the probe's frame; adding
                                # zero keeps no optic from reading as -0.
                                distance_m = -metadata_item.focus_object_distance_m.get_value()
                                return f'{LengthUnit.MILLIMETER.convert(distance_m) + 0.0:.4g}'
                            case _Row.EXIT_WAVE_PROPAGATION:
                                propagation = metadata_item.get_exit_wave_propagation()
                                return EXIT_WAVE_PROPAGATION_CHOICES[propagation]
                            case _Row.TWO_THETA_DEG:
                                return f'{metadata_item.two_theta_deg.get_value():.4g}'
                            case _Row.DETECTOR_GAMMA_DEG:
                                return f'{metadata_item.detector_gamma_deg.get_value():.4g}'
                            case _Row.INCIDENCE_ANGLE_DEG:
                                return f'{metadata_item.incidence_angle_deg.get_value():.4g}'
                            case _Row.SCATTERING_GEOMETRY:
                                return self._describe_scattering_geometry()
            elif role == Qt.ItemDataRole.ToolTipRole:
                if _Row.from_index(index.row()) == _Row.SCATTERING_GEOMETRY:
                    issues = self._find_scattering_issues()
                    return '\n'.join(issue.describe() for issue in issues) or None
            elif role == Qt.ItemDataRole.BackgroundRole:
                if index.flags() & Qt.ItemFlag.ItemIsEditable:
                    return self._editable_item_brush

    def _find_scattering_issues(self) -> tuple[ScatteringIssue, ...]:
        metadata_item = self._product_item.get_metadata_item()
        return find_scattering_issues(
            metadata_item.get_scattering_geometry(),
            near_field=metadata_item.get_exit_wave_propagation().is_near_field,
            num_object_layers=self._product_item.get_object_item().get_num_layers(),
        )

    def _describe_scattering_geometry(self) -> str:
        """The regime and propagation, e.g. 'Bragg, fraunhofer (far field)', flagged when
        unsupported."""
        metadata_item = self._product_item.get_metadata_item()
        regime = metadata_item.get_scattering_geometry().regime
        label = EXIT_WAVE_PROPAGATION_CHOICES[metadata_item.get_exit_wave_propagation()]
        propagation = label.lower()
        text = f'{regime.value.capitalize()}, {propagation}'
        issues = self._find_scattering_issues()
        return f'{text} \u2014 not supported (see tooltip)' if issues else text

    def setData(self, index: QModelIndex, value: Any, role: int = Qt.ItemDataRole.EditRole) -> bool:  # noqa: N802
        if index.isValid() and index.column() == _Col.VALUE and role == Qt.ItemDataRole.EditRole:
            metadata_item = self._product_item.get_metadata_item()

            match _Row.from_index(index.row()):
                case _Row.EXPOSURE_TIME_S:
                    try:
                        exposure_time_s = float(value)
                    except ValueError:
                        return False

                    metadata_item.exposure_time_s.set_value(exposure_time_s)
                    return True
                case _Row.I0_PHOTONS_PER_COUNT:
                    try:
                        i0_photons_per_count = float(value)
                    except ValueError:
                        return False

                    metadata_item.i0_photons_per_count.set_value(i0_photons_per_count)
                    return True
                case _Row.MASS_ATTENUATION_M2_PER_KG:
                    try:
                        mass_attenuation_m2_per_kg = float(value)
                    except ValueError:
                        return False

                    metadata_item.mass_attenuation_m2_per_kg.set_value(mass_attenuation_m2_per_kg)
                    return True
                case _Row.TOMOGRAPHY_ANGLE_DEG:
                    try:
                        tomography_angle_deg = float(value)
                    except ValueError:
                        return False

                    metadata_item.tomography_angle_deg.set_value(tomography_angle_deg)
                    return True
                case _Row.TILT_ANGLE_DEG:
                    try:
                        tilt_angle_deg = float(value)
                    except ValueError:
                        return False

                    metadata_item.tilt_angle_deg.set_value(tilt_angle_deg)
                    return True
                case _Row.POLARIZATION:
                    text = str(value)
                    if text in ('', '(unset)'):
                        metadata_item.polarization.set_value('')
                        return True
                    try:
                        parsed = Polarization(text)
                    except ValueError:
                        return False
                    metadata_item.polarization.set_value(parsed.value)
                    return True
                case _Row.DIFFRACTION_DATASET:
                    text = str(value)

                    if text == UNBOUND_DATASET:
                        self._product_item.unbind_dataset()
                        return True

                    for dataset in self._diffraction_repository:
                        if dataset.get_name() == text:
                            self._product_item.bind_dataset(dataset)
                            return True

                    return False
                case _Row.FOCUS_OBJECT_DISTANCE_MM:
                    # Signed: negative places the focus upstream of the object.
                    try:
                        distance_mm = float(value)
                    except ValueError:
                        return False

                    metadata_item.focus_object_distance_m.set_value(
                        LengthUnit.MILLIMETER.to_meters(distance_mm)
                    )
                    return True
                case _Row.DEFOCUS_DISTANCE_MM:
                    # Positive places the object downstream of the focus, in a diverging beam.
                    try:
                        distance_mm = float(value)
                    except ValueError:
                        return False

                    metadata_item.focus_object_distance_m.set_value(
                        -LengthUnit.MILLIMETER.to_meters(distance_mm)
                    )
                    return True
                case _Row.EXIT_WAVE_PROPAGATION:
                    propagation = parse_exit_wave_propagation_label(str(value))

                    if propagation is None:
                        return False

                    metadata_item.set_exit_wave_propagation(propagation)
                    return True
                case _Row.TWO_THETA_DEG | _Row.DETECTOR_GAMMA_DEG | _Row.INCIDENCE_ANGLE_DEG:
                    # Positions follow: the positions item re-carries them into the new
                    # exit frame as soon as the angle changes.
                    try:
                        angle_deg = float(value)
                    except ValueError:
                        return False

                    match _Row.from_index(index.row()):
                        case _Row.TWO_THETA_DEG:
                            metadata_item.two_theta_deg.set_value(angle_deg)
                        case _Row.DETECTOR_GAMMA_DEG:
                            metadata_item.detector_gamma_deg.set_value(angle_deg)
                        case _:
                            metadata_item.incidence_angle_deg.set_value(angle_deg)

                    return True

        return False

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: N802
        return len(_Row)

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: N802
        return len(self._header)


class _PropertyValueDelegate(QStyledItemDelegate):
    """Combobox editor for the combo-valued rows of the product-property table.

    Attached to the Value column alone so column sorting through the proxy model
    cannot mis-target the row; only one delegate can be installed per column, so this
    one serves both combo rows and dispatches on the mapped source row.
    ``mapToSource`` recovers the row in the underlying ProductPropertyTableModel —
    every other row falls through to the base delegate.
    """

    def __init__(self, dataset_combo_model: DiffractionDatasetComboModel, parent: QWidget) -> None:
        super().__init__(parent)
        self._dataset_combo_model = dataset_combo_model

    def _source_row(self, index: QModelIndex) -> _Row | None:
        """The row this index addresses, or None for a column this delegate ignores."""
        if index.column() != _Col.VALUE:
            return None

        model = index.model()
        source_index = (
            model.mapToSource(index) if isinstance(model, QSortFilterProxyModel) else index
        )
        return _Row.from_index(source_index.row())

    def createEditor(  # noqa: N802
        self, parent: QWidget, option: QStyleOptionViewItem, index: QModelIndex
    ) -> QWidget:
        match self._source_row(index):
            case _Row.EXIT_WAVE_PROPAGATION:
                combo = QComboBox(parent)

                for text in EXIT_WAVE_PROPAGATION_CHOICES.values():
                    combo.addItem(text, text)

                return combo
            case _Row.POLARIZATION:
                combo = QComboBox(parent)
                combo.addItem('(unset)', '')

                for member in Polarization:
                    combo.addItem(member.value, member.value)

                return combo
            case _Row.DIFFRACTION_DATASET:
                combo = QComboBox(parent)
                # Shared live model: stays current as datasets are added or renamed.
                model = self._dataset_combo_model

                for row in range(model.rowCount()):
                    name = str(model.index(row, 0).data())
                    combo.addItem(name, name)

                return combo
            case _:
                return super().createEditor(parent, option, index)

    def setEditorData(self, editor: QWidget, index: QModelIndex) -> None:  # noqa: N802
        if not isinstance(editor, QComboBox):
            super().setEditorData(editor, index)
            return
        current = index.data(Qt.ItemDataRole.DisplayRole) or ''
        lookup = '' if current == '(unset)' else str(current)
        target = editor.findData(lookup)
        editor.setCurrentIndex(max(0, target))

    def setModelData(  # noqa: N802
        self, editor: QWidget, model: QAbstractItemModel, index: QModelIndex
    ) -> None:
        if not isinstance(editor, QComboBox):
            super().setModelData(editor, model, index)
            return
        model.setData(index, editor.currentData(), Qt.ItemDataRole.EditRole)


class ProductEditorViewController(Observer, DiffractionDatasetRepositoryObserver):
    def __init__(
        self,
        diffraction_repository: DiffractionDatasetRepository,
        product_api: ProductAPI,
        product_index: int,
        product: ProductRepositoryItem,
        table_model: ProductPropertyTableModel,
        dialog: ProductEditorDialog,
    ) -> None:
        super().__init__()
        self._diffraction_repository = diffraction_repository
        self._product_api = product_api
        self._product_index = product_index
        self._product = product
        self._table_model = table_model
        self._dialog = dialog

    @classmethod
    def edit_product(
        cls,
        diffraction_repository: DiffractionDatasetRepository,
        dataset_combo_model: DiffractionDatasetComboModel,
        product_api: ProductAPI,
        product_index: int,
        product: ProductRepositoryItem,
        parent: QWidget,
    ) -> None:
        dialog = ProductEditorDialog(parent)
        dialog.setWindowTitle(f'Edit Product: {product.get_name()}')

        editable_item_brush = create_brush_for_editable_cell(dialog.table_view)
        table_model = ProductPropertyTableModel(
            product, diffraction_repository, editable_item_brush
        )

        table_proxy_model = QSortFilterProxyModel()
        table_proxy_model.setSourceModel(table_model)

        dialog.table_view.setModel(table_proxy_model)
        dialog.table_view.setSortingEnabled(True)
        dialog.table_view.setItemDelegateForColumn(
            _Col.VALUE, _PropertyValueDelegate(dataset_combo_model, dialog.table_view)
        )
        vertical_header = dialog.table_view.verticalHeader()

        if vertical_header is not None:
            vertical_header.hide()

        header = dialog.table_view.horizontalHeader()
        header.setSectionResizeMode(header.ResizeMode.ResizeToContents)
        dialog.table_view.resizeRowsToContents()

        view_controller = cls(
            diffraction_repository, product_api, product_index, product, table_model, dialog
        )
        product.add_observer(view_controller)
        diffraction_repository.add_observer(view_controller)
        dialog.text_edit.textChanged.connect(view_controller._sync_view_to_model)

        view_controller._sync_model_to_view()

        dialog.actions_view.estimate_probe_photon_count_button.clicked.connect(
            view_controller._estimate_probe_photon_count
        )
        dialog.actions_view.estimate_defocus_button.clicked.connect(
            view_controller._estimate_defocus
        )
        dialog.finished.connect(view_controller._finish)
        dialog.open()
        dialog.adjustSize()

    def _sync_view_to_model(self) -> None:
        metadata = self._product.get_metadata_item()
        metadata.comments.set_value(self._dialog.text_edit.toPlainText())

    def _sync_model_to_view(self) -> None:
        self._table_model.beginResetModel()
        self._table_model.endResetModel()

        metadata = self._product.get_metadata_item()
        self._dialog.text_edit.setPlainText(metadata.comments.get_value())

        has_dataset = self._product.get_dataset() is not None
        self._dialog.actions_view.estimate_probe_photon_count_button.setEnabled(has_dataset)
        self._dialog.actions_view.estimate_defocus_button.setEnabled(
            has_dataset and not metadata.get_exit_wave_propagation().is_near_field
        )

    def _estimate_probe_photon_count(self) -> None:
        if self._product.get_dataset() is None:
            logger.warning('Cannot estimate probe photon count: no diffraction dataset selected.')
            return

        self._product.estimate_probe_photon_count()
        self._table_model.beginResetModel()
        self._table_model.endResetModel()

    def _estimate_defocus(self) -> None:
        self._dialog.actions_view.estimate_defocus_button.setEnabled(False)
        self._product_api.estimate_defocus(self._product_index, on_finished=self._report_defocus)

    def _report_defocus(self, estimate: DefocusEstimate | None, applied: bool) -> None:
        self._dialog.actions_view.estimate_defocus_button.setEnabled(True)

        if estimate is None:
            QMessageBox.information(
                self._dialog, 'Estimate Defocus', 'No defocus estimate; see the log.'
            )
            return

        parallax = estimate.parallax
        refined = estimate.autofocus
        sampling = estimate.sampling
        text = ''

        if parallax is None:
            text += 'The parallax gives no defocus estimate.\n'
        else:
            text += (
                f'Parallax defocus {parallax.defocus_distance_m * 1e3:.4g} '
                f'\u00b1 {parallax.standard_error_m * 1e3:.2g} mm\n'
                f'Depth of focus {parallax.depth_of_focus_m * 1e3:.4g} mm\n'
            )

        if refined is not None and not refined.kept_initial:
            text += f'Autofocus defocus {refined.defocus_distance_m * 1e3:.4g} mm\n'
        elif refined is not None:
            text += 'Autofocus keeps the parallax defocus, which lies near focus.\n'

        if sampling is not None:
            text += f'Probe window {sampling.window_m * 1e6:.4g} \u00b5m\n'

            if sampling.coverage_step_m is not None:
                text += f'Coverage step {sampling.coverage_step_m * 1e6:.4g} \u00b5m\n'

        if estimate.method in (DefocusMethod.PARALLAX, DefocusMethod.AUTOFOCUS):
            text += f'Resolved: the {estimate.method} defocus is set'
            text += ', raised so the probe spans the coverage step.' if estimate.is_floored else '.'
        elif estimate.method is DefocusMethod.WINDOW:
            text += (
                f'Not resolved: the probe fills half its window at '
                f'{estimate.defocus_distance_m * 1e3:.4g} mm, '
            )
            text += (
                'which is set.'
                if applied
                else 'but the focus position the product states is left as it was.'
            )
        else:
            text += 'Not resolved: the focus position is left as it was.'

        QMessageBox.information(self._dialog, 'Estimate Defocus', text)

    def _finish(self, result: int) -> None:
        self._product.remove_observer(self)
        self._diffraction_repository.remove_observer(self)

    def _update(self, observable: Observable) -> None:
        if observable is self._product:
            self._sync_model_to_view()

    # The Diffraction Dataset row renders a repository name and its editor enumerates
    # the repository, so any change to the dataset list has to redraw the table.

    def handle_dataset_inserted(self, index: int, dataset: AssembledDiffractionDataset) -> None:
        self._sync_model_to_view()

    def handle_dataset_removed(self, index: int, dataset: AssembledDiffractionDataset) -> None:
        self._sync_model_to_view()

    def handle_metadata_changed(self, index: int, dataset: AssembledDiffractionDataset) -> None:
        self._sync_model_to_view()

    def handle_state_changed(self, index: int, dataset: AssembledDiffractionDataset) -> None:
        pass
