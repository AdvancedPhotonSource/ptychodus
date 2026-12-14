from __future__ import annotations
import logging

from PyQt5.QtCore import QModelIndex, QStringListModel
from PyQt5.QtWidgets import QAbstractItemView, QDialog, QStatusBar

from ptychodus.api.probe import OPRWeightPolicy
from ptychodus.model.observer import SequenceObserver

from ...model.analysis import (
    IlluminationMapper,
    OPRModeAnalyzer,
    ProbeAnalyzer,
    ProbePropagatorSettings,
    ProbePropagator,
)
from ...model.product import ProbeAPI, ProbeRepository
from ...model.product.probe import ProbeRepositoryItem
from ..rendering import VisualizationEngine
from ...view.image import ImageView
from ...view.probe import OPRWeightPolicyDialog
from ...view.repository import RepositoryTreeView
from ...view.widgets import (
    ComboBoxItemDelegate,
    ExceptionDialog,
    ProgressBarItemDelegate,
)
from ..data import FileDialogFactory
from ..helpers import connect_triggered_signal, create_brush_for_editable_cell
from ..image import ImageController
from .editor_factory import ProbeEditorViewControllerFactory
from .compare import ProbeCompareViewController
from .illumination import IlluminationViewController
from .metrics import ProbeMetricsViewController
from .opr import OPRModeViewController
from .propagator import ProbePropagationViewController
from .tree_model import Column, ProbeTreeModel, try_get_probe

logger = logging.getLogger(__name__)


class ProbeController(SequenceObserver[ProbeRepositoryItem]):
    def __init__(
        self,
        repository: ProbeRepository,
        api: ProbeAPI,
        image_view: ImageView,
        propagator: ProbePropagator,
        propagator_settings: ProbePropagatorSettings,
        illumination_mapper: IlluminationMapper,
        probe_analyzer: ProbeAnalyzer,
        opr_mode_analyzer: OPRModeAnalyzer,
        view: RepositoryTreeView,
        status_bar: QStatusBar,
        file_dialog_factory: FileDialogFactory,
    ) -> None:
        super().__init__()
        self._repository = repository
        self._api = api
        self._image_controller = ImageController(
            VisualizationEngine(is_complex=True),
            image_view,
            status_bar,
            file_dialog_factory,
        )
        self._view = view
        self._file_dialog_factory = file_dialog_factory
        self._tree_model = ProbeTreeModel(repository, api, create_brush_for_editable_cell(view))
        self._editor_factory = ProbeEditorViewControllerFactory()

        self._propagation_view_controller = ProbePropagationViewController(
            propagator, propagator_settings, file_dialog_factory
        )
        self._illumination_view_controller = IlluminationViewController(
            illumination_mapper,
            file_dialog_factory,
        )
        self._metrics_view_controller = ProbeMetricsViewController(
            probe_analyzer, self._tree_model, file_dialog_factory
        )
        self._compare_view_controller = ProbeCompareViewController(
            probe_analyzer, self._tree_model, file_dialog_factory
        )
        self._opr_mode_view_controller = OPRModeViewController(
            opr_mode_analyzer,
            file_dialog_factory,
            view,
        )

        # TODO figure out good fix when saving NPY file without suffix (numpy adds suffix)
        repository.add_observer(self)
        self._update_info_text()

        builder_list_model = QStringListModel()
        builder_list_model.setStringList([name for name in api.builder_names()])
        builder_item_delegate = ComboBoxItemDelegate(builder_list_model, view.tree_view)

        view.tree_view.setModel(self._tree_model)
        view.tree_view.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        header = view.tree_view.header()
        header.setSectionResizeMode(header.ResizeMode.ResizeToContents)
        power_item_delegate = ProgressBarItemDelegate(view.tree_view)
        view.tree_view.setItemDelegateForColumn(Column.RELATIVE_POWER.index, power_item_delegate)
        view.tree_view.setItemDelegateForColumn(Column.BUILDER.index, builder_item_delegate)
        selection_model = view.tree_view.selectionModel()

        if selection_model is None:
            raise ValueError('selection_model is None!')
        else:
            selection_model.currentChanged.connect(self._update_view)

        self._update_view(QModelIndex(), QModelIndex())
        self._ensure_selection()

        load_from_file_action = view.button_box.load_menu.addAction('Open File...')
        connect_triggered_signal(load_from_file_action, self._load_current_probe_from_file)

        copy_action = view.button_box.load_menu.addAction('Copy...')
        connect_triggered_signal(copy_action, self._copy_to_current_probe)

        save_to_file_action = view.button_box.save_menu.addAction('Save File...')
        connect_triggered_signal(save_to_file_action, self._save_current_probe_to_file)

        sync_to_settings_action = view.button_box.save_menu.addAction('Sync To Settings')
        connect_triggered_signal(sync_to_settings_action, self._sync_current_probe_to_settings)

        view.copier_dialog.setWindowTitle('Copy Probe')
        view.copier_dialog.source_combo_box.setModel(self._tree_model)
        view.copier_dialog.destination_combo_box.setModel(self._tree_model)
        view.copier_dialog.finished.connect(self._finish_copying_probe)

        view.button_box.edit_button.clicked.connect(self._edit_current_probe)

        metrics_action = view.button_box.analyze_menu.addAction('Metrics...')
        connect_triggered_signal(metrics_action, self._show_metrics)

        compare_action = view.button_box.analyze_menu.addAction('Compare...')
        connect_triggered_signal(compare_action, self._compare_probes)

        view.button_box.analyze_menu.addSeparator()

        propagate_action = view.button_box.analyze_menu.addAction('Propagate...')
        connect_triggered_signal(propagate_action, self._propagate_probe)

        illumination_action = view.button_box.analyze_menu.addAction('Map Illumination...')
        connect_triggered_signal(illumination_action, self._map_illumination)

        opr_mode_action = view.button_box.analyze_menu.addAction('Coherent (OPR) Modes...')
        connect_triggered_signal(opr_mode_action, self._analyze_opr_modes)

    def _get_current_item_index(self) -> int:
        model_index = self._view.tree_view.currentIndex()

        if model_index.isValid():
            parent = model_index.parent()

            while parent.isValid():
                model_index = parent
                parent = model_index.parent()

            return model_index.row()

        logger.warning('No current index!')
        return -1

    def _prompt_for_opr_weight_policy(
        self, item_index: int, opr_weights_shape: tuple[int, int]
    ) -> OPRWeightPolicy | None:
        """Ask how a loaded probe's OPR weights should carry over; None if the user cancels."""
        num_weight_rows, num_coherent_modes = opr_weights_shape
        num_probe_positions = self._repository[item_index].get_num_probe_positions()

        dialog = OPRWeightPolicyDialog(self._view)
        dialog.set_counts(num_weight_rows, num_probe_positions, num_coherent_modes)
        dialog.set_policy(OPRWeightPolicy.KEEP)

        if dialog.exec_() != QDialog.DialogCode.Accepted:
            return None

        return dialog.get_policy()

    def _load_current_probe_from_file(self) -> None:
        item_index = self._get_current_item_index()

        if item_index < 0:
            return

        file_path, name_filter = self._file_dialog_factory.get_open_file_path(
            self._view,
            'Open Probe',
            name_filters=self._api.file_readers.get_filters(),
            selected_name_filter=self._api.file_readers.get_filter(),
        )

        if file_path:
            # Reading here, rather than leaving it to the builder, is what lets the
            # prompt below know whether there is an OPR basis to ask about -- and it
            # puts a read failure in front of the user instead of in the log.
            try:
                opr_weights_shape = self._api.peek_opr_weights(file_path, file_type=name_filter)
            except Exception as err:
                logger.exception(err)
                ExceptionDialog.show_exception('File Reader', err)
                return

            opr_weight_policy: OPRWeightPolicy | None = None

            if opr_weights_shape is not None:
                opr_weight_policy = self._prompt_for_opr_weight_policy(
                    item_index, opr_weights_shape
                )

                if opr_weight_policy is None:
                    return

            try:
                self._api.open_probe(
                    item_index,
                    file_path,
                    file_type=name_filter,
                    opr_weight_policy=opr_weight_policy,
                )
            except Exception as err:
                logger.exception(err)
                ExceptionDialog.show_exception('File Reader', err)

    def _copy_to_current_probe(self) -> None:
        item_index = self._get_current_item_index()

        if item_index >= 0:
            self._view.copier_dialog.destination_combo_box.setCurrentIndex(item_index)
            self._view.copier_dialog.open()

    def _finish_copying_probe(self, result: int) -> None:
        if result == QDialog.DialogCode.Accepted:
            source_index = self._view.copier_dialog.source_combo_box.currentIndex()
            destination_index = self._view.copier_dialog.destination_combo_box.currentIndex()
            self._api.copy_probe(source_index, destination_index)

    def _edit_current_probe(self) -> None:
        item_index = self._get_current_item_index()

        if item_index < 0:
            return

        item_name = self._repository.get_name(item_index)
        item = self._repository[item_index]
        # The product's, shared with its metadata: the defocus has one statement.
        focus_object_distance_m = self._repository.get_metadata_item(
            item_index
        ).focus_object_distance_m
        dialog = self._editor_factory.create_editor_dialog(
            item_name, item, focus_object_distance_m, self._view
        )
        dialog.open()

    def _save_current_probe_to_file(self) -> None:
        item_index = self._get_current_item_index()

        if item_index < 0:
            return

        file_path, name_filter = self._file_dialog_factory.get_save_file_path(
            self._view,
            'Save Probe',
            name_filters=self._api.file_writers.get_filters(),
            selected_name_filter=self._api.file_writers.get_filter(),
        )

        if file_path:
            try:
                self._api.save_probe(item_index, file_path, name_filter)
            except Exception as err:
                logger.exception(err)
                ExceptionDialog.show_exception('File Writer', err)

    def _sync_current_probe_to_settings(self) -> None:
        item_index = self._get_current_item_index()

        if item_index < 0:
            logger.warning('No current item!')
        else:
            item = self._repository[item_index]
            item.sync_to_settings()

    def _propagate_probe(self) -> None:
        item_index = self._get_current_item_index()

        if item_index < 0:
            logger.warning('No current item!')
        else:
            self._propagation_view_controller.launch(item_index)

    def _map_illumination(self) -> None:
        item_index = self._get_current_item_index()

        if item_index < 0:
            logger.warning('No current item!')
        else:
            self._illumination_view_controller.map(item_index)

    def _show_metrics(self) -> None:
        item_index = self._get_current_item_index()

        if item_index < 0:
            logger.warning('No current item!')
        else:
            self._metrics_view_controller.analyze(item_index)

    def _compare_probes(self) -> None:
        item_index = self._get_current_item_index()

        if item_index < 0:
            logger.warning('No current item!')
        else:
            self._compare_view_controller.compare(item_index)

    def _analyze_opr_modes(self) -> None:
        item_index = self._get_current_item_index()

        if item_index < 0:
            logger.warning('No current item!')
        else:
            self._opr_mode_view_controller.launch(item_index)

    def _update_view(self, current: QModelIndex, previous: QModelIndex) -> None:
        enabled = current.isValid()
        self._view.button_box.load_button.setEnabled(enabled)
        self._view.button_box.save_button.setEnabled(enabled)
        self._view.button_box.edit_button.setEnabled(enabled)
        self._view.button_box.analyze_button.setEnabled(enabled)

        item_index = self._get_current_item_index()

        if item_index < 0:
            self._image_controller.clear_array()
        else:
            try:
                item = self._repository[item_index]
            except IndexError:
                logger.warning('Unable to access item for visualization!')
            else:
                probe = try_get_probe(item)  # TODO OPR
                if probe is None:
                    # Null sentinel until the dataset binds; observer chain will re-fire.
                    self._image_controller.clear_array()
                    return
                array = (
                    probe.get_incoherent_mode(current.row())
                    if current.parent().isValid()
                    else probe.get_incoherent_modes_flattened()
                )
                self._image_controller.set_array(array, probe.get_pixel_geometry())

    def _ensure_selection(self) -> None:
        if self._view.tree_view.currentIndex().isValid():
            return

        if self._tree_model.rowCount(QModelIndex()) > 0:
            self._view.tree_view.setCurrentIndex(self._tree_model.index(0, 0))

    def _top_level_row(self, index: QModelIndex) -> int:
        if not index.isValid():
            return -1

        node = index
        parent = node.parent()

        while parent.isValid():
            node = parent
            parent = node.parent()

        return node.row()

    def _update_info_text(self) -> None:
        self._view.info_label.setText(self._repository.get_info_text())

    def handle_item_inserted(self, index: int, item: ProbeRepositoryItem) -> None:
        self._update_info_text()
        self._tree_model.insert_item(index, item)

        if not self._view.tree_view.currentIndex().isValid():
            self._view.tree_view.setCurrentIndex(self._tree_model.index(index, 0))

    def handle_item_changed(self, index: int, item: ProbeRepositoryItem) -> None:
        self._update_info_text()
        self._tree_model.update_item(index, item)

        if index == self._get_current_item_index():
            current_index = self._view.tree_view.currentIndex()
            self._update_view(current_index, current_index)

    def handle_item_removed(self, index: int, item: ProbeRepositoryItem) -> None:
        self._update_info_text()
        was_current = self._top_level_row(self._view.tree_view.currentIndex()) == index
        self._tree_model.remove_item(index, item)

        if was_current:
            row_count = self._tree_model.rowCount(QModelIndex())

            if row_count > 0:
                target_row = min(index, row_count - 1)
                self._view.tree_view.setCurrentIndex(self._tree_model.index(target_row, 0))
