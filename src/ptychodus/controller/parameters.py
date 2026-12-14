from __future__ import annotations
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Sequence
from decimal import Decimal
from enum import Enum
from pathlib import Path
from typing import Any, Final
import cmath
import logging
import math

from PyQt5.QtCore import QAbstractTableModel, QModelIndex, QObject, QRegularExpression, Qt
from PyQt5.QtGui import QIntValidator, QRegularExpressionValidator, QValidator
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from ptychodus.api.constants import TWO_PI, LengthUnit, Unit
from ptychodus.api.geometry import Interval
from ptychodus.model.observer import Observable, Observer
from ptychodus.model.parameters import (
    BooleanParameter,
    ComplexSequenceParameter,
    IntegerParameter,
    Parameter,
    PathParameter,
    RealParameter,
    StringParameter,
    UUIDParameter,
)

from ..view.widgets import CheckableGroupBox, DecimalLineEdit, DecimalSlider, PowerTwoSpinBox
from .data import FileDialogFactory

logger = logging.getLogger(__name__)


class ParameterViewController(ABC):
    @abstractmethod
    def get_widget(self) -> QWidget:
        pass


class CheckableGroupBoxParameterViewController(ParameterViewController, Observer):
    def __init__(
        self,
        parameter: BooleanParameter,
        title: str,
        *,
        tool_tip: str = '',
        collapse_when_unchecked: bool = False,
    ) -> None:
        super().__init__()
        self._parameter = parameter
        self._widget = CheckableGroupBox(title, collapse_when_unchecked=collapse_when_unchecked)

        if tool_tip:
            self._widget.setToolTip(tool_tip)

        self.__sync_model_to_view()
        self._widget.toggled.connect(parameter.set_value)
        parameter.add_observer(self)

    def get_widget(self) -> CheckableGroupBox:
        return self._widget

    def __sync_model_to_view(self) -> None:
        self._widget.setChecked(self._parameter.get_value())

    def _update(self, observable: Observable) -> None:
        if observable is self._parameter:
            self.__sync_model_to_view()


class CheckBoxParameterViewController(ParameterViewController, Observer):
    def __init__(self, parameter: BooleanParameter, text: str, *, tool_tip: str = '') -> None:
        super().__init__()
        self._parameter = parameter
        self._widget = QCheckBox(text)

        if tool_tip:
            self._widget.setToolTip(tool_tip)

        self.__sync_model_to_view()
        self._widget.toggled.connect(parameter.set_value)
        parameter.add_observer(self)

    def get_widget(self) -> QWidget:
        return self._widget

    def __sync_model_to_view(self) -> None:
        self._widget.setChecked(self._parameter.get_value())

    def _update(self, observable: Observable) -> None:
        if observable is self._parameter:
            self.__sync_model_to_view()


class SpinBoxParameterViewController(ParameterViewController, Observer):
    MAX_INT: Final[int] = 0x7FFFFFFF

    def __init__(self, parameter: IntegerParameter, *, tool_tip: str = '') -> None:
        super().__init__()
        self._parameter = parameter
        self._widget = QSpinBox()

        if tool_tip:
            self._widget.setToolTip(tool_tip)

        self.__sync_model_to_view()
        self._widget.valueChanged.connect(parameter.set_value)
        parameter.add_observer(self)

    def get_widget(self) -> QWidget:
        return self._widget

    def __sync_model_to_view(self) -> None:
        minimum = self._parameter.get_minimum()
        maximum = self._parameter.get_maximum()

        if minimum is None:
            raise ValueError('Minimum not provided!')
        else:
            self._widget.blockSignals(True)

            if maximum is None:
                self._widget.setRange(minimum, SpinBoxParameterViewController.MAX_INT)
            else:
                self._widget.setRange(minimum, maximum)

            self._widget.setValue(self._parameter.get_value())
            self._widget.blockSignals(False)

    def _update(self, observable: Observable) -> None:
        if observable is self._parameter:
            self.__sync_model_to_view()


class PowerTwoSpinBoxParameterViewController(ParameterViewController, Observer):
    def __init__(self, parameter: IntegerParameter, *, tool_tip: str = '') -> None:
        super().__init__()
        self._parameter = parameter
        self._widget = PowerTwoSpinBox()

        if tool_tip:
            self._widget.setToolTip(tool_tip)

        self.__sync_model_to_view()
        self._widget.valueChanged.connect(parameter.set_value)
        parameter.add_observer(self)

    def get_widget(self) -> QWidget:
        return self._widget

    def __sync_model_to_view(self) -> None:
        minimum = self._parameter.get_minimum()
        maximum = self._parameter.get_maximum()

        if minimum is None:
            raise ValueError('Minimum not provided!')

        if maximum is None:
            raise ValueError('Maximum not provided!')

        self._widget.blockSignals(True)
        self._widget.setRange(minimum, maximum)
        self._widget.setValue(self._parameter.get_value())
        self._widget.blockSignals(False)

    def _update(self, observable: Observable) -> None:
        if observable is self._parameter:
            self.__sync_model_to_view()


class ComboBoxParameterViewController(ParameterViewController, Observer):
    def __init__(
        self, parameter: Parameter[str], items: Iterable[str], *, tool_tip: str = ''
    ) -> None:
        super().__init__()
        self._parameter = parameter
        self._widget = QComboBox()

        for item in items:
            self._widget.addItem(item)

        if tool_tip:
            self._widget.setToolTip(tool_tip)

        self.__sync_model_to_view()
        self._widget.textActivated.connect(parameter.set_value)
        parameter.add_observer(self)

    def get_widget(self) -> QComboBox:
        return self._widget

    def __sync_model_to_view(self) -> None:
        self._widget.setCurrentText(self._parameter.get_value())

    def _update(self, observable: Observable) -> None:
        if observable is self._parameter:
            self.__sync_model_to_view()


class LineEditParameterViewController(ParameterViewController, Observer):
    def __init__(
        self, parameter: StringParameter, validator: QValidator | None = None, *, tool_tip: str = ''
    ) -> None:
        super().__init__()
        self._parameter = parameter
        self._widget = QLineEdit()

        if validator is not None:
            self._widget.setValidator(validator)

        if tool_tip:
            self._widget.setToolTip(tool_tip)

        self.__sync_model_to_view()
        self._widget.editingFinished.connect(self.__sync_view_to_model)
        parameter.add_observer(self)

    def get_widget(self) -> QWidget:
        return self._widget

    def __sync_view_to_model(self) -> None:
        self._parameter.set_value(self._widget.text())

    def __sync_model_to_view(self) -> None:
        self._widget.setText(self._parameter.get_value())

    def _update(self, observable: Observable) -> None:
        if observable is self._parameter:
            self.__sync_model_to_view()


class PathLineEditParameterViewController(ParameterViewController, Observer):
    def __init__(self, parameter: PathParameter, *, tool_tip: str = '') -> None:
        super().__init__()
        self._parameter = parameter
        self._widget = QLineEdit()

        if tool_tip:
            self._widget.setToolTip(tool_tip)

        self.__sync_model_to_view()
        self._widget.editingFinished.connect(self.__sync_view_to_model)
        parameter.add_observer(self)

    def get_widget(self) -> QWidget:
        return self._widget

    def __sync_view_to_model(self) -> None:
        self._parameter.set_value(Path(self._widget.text()))

    def __sync_model_to_view(self) -> None:
        self._widget.setText(str(self._parameter.get_value()))

    def _update(self, observable: Observable) -> None:
        if observable is self._parameter:
            self.__sync_model_to_view()


class PathParameterViewController(ParameterViewController, Observer):
    def __init__(
        self,
        parameter: PathParameter,
        file_dialog_factory: FileDialogFactory,
        *,
        caption: str,
        name_filters: Sequence[str] | None,
        mime_type_filters: Sequence[str] | None,
        selected_name_filter: str | None,
        tool_tip: str,
        on_filter_selected: Callable[[str], None] | None = None,
    ) -> None:
        super().__init__()
        self._parameter = parameter
        self._file_dialog_factory = file_dialog_factory
        self._caption = caption
        self._name_filters = name_filters
        self._mime_type_filters = mime_type_filters
        self._selected_name_filter = selected_name_filter
        self._on_filter_selected = on_filter_selected
        self._line_edit = QLineEdit()
        self._browse_button = QPushButton('Browse')
        self._widget = QWidget()

        if tool_tip:
            self._line_edit.setToolTip(tool_tip)

        layout = QHBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._line_edit)
        layout.addWidget(self._browse_button)
        self._widget.setLayout(layout)

        self.__sync_model_to_view()
        parameter.add_observer(self)
        self._line_edit.editingFinished.connect(self.__sync_path_to_model)

    @classmethod
    def create_file_opener(
        cls,
        parameter: PathParameter,
        file_dialog_factory: FileDialogFactory,
        *,
        caption: str = 'Open File',
        name_filters: Sequence[str] | None = None,
        mime_type_filters: Sequence[str] | None = None,
        selected_name_filter: str | None = None,
        tool_tip: str = '',
        on_filter_selected: Callable[[str], None] | None = None,
    ) -> PathParameterViewController:
        view_controller = cls(
            parameter,
            file_dialog_factory,
            caption=caption,
            name_filters=name_filters,
            mime_type_filters=mime_type_filters,
            selected_name_filter=selected_name_filter,
            tool_tip=tool_tip,
            on_filter_selected=on_filter_selected,
        )
        view_controller._browse_button.clicked.connect(view_controller._choose_file_to_open)
        return view_controller

    @classmethod
    def create_file_saver(
        cls,
        parameter: PathParameter,
        file_dialog_factory: FileDialogFactory,
        *,
        caption: str = 'Save File',
        name_filters: Sequence[str] | None = None,
        mime_type_filters: Sequence[str] | None = None,
        selected_name_filter: str | None = None,
        tool_tip: str = '',
    ) -> PathParameterViewController:
        view_controller = cls(
            parameter,
            file_dialog_factory,
            caption=caption,
            name_filters=name_filters,
            mime_type_filters=mime_type_filters,
            selected_name_filter=selected_name_filter,
            tool_tip=tool_tip,
        )
        view_controller._browse_button.clicked.connect(view_controller._choose_file_to_save)
        return view_controller

    @classmethod
    def create_directory_chooser(
        cls,
        parameter: PathParameter,
        file_dialog_factory: FileDialogFactory,
        *,
        caption: str = 'Choose Directory',
        tool_tip: str = '',
    ) -> PathParameterViewController:
        view_controller = cls(
            parameter,
            file_dialog_factory,
            caption=caption,
            name_filters=None,
            mime_type_filters=None,
            selected_name_filter=None,
            tool_tip=tool_tip,
        )
        view_controller._browse_button.clicked.connect(view_controller._choose_directory)
        return view_controller

    def get_widget(self) -> QWidget:
        return self._widget

    def set_selected_name_filter(self, name: str | None) -> None:
        self._selected_name_filter = name

    def __sync_path_to_model(self) -> None:
        path = Path(self._line_edit.text())
        self._parameter.set_value(path)

    def _choose_file_to_open(self) -> None:
        path, name_filter = self._file_dialog_factory.get_open_file_path(
            self._widget,
            self._caption,
            self._name_filters,
            self._mime_type_filters,
            self._selected_name_filter,
        )

        if path:
            self._parameter.set_value(path)
            if name_filter and self._on_filter_selected is not None:
                self._on_filter_selected(name_filter)

    def _choose_file_to_save(self) -> None:
        path, _ = self._file_dialog_factory.get_save_file_path(
            self._widget,
            self._caption,
            self._name_filters,
            self._mime_type_filters,
            self._selected_name_filter,
        )

        if path:
            self._parameter.set_value(path)

    def _choose_directory(self) -> None:
        path = self._file_dialog_factory.get_existing_directory_path(self._widget, self._caption)

        if path:
            self._parameter.set_value(path)

    def __sync_model_to_view(self) -> None:
        path = self._parameter.get_value()
        self._line_edit.setText(str(path))

    def _update(self, observable: Observable) -> None:
        if observable is self._parameter:
            self.__sync_model_to_view()


class IntegerLineEditParameterViewController(ParameterViewController, Observer):
    def __init__(self, parameter: IntegerParameter, *, tool_tip: str = '') -> None:
        super().__init__()
        self._parameter = parameter
        self._widget = QLineEdit()

        if tool_tip:
            self._widget.setToolTip(tool_tip)

        validator = QIntValidator()
        bottom = parameter.get_minimum()
        top = parameter.get_maximum()

        if bottom is not None:
            validator.setBottom(bottom)

        if top is not None:
            validator.setTop(top)

        self._widget.setValidator(validator)

        self.__sync_model_to_view()
        self._widget.editingFinished.connect(self.__sync_view_to_model)
        parameter.add_observer(self)

    def get_widget(self) -> QWidget:
        return self._widget

    def __sync_view_to_model(self) -> None:
        text = self._widget.text()

        try:
            value = int(text)
        except ValueError:
            logger.warning(f'Failed to convert "{text}" to int!')
        else:
            self._parameter.set_value(value)

    def __sync_model_to_view(self) -> None:
        self._widget.setText(str(self._parameter.get_value()))

    def _update(self, observable: Observable) -> None:
        if observable is self._parameter:
            self.__sync_model_to_view()


class DecimalLineEditParameterViewController(ParameterViewController, Observer):
    def __init__(
        self, parameter: RealParameter, *, is_signed: bool = False, tool_tip: str = ''
    ) -> None:
        super().__init__()
        self._parameter = parameter
        self._widget = DecimalLineEdit.create_instance(is_signed=is_signed)

        if tool_tip:
            self._widget.setToolTip(tool_tip)

        self.__sync_model_to_view()
        self._widget.value_changed.connect(self.__sync_view_to_model)
        parameter.add_observer(self)

    def get_widget(self) -> QWidget:
        return self._widget

    def __sync_view_to_model(self, value: Decimal) -> None:
        self._parameter.set_value(float(value))

    def __sync_model_to_view(self) -> None:
        self._widget.set_value(Decimal(str(self._parameter.get_value())))

    def _update(self, observable: Observable) -> None:
        if observable is self._parameter:
            self.__sync_model_to_view()


class DecimalSliderParameterViewController(ParameterViewController, Observer):
    def __init__(self, parameter: RealParameter, *, tool_tip: str = '') -> None:
        super().__init__()
        self._parameter = parameter
        self._widget = DecimalSlider.create_instance(Qt.Orientation.Horizontal)

        if tool_tip:
            self._widget.setToolTip(tool_tip)

        self.__sync_model_to_view()
        self._widget.value_changed.connect(self.__sync_view_to_model)
        parameter.add_observer(self)

    def get_widget(self) -> QWidget:
        return self._widget

    def __sync_view_to_model(self, value: Decimal) -> None:
        self._parameter.set_value(float(value))

    def __sync_model_to_view(self) -> None:
        minimum = self._parameter.get_minimum()
        maximum = self._parameter.get_maximum()

        if minimum is None or maximum is None:
            raise ValueError('Range not provided!')
        else:
            value = Decimal(str(self._parameter.get_value()))
            range_ = Interval[Decimal](Decimal(str(minimum)), Decimal(str(maximum)))
            self._widget.set_value_and_range(value, range_)

    def _update(self, observable: Observable) -> None:
        if observable is self._parameter:
            self.__sync_model_to_view()


def _create_uuid_validator() -> QRegularExpressionValidator:
    hexre = '[0-9A-Fa-f]'
    uuidre = f'{hexre}{{8}}-{hexre}{{4}}-{hexre}{{4}}-{hexre}{{4}}-{hexre}{{12}}'
    return QRegularExpressionValidator(QRegularExpression(uuidre))


class UUIDLineEditParameterViewController(ParameterViewController, Observer):
    def __init__(self, parameter: UUIDParameter, *, tool_tip: str = '') -> None:
        super().__init__()
        self._parameter = parameter
        self._widget = QLineEdit()
        self._widget.setValidator(_create_uuid_validator())

        if tool_tip:
            self._widget.setToolTip(tool_tip)

        self.__sync_model_to_view()
        self._widget.editingFinished.connect(self.__sync_view_to_model)
        parameter.add_observer(self)

    def get_widget(self) -> QWidget:
        return self._widget

    def __sync_view_to_model(self) -> None:
        text = self._widget.text()

        try:
            self._parameter.set_value_from_string(text)
        except ValueError:
            logger.warning(f'Failed to convert "{text}" to UUID!')

    def __sync_model_to_view(self) -> None:
        self._widget.setText(self._parameter.get_value_as_string())

    def _update(self, observable: Observable) -> None:
        if observable is self._parameter:
            self.__sync_model_to_view()


def _is_signed(parameter: RealParameter, is_signed: bool | None) -> bool:
    """Whether the editor accepts negatives, inferred from the parameter's own bounds."""
    if is_signed is not None:
        return is_signed

    minimum = parameter.get_minimum()
    return minimum is None or minimum < 0.0


class LengthParameterViewController(ParameterViewController, Observer):
    """Binds a length parameter in meters to a magnitude line edit plus a unit combo box.

    The parameter is the only place the value lives; the widgets carry the display unit and
    the magnitude rendered in it. Values auto-scale to the largest SI-prefixed unit that
    keeps them at or above one, until the user picks a unit, after which their choice sticks.

    *is_negated* shows and edits the parameter's negation, for a length stored with the
    opposite sign convention to the one shown; the parameter's maximum then bounds what is
    shown from below, so it decides the signedness.
    """

    def __init__(
        self,
        parameter: RealParameter,
        *,
        is_signed: bool | None = None,
        is_negated: bool = False,
        default_unit: LengthUnit = LengthUnit.METER,
        tool_tip: str = '',
    ) -> None:
        super().__init__()
        self._parameter = parameter
        self._unit_is_explicit = False
        self._sign = Decimal(-1) if is_negated else Decimal(1)

        if is_negated and is_signed is None:
            maximum = parameter.get_maximum()
            signed = maximum is None or maximum > 0.0
        else:
            signed = _is_signed(parameter, is_signed)

        self._line_edit = DecimalLineEdit.create_instance(is_signed=signed)

        if not signed:
            # create_instance only installs a typing validator; this clamps get_value too.
            self._line_edit.set_minimum(Decimal())

        self._units_combo_box = QComboBox()
        self._unit_indexes: dict[LengthUnit, int] = {}
        self._widget = QWidget()

        # Largest unit first, so the combo box reads m, mm, um, nm, angstrom, pm.
        for unit in reversed(LengthUnit):
            self._unit_indexes[unit] = self._units_combo_box.count()
            self._units_combo_box.addItem(unit.label, unit)

        self._select_unit(default_unit)

        if tool_tip:
            self._line_edit.setToolTip(tool_tip)

        layout = QHBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._line_edit)
        layout.addWidget(self._units_combo_box)
        self._widget.setLayout(layout)

        self.__sync_model_to_view()
        self._line_edit.value_changed.connect(self.__sync_view_to_model)
        self._units_combo_box.activated.connect(self.__handle_unit_activated)
        parameter.add_observer(self)

    def get_widget(self) -> QWidget:
        return self._widget

    @property
    def _current_unit(self) -> LengthUnit:
        return self._units_combo_box.currentData()

    def _select_unit(self, unit: LengthUnit) -> None:
        self._units_combo_box.setCurrentIndex(self._unit_indexes[unit])

    def __handle_unit_activated(self, index: int) -> None:
        # An explicit choice sticks: stop auto-scaling and re-render in the chosen unit.
        self._unit_is_explicit = True
        self.__sync_model_to_view()

    def __sync_view_to_model(self, value: Decimal) -> None:
        # Read back rather than trusting the payload: DecimalLineEdit emits its raw input,
        # while get_value applies the minimum that the unsigned case installs.
        magnitude = self._line_edit.get_value()
        length_m = self._sign * magnitude * self._current_unit.decimal_meters_per_unit
        # Adding zero keeps a negated zero from being stored as -0.
        self._parameter.set_value(float(length_m) + 0.0)

    def __sync_model_to_view(self) -> None:
        length_m = self._sign * Decimal(str(self._parameter.get_value()))

        if length_m.is_zero():
            # A zero shows unsigned, whichever sign it was stored or negated with.
            length_m = abs(length_m)

        # Zero carries no magnitude to infer a unit from, so default_unit is what shows.
        if not self._unit_is_explicit and not length_m.is_zero():
            self._select_unit(LengthUnit.from_meters(float(length_m)))

        self._line_edit.set_value(length_m / self._current_unit.decimal_meters_per_unit)

    def _update(self, observable: Observable) -> None:
        if observable is self._parameter:
            self.__sync_model_to_view()


class AngleUnit(Enum):
    """The units an angle editor offers to read and write an angle in.

    A presentation choice only: a parameter always holds its value in the unit its
    field declares, degrees or radians, and the turn is offered for display alone.
    The member value pairs the number of these units in one full cycle with its
    display label. Converting by the ratio of two such counts keeps the exact 360,
    where the reciprocals 1/360 and 1/(2*pi) would not terminate.
    """

    RADIAN = (TWO_PI, 'rad')
    DEGREE = (360.0, 'deg')
    TURN = (1.0, 'turn')

    def __init__(self, units_per_turn: float, label: str) -> None:
        self.label = label
        # Decimal.from_float is exact for every float, including the irrational 2*pi, and is
        # not rounded by the active decimal context the way 2 * Decimal(pi) would be.
        self.decimal_units_per_turn: Decimal = Decimal.from_float(units_per_turn)


class AngleParameterViewController(ParameterViewController, Observer):
    """Binds an angle parameter to a magnitude line edit plus a unit combo box.

    *unit* is the unit the parameter holds its value in, and *default_unit* the one
    shown until the user picks another, which defaults to *unit*. Unlike
    :class:`LengthParameterViewController` there is no auto-selection: degree, radian
    and turn are a presentation choice rather than a magnitude ladder, so the displayed
    unit changes only when the user picks one, and the stored value never changes unit.
    """

    def __init__(
        self,
        parameter: RealParameter,
        *,
        unit: AngleUnit,
        is_signed: bool | None = None,
        default_unit: AngleUnit | None = None,
        tool_tip: str = '',
    ) -> None:
        super().__init__()
        self._parameter = parameter
        self._unit = unit
        signed = _is_signed(parameter, is_signed)
        self._line_edit = DecimalLineEdit.create_instance(is_signed=signed)

        if not signed:
            # create_instance only installs a typing validator; this clamps get_value too.
            self._line_edit.set_minimum(Decimal())

        self._units_combo_box = QComboBox()
        self._unit_indexes: dict[AngleUnit, int] = {}
        self._widget = QWidget()

        for member in AngleUnit:
            self._unit_indexes[member] = self._units_combo_box.count()
            self._units_combo_box.addItem(member.label, member)

        self._select_unit(unit if default_unit is None else default_unit)

        if tool_tip:
            self._line_edit.setToolTip(tool_tip)

        layout = QHBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._line_edit)
        layout.addWidget(self._units_combo_box)
        self._widget.setLayout(layout)

        self.__sync_model_to_view()
        self._line_edit.value_changed.connect(self.__sync_view_to_model)
        self._units_combo_box.activated.connect(self.__handle_unit_activated)
        parameter.add_observer(self)

    def get_widget(self) -> QWidget:
        return self._widget

    @property
    def _current_unit(self) -> AngleUnit:
        return self._units_combo_box.currentData()

    def _select_unit(self, unit: AngleUnit) -> None:
        self._units_combo_box.setCurrentIndex(self._unit_indexes[unit])

    def __handle_unit_activated(self, index: int) -> None:
        self.__sync_model_to_view()

    def __sync_view_to_model(self, value: Decimal) -> None:
        magnitude = self._line_edit.get_value()

        if self._current_unit is not self._unit:
            magnitude *= (
                self._unit.decimal_units_per_turn / self._current_unit.decimal_units_per_turn
            )

        self._parameter.set_value(float(magnitude))

    def __sync_model_to_view(self) -> None:
        # Through str, as the length editor does, so a stored 0.1 reads back as 0.1.
        magnitude = Decimal(str(self._parameter.get_value()))

        if self._current_unit is not self._unit:
            magnitude *= (
                self._current_unit.decimal_units_per_turn / self._unit.decimal_units_per_turn
            )

        self._line_edit.set_value(magnitude)

    def _update(self, observable: Observable) -> None:
        if observable is self._parameter:
            self.__sync_model_to_view()


class ComplexSequenceTableModel(QAbstractTableModel):
    """A sequence of complex values as rows of amplitude and phase, in radians.

    Rows are headed by their index from zero, which is the position a value holds in
    the sequence. An edit changes one of the two polar parts and keeps the other.
    """

    _HEADERS: Final = ('Amplitude', 'Phase [rad]')

    def __init__(self, parameter: ComplexSequenceParameter, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._parameter = parameter

    def flags(self, index: QModelIndex) -> Qt.ItemFlags:
        value = super().flags(index)

        if index.isValid():
            value |= Qt.ItemFlag.ItemIsEditable

        return value

    def headerData(  # noqa: N802
        self,
        section: int,
        orientation: Qt.Orientation,
        role: int = Qt.ItemDataRole.DisplayRole,
    ) -> Any:
        if role != Qt.ItemDataRole.DisplayRole:
            return None

        if orientation == Qt.Orientation.Horizontal:
            return self._HEADERS[section]

        return str(section)

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        if not index.isValid() or role not in (
            Qt.ItemDataRole.DisplayRole,
            Qt.ItemDataRole.EditRole,
        ):
            return None

        value = self._parameter[index.row()]

        if index.column() == 0:
            return f'{abs(value):.6g}'

        return f'{cmath.phase(value):.6g}'

    def setData(  # noqa: N802
        self, index: QModelIndex, value: Any, role: int = Qt.ItemDataRole.EditRole
    ) -> bool:
        if not index.isValid() or role != Qt.ItemDataRole.EditRole:
            return False

        try:
            number = float(value)
        except (TypeError, ValueError):
            return False

        if not math.isfinite(number):
            return False

        current = self._parameter[index.row()]

        if index.column() == 0:
            # A zero value has no phase to keep, so it takes phase zero.
            updated = cmath.rect(number, cmath.phase(current))
        else:
            updated = cmath.rect(abs(current), number)

        self._parameter[index.row()] = updated
        self.dataChanged.emit(index, index)
        return True

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: N802
        return len(self._parameter)

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: N802
        return len(self._HEADERS)

    def append_row(self) -> None:
        """Add a zero, so the sequence means the same thing until the new value is edited."""
        self._parameter.insert(len(self._parameter), 0j)

    def remove_last_row(self) -> None:
        """Drop the last value, keeping at least one."""
        if len(self._parameter) > 1:
            del self._parameter[len(self._parameter) - 1]

    def refresh(self) -> None:
        self.beginResetModel()
        self.endResetModel()


class ComplexSequenceParameterViewController(ParameterViewController, Observer):
    """A table of amplitude and phase per value, with buttons to add and remove values."""

    def __init__(self, parameter: ComplexSequenceParameter, *, tool_tip: str = '') -> None:
        super().__init__()
        self._parameter = parameter
        self._model = ComplexSequenceTableModel(parameter)
        self._table_view = QTableView()
        self._table_view.setModel(self._model)
        header = self._table_view.horizontalHeader()
        header.setSectionResizeMode(header.ResizeMode.ResizeToContents)

        self._add_button = QPushButton('Add')
        self._add_button.clicked.connect(self._model.append_row)
        self._remove_button = QPushButton('Remove Last')
        self._remove_button.clicked.connect(self._model.remove_last_row)

        button_layout = QHBoxLayout()
        button_layout.setContentsMargins(0, 0, 0, 0)
        button_layout.addWidget(self._add_button)
        button_layout.addWidget(self._remove_button)

        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._table_view)
        layout.addLayout(button_layout)

        self._widget = QWidget()
        self._widget.setLayout(layout)

        if tool_tip:
            self._widget.setToolTip(tool_tip)

        self.__sync_model_to_view()
        parameter.add_observer(self)

    def get_widget(self) -> QWidget:
        return self._widget

    def __sync_model_to_view(self) -> None:
        self._model.refresh()
        self._remove_button.setEnabled(len(self._parameter) > 1)

    def _update(self, observable: Observable) -> None:
        if observable is self._parameter:
            self.__sync_model_to_view()


def create_whole_number_view_controller(
    parameter: IntegerParameter, *, tool_tip: str = ''
) -> ParameterViewController:
    """A spin box where there is a floor to count from, a line edit otherwise.

    Public because a caller laying out several whole numbers itself needs the
    same choice made the same way, and needs it without the None that the
    general dispatcher returns for a type no editor covers.
    """
    if parameter.get_minimum() is None:
        return IntegerLineEditParameterViewController(parameter, tool_tip=tool_tip)

    return SpinBoxParameterViewController(parameter, tool_tip=tool_tip)


def _real_number_editor(
    parameter: RealParameter,
    unit: Unit | None,
    *,
    display_unit: LengthUnit | None = None,
    tool_tip: str = '',
) -> ParameterViewController:
    """A unit ladder where the field names a unit, else a slider or a line edit.

    A bounded real slides between its ends; an unbounded one has nothing to
    slide between and gets a line edit. A real naming a unit gets neither: a
    length is read and written in whichever SI prefix suits its magnitude --
    *display_unit* where the value is zero and suggests none -- and a slider
    over the whole range would make the small end unreachable. An angle is
    shown in the unit its field declares until the user picks another.
    """
    # A length editor holds meters, and an angle editor holds whichever angle unit
    # the field declares, so neither rescales the stored value.
    if unit is Unit.METER:
        return LengthParameterViewController(
            parameter, default_unit=display_unit or LengthUnit.METER, tool_tip=tool_tip
        )

    angle_units = {Unit.DEGREE: AngleUnit.DEGREE, Unit.RADIAN: AngleUnit.RADIAN}

    if unit in angle_units:
        return AngleParameterViewController(parameter, unit=angle_units[unit], tool_tip=tool_tip)

    if parameter.get_minimum() is not None and parameter.get_maximum() is not None:
        return DecimalSliderParameterViewController(parameter, tool_tip=tool_tip)

    return DecimalLineEditParameterViewController(parameter, tool_tip=tool_tip)


def create_parameter_view_controller(
    parameter: Parameter[Any],
    *,
    name: str = '',
    label: str = '',
    tool_tip: str = '',
    choices: Sequence[str] = (),
    unit: Unit | None = None,
    display_unit: LengthUnit | None = None,
) -> ParameterViewController | None:
    """The editor a parameter gets, chosen from what its declaration says about it.

    One place decides, so that two panels built from two kinds of declaration
    put the same widget on the same kind of value. A field with a fixed set of
    values is a combo box and a boolean is a check box. A number is editable
    within its bounds where they are given: a whole number with a floor is a
    spin box, and a real number with both ends is a slider. Without those a
    spin box has nothing to count from and a slider nothing to slide between,
    so both fall back to a line edit that accepts any value of the right type.
    A sequence of complex values is a table of amplitude and phase.

    *name* is used only to say which field was skipped when no editor covers
    it, which is a gap here rather than a bad declaration. Returns None in
    that case, so a caller can leave the row out rather than show a blank.
    """
    if isinstance(parameter, BooleanParameter):
        # The text rides on the check box rather than the row's label, so the
        # box reads as the sentence it is instead of as a value beside a name.
        return CheckBoxParameterViewController(parameter, label, tool_tip=tool_tip)

    if isinstance(parameter, IntegerParameter):
        return create_whole_number_view_controller(parameter, tool_tip=tool_tip)

    if isinstance(parameter, RealParameter):
        return _real_number_editor(parameter, unit, display_unit=display_unit, tool_tip=tool_tip)

    if isinstance(parameter, StringParameter):
        if choices:
            return ComboBoxParameterViewController(parameter, choices, tool_tip=tool_tip)

        return LineEditParameterViewController(parameter, tool_tip=tool_tip)

    if isinstance(parameter, ComplexSequenceParameter):
        return ComplexSequenceParameterViewController(parameter, tool_tip=tool_tip)

    logger.warning(f'No editor for "{name}" ({type(parameter).__name__}); omitted.')
    return None


class ParameterWidget(QWidget):
    def __init__(
        self, view_controllers: Sequence[ParameterViewController], parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self._view_controllers = view_controllers


class ParameterDialog(QDialog):
    def __init__(
        self,
        view_controllers: Sequence[ParameterViewController],
        button_box: QDialogButtonBox,
        parent: QWidget | None,
    ) -> None:
        super().__init__(parent)
        self._view_controllers = view_controllers

        button_box.addButton(QDialogButtonBox.StandardButton.Ok)
        button_box.accepted.connect(self.accept)


class ParameterViewBuilder:
    def __init__(self, file_dialog_factory: FileDialogFactory | None = None) -> None:
        self._file_dialog_factory = file_dialog_factory
        self._view_controllers_top: list[ParameterViewController] = list()
        self._view_controllers: dict[tuple[str, str], ParameterViewController] = dict()
        self._view_controllers_bottom: list[ParameterViewController] = list()

    def add_check_box(
        self,
        parameter: BooleanParameter,
        label: str,
        *,
        tool_tip: str = '',
        group: str = '',
    ) -> None:
        view_controller = CheckBoxParameterViewController(parameter, '', tool_tip=tool_tip)
        self.add_view_controller(view_controller, label, group=group)

    def add_combo_box(
        self,
        parameter: Parameter[str],
        items: Iterable[str],
        label: str,
        *,
        tool_tip: str = '',
        group: str = '',
    ) -> None:
        view_controller = ComboBoxParameterViewController(parameter, items, tool_tip=tool_tip)
        self.add_view_controller(view_controller, label, group=group)

    def add_file_opener(
        self,
        parameter: PathParameter,
        label: str,
        *,
        caption: str = 'Open File',
        name_filters: Sequence[str] | None = None,
        mime_type_filters: Sequence[str] | None = None,
        selected_name_filter: str | None = None,
        tool_tip: str = '',
        group: str = '',
    ) -> None:
        if self._file_dialog_factory is None:
            raise ValueError('Cannot add file chooser without FileDialogFactory!')
        else:
            view_controller = PathParameterViewController.create_file_opener(
                parameter,
                self._file_dialog_factory,
                caption=caption,
                name_filters=name_filters,
                mime_type_filters=mime_type_filters,
                selected_name_filter=selected_name_filter,
                tool_tip=tool_tip,
            )
            self.add_view_controller(view_controller, label, group=group)

    def add_file_saver(
        self,
        parameter: PathParameter,
        label: str,
        *,
        caption: str = 'Save File',
        name_filters: Sequence[str] | None = None,
        mime_type_filters: Sequence[str] | None = None,
        selected_name_filter: str | None = None,
        tool_tip: str = '',
        group: str = '',
    ) -> None:
        if self._file_dialog_factory is None:
            raise ValueError('Cannot add file chooser without FileDialogFactory!')
        else:
            view_controller = PathParameterViewController.create_file_saver(
                parameter,
                self._file_dialog_factory,
                caption=caption,
                name_filters=name_filters,
                mime_type_filters=mime_type_filters,
                selected_name_filter=selected_name_filter,
                tool_tip=tool_tip,
            )
            self.add_view_controller(view_controller, label, group=group)

    def add_directory_chooser(
        self, parameter: PathParameter, label: str, *, tool_tip: str = '', group: str = ''
    ) -> None:
        if self._file_dialog_factory is None:
            raise ValueError('Cannot add directory chooser without FileDialogFactory!')
        else:
            view_controller = PathParameterViewController.create_directory_chooser(
                parameter,
                self._file_dialog_factory,
                tool_tip=tool_tip,
            )
            self.add_view_controller(view_controller, label, group=group)

    def add_spin_box(
        self,
        parameter: IntegerParameter,
        label: str,
        *,
        tool_tip: str = '',
        group: str = '',
    ) -> None:
        view_controller = SpinBoxParameterViewController(parameter, tool_tip=tool_tip)
        self.add_view_controller(view_controller, label, group=group)

    def add_line_edit(
        self,
        parameter: StringParameter,
        label: str,
        *,
        validator: QValidator | None = None,
        tool_tip: str = '',
        group: str = '',
    ) -> None:
        view_controller = LineEditParameterViewController(
            parameter, validator=validator, tool_tip=tool_tip
        )
        self.add_view_controller(view_controller, label, group=group)

    def add_integer_line_edit(
        self,
        parameter: IntegerParameter,
        label: str,
        *,
        tool_tip: str = '',
        group: str = '',
    ) -> None:
        view_controller = IntegerLineEditParameterViewController(parameter, tool_tip=tool_tip)
        self.add_view_controller(view_controller, label, group=group)

    def add_decimal_line_edit(
        self,
        parameter: RealParameter,
        label: str,
        *,
        tool_tip: str = '',
        group: str = '',
    ) -> None:
        view_controller = DecimalLineEditParameterViewController(parameter, tool_tip=tool_tip)
        self.add_view_controller(view_controller, label, group=group)

    def add_decimal_slider(
        self,
        parameter: RealParameter,
        label: str,
        *,
        tool_tip: str = '',
        group: str = '',
    ) -> None:
        view_controller = DecimalSliderParameterViewController(parameter, tool_tip=tool_tip)
        self.add_view_controller(view_controller, label, group=group)

    def add_uuid_line_edit(
        self,
        parameter: UUIDParameter,
        label: str,
        *,
        tool_tip: str = '',
        group: str = '',
    ) -> None:
        view_controller = UUIDLineEditParameterViewController(parameter, tool_tip=tool_tip)
        self.add_view_controller(view_controller, label, group=group)

    def add_length_widget(
        self,
        parameter: RealParameter,
        label: str,
        *,
        is_signed: bool | None = None,
        default_unit: LengthUnit = LengthUnit.METER,
        tool_tip: str = '',
        group: str = '',
    ) -> None:
        view_controller = LengthParameterViewController(
            parameter, is_signed=is_signed, default_unit=default_unit, tool_tip=tool_tip
        )
        self.add_view_controller(view_controller, label, group=group)

    def add_angle_widget(
        self,
        parameter: RealParameter,
        label: str,
        *,
        unit: AngleUnit,
        is_signed: bool | None = None,
        default_unit: AngleUnit | None = None,
        tool_tip: str = '',
        group: str = '',
    ) -> None:
        view_controller = AngleParameterViewController(
            parameter, unit=unit, is_signed=is_signed, default_unit=default_unit, tool_tip=tool_tip
        )
        self.add_view_controller(view_controller, label, group=group)

    def add_view_controller_to_top(self, view_controller: ParameterViewController) -> None:
        self._view_controllers_top.append(view_controller)

    def add_view_controller(
        self,
        view_controller: ParameterViewController,
        label: str,
        *,
        group: str = '',
    ) -> None:
        self._view_controllers[group, label] = view_controller

    def add_view_controller_to_bottom(self, view_controller: ParameterViewController) -> None:
        self._view_controllers_bottom.append(view_controller)

    def _build_layout(self, *, add_stretch: bool) -> QVBoxLayout:
        group_dict: dict[str, QFormLayout] = dict()

        for (group_name, widget_label), vc in self._view_controllers.items():
            try:
                form_layout = group_dict[group_name]
            except KeyError:
                form_layout = QFormLayout()
                group_dict[group_name] = form_layout

            form_layout.addRow(widget_label, vc.get_widget())

        layout = QVBoxLayout()

        for view_controller in self._view_controllers_top:
            layout.addWidget(view_controller.get_widget())

        for group_name, group_layout in group_dict.items():
            if group_name:
                group_box = QGroupBox(group_name)
                group_box.setLayout(group_layout)
                layout.addWidget(group_box)
            elif group_layout.count() > 0:
                layout.addLayout(group_layout)

        for view_controller in self._view_controllers_bottom:
            layout.addWidget(view_controller.get_widget())

        if add_stretch:
            layout.addStretch()

        return layout

    def _flush_view_controllers(self) -> Sequence[ParameterViewController]:
        view_controllers: list[ParameterViewController] = list()
        view_controllers.extend(self._view_controllers_top)
        view_controllers.extend(self._view_controllers.values())
        view_controllers.extend(self._view_controllers_bottom)

        self._view_controllers_top.clear()
        self._view_controllers.clear()
        self._view_controllers_bottom.clear()

        return view_controllers

    def build_widget(self, add_stretch: bool = True) -> QWidget:
        layout = self._build_layout(add_stretch=add_stretch)

        widget = ParameterWidget(self._flush_view_controllers())
        widget.setLayout(layout)

        return widget

    def build_dialog(self, window_title: str, parent: QWidget | None) -> QDialog:
        button_box = QDialogButtonBox()
        layout = self._build_layout(add_stretch=True)
        layout.addWidget(button_box)

        dialog = ParameterDialog(self._flush_view_controllers(), button_box, parent)
        dialog.setLayout(layout)
        dialog.setWindowTitle(window_title)

        return dialog
