"""Unit tests for the parameter view controllers.

Each binds a parameter to one or more widgets, so the parameter -- not the widget -- is
the value under test. The unit-aware controllers bind a `RealParameter` in base SI units
to a magnitude line edit plus a unit combo box.
"""

from __future__ import annotations
from decimal import Decimal
from uuid import UUID

import pytest

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QValidator
from PyQt5.QtWidgets import QApplication

from ptychodus.api.constants import PI, TWO_PI, LengthUnit
from ptychodus.model.parameters import ComplexSequenceParameter, RealParameter, UUIDParameter
from ptychodus.controller.parameters import (
    AngleParameterViewController,
    AngleUnit,
    ComplexSequenceParameterViewController,
    ComplexSequenceTableModel,
    LengthParameterViewController,
    UUIDLineEditParameterViewController,
    create_parameter_view_controller,
)


def _real(
    value: float, *, minimum: float | None = None, maximum: float | None = None
) -> RealParameter:
    return RealParameter(value, None, minimum=minimum, maximum=maximum)


def _uuid(value: str = '123e4567-e89b-12d3-a456-426614174000') -> UUIDParameter:
    return UUIDParameter(UUID(value), None)


def _activate_unit(view_controller, label: str) -> None:
    """Mimic a user picking a unit: set the index, then fire `activated` as Qt would."""
    combo_box = view_controller._units_combo_box
    index = combo_box.findText(label)
    assert index != -1, f'no {label!r} entry'
    combo_box.setCurrentIndex(index)
    combo_box.activated.emit(index)


class TestLength:
    def test_combo_box_lists_units_largest_first(self, qapp: QApplication) -> None:
        vc = LengthParameterViewController(_real(0.0))
        combo_box = vc._units_combo_box
        labels = [combo_box.itemText(i) for i in range(combo_box.count())]

        assert labels == ['m', 'mm', 'µm', 'nm', 'Å', 'pm']

    def test_default_unit_is_meters(self, qapp: QApplication) -> None:
        vc = LengthParameterViewController(_real(0.0))

        assert vc._units_combo_box.currentData() is LengthUnit.METER

    def test_zero_valued_parameter_honors_the_preferred_unit(self, qapp: QApplication) -> None:
        """The defocus regression: a parameter defaulting to zero used to fall back to meters,
        so typing 800 to mean microns silently set the parameter to 800 metres."""
        parameter = _real(0.0)
        vc = LengthParameterViewController(parameter, default_unit=LengthUnit.MICROMETER)

        assert vc._units_combo_box.currentData() is LengthUnit.MICROMETER

        vc._line_edit.set_value(Decimal(800))

        assert parameter.get_value() == pytest.approx(8e-4)

    def test_without_a_preferred_unit_zero_still_means_meters(self, qapp: QApplication) -> None:
        parameter = _real(0.0)
        vc = LengthParameterViewController(parameter)
        vc._line_edit.set_value(Decimal(800))

        assert parameter.get_value() == pytest.approx(800.0)

    def test_non_zero_parameter_auto_selects_a_unit(self, qapp: QApplication) -> None:
        vc = LengthParameterViewController(_real(1.5e-9))

        assert vc._units_combo_box.currentData() is LengthUnit.NANOMETER
        assert vc._line_edit.get_value() == Decimal('1.5')

    def test_auto_selection_overrides_the_preferred_unit(self, qapp: QApplication) -> None:
        vc = LengthParameterViewController(_real(2e-3), default_unit=LengthUnit.MICROMETER)

        assert vc._units_combo_box.currentData() is LengthUnit.MILLIMETER

    def test_model_change_rescales_the_display(self, qapp: QApplication) -> None:
        parameter = _real(1e-9)
        vc = LengthParameterViewController(parameter)
        parameter.set_value(2e-3)

        assert vc._units_combo_box.currentData() is LengthUnit.MILLIMETER
        assert vc._line_edit.get_value() == Decimal(2)

    def test_an_explicit_unit_choice_sticks(self, qapp: QApplication) -> None:
        """Picking mm then typing 0.5 must not rewrite the field to 500 µm."""
        parameter = _real(0.0)
        vc = LengthParameterViewController(parameter)
        _activate_unit(vc, 'mm')
        vc._line_edit.set_value(Decimal('0.5'))

        assert parameter.get_value() == pytest.approx(5e-4)
        assert vc._units_combo_box.currentData() is LengthUnit.MILLIMETER
        assert vc._line_edit.get_value() == Decimal('0.5')

    def test_an_explicit_choice_survives_a_model_change(self, qapp: QApplication) -> None:
        parameter = _real(0.0)
        vc = LengthParameterViewController(parameter)
        _activate_unit(vc, 'mm')
        parameter.set_value(2e-6)

        assert vc._units_combo_box.currentData() is LengthUnit.MILLIMETER
        assert vc._line_edit.get_value() == Decimal('0.002')

    def test_changing_the_unit_preserves_the_physical_length(self, qapp: QApplication) -> None:
        parameter = _real(2e-3)
        vc = LengthParameterViewController(parameter)
        _activate_unit(vc, 'µm')

        assert parameter.get_value() == pytest.approx(2e-3)
        assert vc._line_edit.get_value() == Decimal(2000)

    def test_signedness_is_inferred_from_an_absent_minimum(self, qapp: QApplication) -> None:
        parameter = _real(0.0)
        vc = LengthParameterViewController(parameter, default_unit=LengthUnit.MICROMETER)
        vc._line_edit.set_value(Decimal(-800))

        assert parameter.get_value() == pytest.approx(-8e-4)

    def test_signedness_is_inferred_from_a_zero_minimum(self, qapp: QApplication) -> None:
        parameter = _real(0.0, minimum=0.0)
        vc = LengthParameterViewController(parameter, default_unit=LengthUnit.MICROMETER)
        vc._line_edit.set_value(Decimal(-800))

        assert parameter.get_value() == pytest.approx(0.0)

    def test_an_explicit_flag_overrides_inference(self, qapp: QApplication) -> None:
        parameter = _real(0.0)
        vc = LengthParameterViewController(parameter, is_signed=False)
        vc._line_edit.set_value(Decimal(-5))

        assert parameter.get_value() == pytest.approx(0.0)

    def test_meter_unit_does_not_add_a_trailing_zero(self, qapp: QApplication) -> None:
        vc = LengthParameterViewController(_real(0.0))
        vc._line_edit.set_value(Decimal('1.5'))

        assert str(vc._line_edit.get_value()) == '1.5'

    def test_non_finite_parameter_does_not_raise(self, qapp: QApplication) -> None:
        """Decimal('NaN').is_zero() is False, so NaN reaches the unit-selection path."""
        vc = LengthParameterViewController(_real(float('nan')))

        assert vc._units_combo_box.currentData() is LengthUnit.METER


class TestNegatedLength:
    """A length shown with the opposite sign to the one it is stored with."""

    def test_the_negation_is_shown(self, qapp: QApplication) -> None:
        vc = LengthParameterViewController(_real(-2e-3), is_negated=True)

        assert vc._units_combo_box.currentData() is LengthUnit.MILLIMETER
        assert vc._line_edit.get_value() == Decimal(2)

    def test_the_negation_is_stored(self, qapp: QApplication) -> None:
        parameter = _real(0.0)
        vc = LengthParameterViewController(
            parameter, is_negated=True, default_unit=LengthUnit.MICROMETER
        )
        vc._line_edit.set_value(Decimal(5))

        assert parameter.get_value() == pytest.approx(-5e-6)

    def test_an_unbounded_parameter_is_edited_signed(self, qapp: QApplication) -> None:
        parameter = _real(0.0)
        vc = LengthParameterViewController(
            parameter, is_negated=True, default_unit=LengthUnit.MICROMETER
        )
        vc._line_edit.set_value(Decimal(-5))

        assert parameter.get_value() == pytest.approx(5e-6)

    def test_signedness_is_inferred_from_a_zero_maximum(self, qapp: QApplication) -> None:
        """A parameter that is never positive shows a negation that is never negative."""
        parameter = _real(0.0, maximum=0.0)
        vc = LengthParameterViewController(parameter, is_negated=True)
        vc._line_edit.set_value(Decimal(-5))

        assert parameter.get_value() == pytest.approx(0.0)

    @pytest.mark.parametrize('value', [0.0, -0.0])
    def test_a_zero_shows_unsigned(self, qapp: QApplication, value: float) -> None:
        vc = LengthParameterViewController(_real(value), is_negated=True)

        assert not vc._line_edit.get_value().is_signed()

    def test_a_zero_is_stored_unsigned(self, qapp: QApplication) -> None:
        parameter = _real(1e-6)
        vc = LengthParameterViewController(parameter, is_negated=True)
        vc._line_edit.set_value(Decimal(0))

        assert str(parameter.get_value()) == '0.0'


class TestAngleUnit:
    def test_each_unit_counts_its_units_in_one_cycle(self) -> None:
        assert AngleUnit.RADIAN.decimal_units_per_turn == Decimal.from_float(TWO_PI)
        assert AngleUnit.DEGREE.decimal_units_per_turn == Decimal(360)
        assert AngleUnit.TURN.decimal_units_per_turn == Decimal(1)

    def test_labels(self) -> None:
        assert [unit.label for unit in AngleUnit] == ['rad', 'deg', 'turn']


class TestAngle:
    def test_combo_box_lists_the_angle_units(self, qapp: QApplication) -> None:
        vc = AngleParameterViewController(_real(0.0), unit=AngleUnit.RADIAN)
        combo_box = vc._units_combo_box
        labels = [combo_box.itemText(i) for i in range(combo_box.count())]

        assert labels == ['rad', 'deg', 'turn']

    @pytest.mark.parametrize('unit', [AngleUnit.RADIAN, AngleUnit.DEGREE])
    def test_the_declared_unit_shows_by_default(self, qapp: QApplication, unit: AngleUnit) -> None:
        vc = AngleParameterViewController(_real(0.0), unit=unit)

        assert vc._units_combo_box.currentData() is unit

    def test_preferred_unit_is_honored(self, qapp: QApplication) -> None:
        vc = AngleParameterViewController(
            _real(0.0), unit=AngleUnit.RADIAN, default_unit=AngleUnit.TURN
        )

        assert vc._units_combo_box.currentData() is AngleUnit.TURN

    @pytest.mark.parametrize('unit', [AngleUnit.RADIAN, AngleUnit.DEGREE])
    @pytest.mark.parametrize('value', [0.1, -1.0e-3, 123.456, PI])
    def test_the_declared_unit_reads_and_writes_exactly(
        self, qapp: QApplication, unit: AngleUnit, value: float
    ) -> None:
        """Shown in its own unit, a value passes through without arithmetic."""
        parameter = _real(value)
        vc = AngleParameterViewController(parameter, unit=unit)

        assert vc._line_edit.get_value() == Decimal(str(value))

        vc._line_edit.set_value(Decimal(str(value)))

        assert parameter.get_value() == value

    def test_degrees_shown_for_radians(self, qapp: QApplication) -> None:
        parameter = _real(0.0)
        vc = AngleParameterViewController(
            parameter, unit=AngleUnit.RADIAN, default_unit=AngleUnit.DEGREE
        )
        vc._line_edit.set_value(Decimal(90))

        assert parameter.get_value() == pytest.approx(0.5 * PI)

    def test_turns_shown_for_radians(self, qapp: QApplication) -> None:
        parameter = _real(0.0)
        vc = AngleParameterViewController(
            parameter, unit=AngleUnit.RADIAN, default_unit=AngleUnit.TURN
        )
        vc._line_edit.set_value(Decimal('-0.25'))

        assert parameter.get_value() == pytest.approx(-0.5 * PI)

    def test_turns_shown_for_degrees_are_exact(self, qapp: QApplication) -> None:
        parameter = _real(0.0)
        vc = AngleParameterViewController(
            parameter, unit=AngleUnit.DEGREE, default_unit=AngleUnit.TURN
        )
        vc._line_edit.set_value(Decimal('0.25'))

        assert parameter.get_value() == 90.0

    def test_radians_shown_for_degrees(self, qapp: QApplication) -> None:
        parameter = _real(0.0)
        vc = AngleParameterViewController(
            parameter, unit=AngleUnit.DEGREE, default_unit=AngleUnit.RADIAN
        )
        vc._line_edit.set_value(Decimal.from_float(TWO_PI))

        assert parameter.get_value() == pytest.approx(360.0)

    def test_the_unit_is_never_auto_selected(self, qapp: QApplication) -> None:
        """rad/deg/turn is a presentation choice, not a magnitude ladder."""
        parameter = _real(0.001)
        vc = AngleParameterViewController(parameter, unit=AngleUnit.RADIAN)

        assert vc._units_combo_box.currentData() is AngleUnit.RADIAN

        parameter.set_value(1000.0)

        assert vc._units_combo_box.currentData() is AngleUnit.RADIAN

    def test_changing_the_unit_preserves_the_angle(self, qapp: QApplication) -> None:
        parameter = _real(90.0)
        vc = AngleParameterViewController(parameter, unit=AngleUnit.DEGREE)
        _activate_unit(vc, 'turn')

        assert parameter.get_value() == 90.0
        assert vc._line_edit.get_value() == Decimal('0.25')

    def test_angles_are_signed_when_the_parameter_has_no_minimum(self, qapp: QApplication) -> None:
        """The angle editor used to hardcode unsigned, so a negative shift was unenterable."""
        parameter = _real(90.0)
        vc = AngleParameterViewController(parameter, unit=AngleUnit.DEGREE)
        vc._line_edit.set_value(Decimal('-90'))

        assert parameter.get_value() == -90.0


class TestUUID:
    def test_validator_accepts_a_well_formed_uuid(self, qapp: QApplication) -> None:
        view_controller = UUIDLineEditParameterViewController(_uuid())
        validator = view_controller._widget.validator()
        assert validator is not None

        state, _, _ = validator.validate('7c9e6679-7425-40de-944b-e07fc1f90ae7', 0)
        assert state == QValidator.State.Acceptable

    def test_validator_marks_a_truncated_uuid_intermediate(self, qapp: QApplication) -> None:
        """A partial UUID is still editable, which is why the model sync needs a guard."""
        view_controller = UUIDLineEditParameterViewController(_uuid())
        validator = view_controller._widget.validator()
        assert validator is not None

        state, _, _ = validator.validate('7c9e6679-7425-40de', 0)
        assert state == QValidator.State.Intermediate

    def test_validator_rejects_non_hex_text(self, qapp: QApplication) -> None:
        view_controller = UUIDLineEditParameterViewController(_uuid())
        validator = view_controller._widget.validator()
        assert validator is not None

        state, _, _ = validator.validate('not-a-uuid', 0)
        assert state == QValidator.State.Invalid

    def test_bad_text_leaves_the_parameter_unchanged(self, qapp: QApplication) -> None:
        """Regression: the view-to-model sync used to raise ValueError out of a Qt slot."""
        parameter = _uuid()
        view_controller = UUIDLineEditParameterViewController(parameter)
        original = parameter.get_value()

        view_controller._widget.setText('7c9e6679-7425-40de')
        view_controller._widget.editingFinished.emit()

        assert parameter.get_value() == original

    def test_round_trip(self, qapp: QApplication) -> None:
        parameter = _uuid()
        view_controller = UUIDLineEditParameterViewController(parameter)
        assert view_controller._widget.text() == '123e4567-e89b-12d3-a456-426614174000'

        parameter.set_value(UUID('7c9e6679-7425-40de-944b-e07fc1f90ae7'))
        assert view_controller._widget.text() == '7c9e6679-7425-40de-944b-e07fc1f90ae7'

        view_controller._widget.setText('123e4567-e89b-12d3-a456-426614174000')
        view_controller._widget.editingFinished.emit()
        assert parameter.get_value() == UUID('123e4567-e89b-12d3-a456-426614174000')


class TestComplexSequenceTable:
    """A coefficient list edited as amplitude and phase in radians, one row per value."""

    def _model(
        self, values: list[complex]
    ) -> tuple[ComplexSequenceParameter, ComplexSequenceTableModel]:
        parameter = ComplexSequenceParameter(values, None)
        return parameter, ComplexSequenceTableModel(parameter)

    def test_rows_show_amplitude_and_phase_in_radians(self, qapp: QApplication) -> None:
        _, model = self._model([2j])

        assert model.data(model.index(0, 0)) == '2'
        assert model.data(model.index(0, 1)) == f'{0.5 * PI:.6g}'
        assert model.headerData(1, Qt.Orientation.Horizontal) == 'Phase [rad]'
        assert model.headerData(0, Qt.Orientation.Vertical) == '0'

    def test_an_amplitude_edit_keeps_the_phase(self, qapp: QApplication) -> None:
        parameter, model = self._model([2j])

        assert model.setData(model.index(0, 0), '3')

        assert parameter[0] == pytest.approx(3j)

    def test_a_phase_edit_in_radians_keeps_the_amplitude(self, qapp: QApplication) -> None:
        parameter, model = self._model([2 + 0j])

        assert model.setData(model.index(0, 1), repr(PI))

        assert parameter[0] == pytest.approx(-2 + 0j)

    def test_a_zero_takes_an_amplitude_without_becoming_nan(self, qapp: QApplication) -> None:
        parameter, model = self._model([0j])

        assert model.setData(model.index(0, 0), '1.5')

        assert parameter[0] == pytest.approx(1.5 + 0j)

    def test_a_value_that_is_not_a_finite_number_is_refused(self, qapp: QApplication) -> None:
        parameter, model = self._model([1 + 0j])

        assert not model.setData(model.index(0, 0), 'abc')
        assert not model.setData(model.index(0, 1), 'nan')
        assert parameter.get_value() == [1 + 0j]

    def test_a_new_row_is_zero_and_the_last_row_stays(self, qapp: QApplication) -> None:
        parameter, model = self._model([1 + 0j])

        model.append_row()
        assert parameter.get_value() == [1 + 0j, 0j]

        model.remove_last_row()
        model.remove_last_row()
        assert parameter.get_value() == [1 + 0j]

    def test_the_remove_button_is_disabled_at_one_row(self, qapp: QApplication) -> None:
        parameter = ComplexSequenceParameter([1 + 0j], None)
        view_controller = ComplexSequenceParameterViewController(parameter)

        assert not view_controller._remove_button.isEnabled()

        parameter.set_value([1 + 0j, 0.5j])
        assert view_controller._remove_button.isEnabled()

    def test_the_dispatcher_picks_the_table(self, qapp: QApplication) -> None:
        parameter = ComplexSequenceParameter([1 + 0j], None)

        assert isinstance(
            create_parameter_view_controller(parameter), ComplexSequenceParameterViewController
        )
