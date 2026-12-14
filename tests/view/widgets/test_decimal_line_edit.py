from __future__ import annotations
from decimal import Decimal

import pytest

from PyQt5.QtWidgets import QLineEdit

from ptychodus.view.widgets import DecimalLineEdit


@pytest.fixture
def line_edit(qapp) -> DecimalLineEdit:
    del qapp  # fixture presence ensures QApplication exists
    return DecimalLineEdit.create_instance(is_signed=True)


def _text(widget: DecimalLineEdit) -> str:
    child = widget.findChild(QLineEdit)
    assert child is not None
    return child.text()


def test_a_value_carrying_an_exponent_shows_positionally(line_edit: DecimalLineEdit) -> None:
    """350 um, as a length in meters divided into micrometers leaves it."""
    line_edit.set_value(Decimal('0.00035') / Decimal('1e-6'))

    assert _text(line_edit) == '350'


def test_an_extreme_value_shows_in_scientific_notation(line_edit: DecimalLineEdit) -> None:
    line_edit.set_value(Decimal('1E-12'))

    assert _text(line_edit) == '1e-12'


def test_the_shown_text_reads_back_as_the_value(line_edit: DecimalLineEdit) -> None:
    line_edit.set_value(Decimal('-2.5E+20'))
    child = line_edit.findChild(QLineEdit)
    assert child is not None
    child.editingFinished.emit()

    assert line_edit.get_value() == Decimal('-2.5E+20')


def test_unparseable_text_keeps_the_value(line_edit: DecimalLineEdit) -> None:
    """A comma-decimal locale's validator accepts "1,5", which Decimal does not."""
    line_edit.set_value(Decimal('2'))
    emissions: list[Decimal] = []
    line_edit.value_changed.connect(emissions.append)
    child = line_edit.findChild(QLineEdit)
    assert child is not None
    child.setText('1,5')
    child.editingFinished.emit()

    assert line_edit.get_value() == Decimal('2')
    assert _text(line_edit) == '2'
    assert emissions == []
