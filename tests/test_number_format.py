"""The number notation and length-unit ladder both user interfaces render with.

The cases live in `data/number_format_cases.json` so that the web UI's TypeScript mirror
is held to the very same expectations, by the browser test of that name.
"""

from __future__ import annotations

import json
import math
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Any

import pytest

from ptychodus.api.constants import LengthUnit, format_exact

_CASES: dict[str, list[dict[str, Any]]] = json.loads(
    (Path(__file__).parent / 'data' / 'number_format_cases.json').read_text(encoding='utf-8')
)


@pytest.mark.parametrize('case', _CASES['exact'], ids=lambda case: case['value'])
def test_an_exact_value_renders_as_the_shared_case_says(case: dict[str, Any]) -> None:
    assert format_exact(Decimal(case['value'])) == case['text']


@pytest.mark.parametrize('case', _CASES['length_unit'], ids=lambda case: str(case['meters']))
def test_a_length_picks_the_unit_the_shared_case_says(case: dict[str, Any]) -> None:
    assert LengthUnit.from_meters(case['meters']).label == case['label']


@pytest.mark.parametrize(
    'x', [350.0, 0.1, 1.0 / 3.0, 1e-4, 9.99e-5, 1e-300, 123456789.125, 1e15, 1e16, -2.5e-7]
)
def test_a_float_renders_with_the_thresholds_of_its_repr(x: float) -> None:
    assert format_exact(Decimal(repr(x))) == repr(x).removesuffix('.0')


def test_no_decimal_context_rounds_the_digits() -> None:
    digits = '1234567891' * 4

    with localcontext() as context:
        context.prec = 5
        assert format_exact(Decimal(f'0.{digits}')) == f'0.{digits}'


@pytest.mark.parametrize('length_m', [math.nan, math.inf, -math.inf])
def test_a_non_finite_length_is_in_meters(length_m: float) -> None:
    assert LengthUnit.from_meters(length_m) is LengthUnit.METER


@pytest.mark.parametrize('text', ['NaN', 'Infinity', '-Infinity'])
def test_a_non_finite_value_renders_as_itself(text: str) -> None:
    assert format_exact(Decimal(text)) == text
