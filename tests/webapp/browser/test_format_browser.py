"""The web UI's number notation and length units, held to the GUI's shared cases.

`ui/src/format.ts` mirrors `ptychodus.api.constants` by hand, so both are checked against
`tests/data/number_format_cases.json`: `tests/test_number_format.py` checks the Python,
and this imports the compiled module into a served page and checks the TypeScript.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from webapp_ui_fixtures import ServedPage

pytestmark = [
    pytest.mark.browser,
    pytest.mark.filterwarnings('ignore:Session-scoped fixtures defined as instance methods'),
]

OpenUI = Callable[[], ServedPage]

_CASES: dict[str, list[dict[str, Any]]] = json.loads(
    (Path(__file__).parents[2] / 'data' / 'number_format_cases.json').read_text(encoding='utf-8')
)

# Each exact case's value is its own shortest float, so Number() reads the same number
# that Decimal() does.
_RENDER = """async (cases) => {
  const format = await import('/ui/dist/format.js');
  return {
    exact: cases.exact.map((c) => format.formatExact(Number(c.value))),
    length_unit: cases.length_unit.map((c) => format.lengthUnitFromMeters(c.meters)[1]),
  };
}"""


def test_the_web_ui_formats_as_the_shared_cases_say(open_ui: OpenUI) -> None:
    ui = open_ui()
    ui.goto()

    rendered = ui.page.evaluate(_RENDER, _CASES)

    assert rendered['exact'] == [case['text'] for case in _CASES['exact']]
    assert rendered['length_unit'] == [case['label'] for case in _CASES['length_unit']]
    ui.assert_clean()
