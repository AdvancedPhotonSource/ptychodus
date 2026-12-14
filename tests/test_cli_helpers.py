"""The argparse helpers in ``ptychodus.cli``.

They are tested here rather than through a driver because the whole point of the module is
that it works on a bare install: nothing it imports may come from an optional extra.
"""

from __future__ import annotations

from pathlib import Path
import argparse
import logging

import pytest

from ptychodus import __version__
from ptychodus.cli import (
    DirectoryType,
    add_log_level_argument,
    add_version_argument,
    crop_extent_px,
    positive_int,
)


def test_positive_int_accepts_one_and_above() -> None:
    assert positive_int('1') == 1
    assert positive_int('100') == 100


@pytest.mark.parametrize('text', ['0', '-1'])
def test_positive_int_rejects_zero_and_below(text: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        positive_int(text)


def test_positive_int_rejects_non_numeric() -> None:
    with pytest.raises(ValueError):
        positive_int('nope')


def test_crop_extent_px_accepts_auto_full_and_positive_counts() -> None:
    assert crop_extent_px('auto') == 'auto'
    assert crop_extent_px('full') == 'full'
    assert crop_extent_px('128') == 128


@pytest.mark.parametrize('text', ['0', '-1', 'nope', 'AUTO', 'Full'])
def test_crop_extent_px_rejects_anything_else(text: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        crop_extent_px(text)


def test_directory_type_accepts_a_missing_path_when_it_may_not_exist(tmp_path: Path) -> None:
    resolved = DirectoryType(must_exist=False)(str(tmp_path / 'not-yet'))
    assert resolved == tmp_path / 'not-yet'


def test_directory_type_rejects_a_missing_path_when_it_must_exist(tmp_path: Path) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        DirectoryType(must_exist=True)(str(tmp_path / 'absent'))


def test_directory_type_rejects_a_file_when_it_must_exist(tmp_path: Path) -> None:
    a_file = tmp_path / 'f.txt'
    a_file.write_text('')

    with pytest.raises(argparse.ArgumentTypeError):
        DirectoryType(must_exist=True)(str(a_file))


def test_log_level_argument_defaults_to_info() -> None:
    parser = argparse.ArgumentParser()
    add_log_level_argument(parser)
    assert parser.parse_args([]).log_level == logging.INFO
    assert parser.parse_args(['--log-level', '10']).log_level == logging.DEBUG


def test_version_argument_prints_the_command_and_version(
    capsys: pytest.CaptureFixture[str],
) -> None:
    parser = argparse.ArgumentParser(prog='ptychodus-example')
    add_version_argument(parser)

    with pytest.raises(SystemExit) as excinfo:
        parser.parse_args(['--version'])

    assert excinfo.value.code == 0
    assert capsys.readouterr().out == f'ptychodus-example {__version__}\n'


def test_module_imports_nothing_from_an_optional_extra() -> None:
    """``ptychodus-system-check`` runs on a bare install, so this module must stay light."""
    import ptychodus.cli

    source = Path(ptychodus.cli.__file__).read_text()
    for forbidden in ('ptychi', 'torch', 'PyQt5', 'ptychodus.model'):
        assert forbidden not in source
