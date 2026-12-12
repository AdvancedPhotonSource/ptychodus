"""Tests for the APS 2-ID-D microprobe readers, which choose among its layouts.

Fixtures are synthetic and hold only what each layout's reader opens; the layouts
themselves are covered by tests/test_velociprobe_readers.py, tests/test_mda_position_file.py
and tests/test_diffraction_file_series.py.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy
import pytest

from ptychodus.api.plugins import PluginRegistry
from ptychodus.api.probe_positions import ProbePositionParseError
from ptychodus.plugins.aps02id_microprobe import (
    APS2IDDDiffractionFileReader,
    APS2IDDPositionFileReader,
)
from ptychodus.plugins.aps33id_velociprobe.aps33id_velociprobe_diffraction_file import (
    VelociprobeDiffractionFileReader,
)
from ptychodus.plugins.mda.mda_position_file import RASTER_LINE_INDEX_STRIDE

from mda_file_fixtures import write_spectrum_raster_mda
from test_velociprobe_readers import write_encoder_file, write_master

_UM = 1e-6


def _readers() -> tuple[APS2IDDDiffractionFileReader, APS2IDDPositionFileReader]:
    master_reader = VelociprobeDiffractionFileReader()
    return APS2IDDDiffractionFileReader(master_reader), APS2IDDPositionFileReader(master_reader)


def test_a_master_or_one_of_its_data_files_reads_the_master(tmp_path: Path) -> None:
    master = write_master(tmp_path, written=[True, True], stem='scan089')
    diffraction_reader, _ = _readers()

    for path in (master, tmp_path / 'scan089_data_000002.h5'):
        dataset = diffraction_reader.read(path)

        assert sum(dataset.get_metadata().num_patterns_per_array) == 6


def test_a_per_line_series_is_numbered_line_major(tmp_path: Path) -> None:
    for line in (1, 2):
        with h5py.File(tmp_path / f'scan206_{line:06d}.h5', 'w') as h5_file:
            h5_file['/entry/data/data'] = numpy.zeros((2, 4, 5), dtype=numpy.uint16)

    diffraction_reader, _ = _readers()
    dataset = diffraction_reader.read(tmp_path / 'scan206_000001.h5')
    indexes = [int(i) for array in dataset for i in array.get_indexes()]

    assert indexes == [0, 1, RASTER_LINE_INDEX_STRIDE, RASTER_LINE_INDEX_STRIDE + 1]


def test_an_encoder_file_is_read_by_the_velociprobe_reader(tmp_path: Path) -> None:
    path = write_encoder_file(tmp_path / 'fly010_0.txt', interferometer_y=0)
    _, position_reader = _readers()

    positions = position_reader.read(path)

    assert sorted(set(positions.get_indexes().tolist())) == [1, 2]
    assert positions.get_i0() is None


def test_a_step_scan_mda_carries_the_ion_chamber_count(tmp_path: Path) -> None:
    mda = write_spectrum_raster_mda(
        tmp_path / '2idd_0089.mda',
        ys=[10.0, 20.0],
        xs_per_row=[[1.0, 2.0]] * 2,
        channel_names=['2idd:scaler1_cts1.C'],
        channels_per_row=[[[40.0, 41.0]], [[42.0, 43.0]]],
    )
    _, position_reader = _readers()

    positions = position_reader.read(mda)

    assert [point.index for point in positions] == [0, 1, 2, 3]
    assert positions[2].y_m == pytest.approx(20.0 * _UM)
    i0 = positions.get_i0()
    assert i0 is not None
    assert i0.tolist() == pytest.approx([40.0, 41.0, 42.0, 43.0])


def test_an_unknown_suffix_names_both_layouts(tmp_path: Path) -> None:
    _, position_reader = _readers()

    with pytest.raises(ProbePositionParseError, match='MDA file .* position-encoder'):
        position_reader.read(tmp_path / 'fly010_pos.csv')


def test_one_reader_registers_per_kind_of_data() -> None:
    registry = PluginRegistry.load_plugins()

    assert isinstance(
        registry.diffraction_file_readers.get_strategy_by_name('APS_2IDD'),
        APS2IDDDiffractionFileReader,
    )
    assert isinstance(
        registry.probe_position_file_readers.get_strategy_by_name('APS_2IDD'),
        APS2IDDPositionFileReader,
    )
