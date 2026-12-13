"""Tests for the VelociProbe readers' handling of its 2-ID-D era.

Fixtures are synthetic Dectris NXmx masters holding only what the reader opens. The quirks
they reproduce are the ones observed in 2-ID-D masters from 2018 to 2022: data files the
master links to but that were never written, a distance in millimetres under a unit of
metres, a distance of 0, fewer frames than triggers, and an interferometer column never
measured.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy
import pytest

from ptychodus.plugins.aps33id_velociprobe.aps33id_velociprobe_diffraction_file import (
    VelociprobeDiffractionFileReader,
)
from ptychodus.plugins.aps33id_velociprobe.aps33id_velociprobe_position_file import (
    VelociprobePositionFileReader,
)

_FRAMES_PER_FILE = 3


def write_master(
    directory: Path,
    *,
    written: list[bool],
    detector_distance: float = 2.0,
    ntrigger: int = 1,
    stem: str = 'fly001',
) -> Path:
    """A master linking one data file per entry of `written`, writing those marked True."""
    directory.mkdir(parents=True, exist_ok=True)
    master = directory / f'{stem}_master.h5'

    with h5py.File(master, 'w') as h5_file:
        data = h5_file.create_group('entry/data')

        for number, is_written in enumerate(written, start=1):
            name = f'{stem}_data_{number:06d}.h5'

            if is_written:
                with h5py.File(directory / name, 'w') as data_file:
                    data_file['/entry/data/data'] = numpy.zeros(
                        (_FRAMES_PER_FILE, 4, 5), dtype=numpy.uint16
                    )

            data[f'data_{number:06d}'] = h5py.ExternalLink(name, '/entry/data/data')

        detector = h5_file.create_group('entry/instrument/detector')

        for key, value, unit in (
            ('detector_distance', detector_distance, b'm'),
            ('beam_center_x', 2.0, b'pixel'),
            ('beam_center_y', 2.0, b'pixel'),
            ('x_pixel_size', 75e-6, b'm'),
            ('y_pixel_size', 75e-6, b'm'),
        ):
            detector[key] = value
            # Dectris writes fixed-length strings, which read back as bytes.
            detector[key].attrs['units'] = numpy.bytes_(unit)

        specific = detector.create_group('detectorSpecific')
        specific['nimages'] = _FRAMES_PER_FILE * len(written)
        specific['ntrigger'] = ntrigger
        specific['photon_energy'] = 8000.0
        specific['photon_energy'].attrs['units'] = numpy.bytes_(b'eV')
        specific['x_pixels_in_detector'] = 5
        specific['y_pixels_in_detector'] = 4
        h5_file['entry/sample/goniometer/chi'] = numpy.zeros(1)
        h5_file['entry/sample/goniometer/chi'].attrs['units'] = numpy.bytes_(b'degree')

    return master


def _indexes(master: Path) -> list[int]:
    dataset = VelociprobeDiffractionFileReader().read(master)
    return [int(i) for array in dataset for i in array.get_indexes()]


def test_data_files_never_written_after_the_last_are_left_out(tmp_path: Path) -> None:
    """2-ID-D masters linked ten times the files a scan wrote."""
    master = write_master(tmp_path, written=[True, True, False, False])

    assert _indexes(master) == list(range(2 * _FRAMES_PER_FILE))


def test_a_data_file_missing_between_written_ones_keeps_later_numbers(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    master = write_master(tmp_path, written=[True, False, True])

    with caplog.at_level('WARNING'):
        indexes = _indexes(master)

    assert indexes == [0, 1, 2, 6, 7, 8]
    assert 'missing between written ones' in caplog.text


def test_a_distance_no_instrument_reaches_is_read_as_millimetres(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    master = write_master(tmp_path, written=[True], detector_distance=2335.0)

    with caplog.at_level('WARNING'):
        metadata = VelociprobeDiffractionFileReader().read(master).get_metadata()

    assert metadata.detector_distance_m == pytest.approx(2.335)
    assert 'reading it as millimetres' in caplog.text


def test_a_distance_of_zero_is_unknown(tmp_path: Path) -> None:
    master = write_master(tmp_path, written=[True], detector_distance=0.0)

    metadata = VelociprobeDiffractionFileReader().read(master).get_metadata()

    assert metadata.detector_distance_m is None


def test_fewer_frames_than_triggers_is_warned_about(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    master = write_master(tmp_path, written=[True], ntrigger=_FRAMES_PER_FILE + 2)

    with caplog.at_level('WARNING'):
        VelociprobeDiffractionFileReader().read(master)

    assert 'frames for 5 triggers' in caplog.text


def write_encoder_file(path: Path, *, interferometer_y: int) -> Path:
    """Two triggers of a position-encoder file: x, interferometer y, encoder y, trigger."""
    rows = [f'0, {100 * k}, {interferometer_y}, 0, -1, {50 * k}, 0, {k // 2 + 1}' for k in range(4)]
    path.write_text('\n'.join(rows) + '\n')
    return path


def test_trigger_k_plus_one_pairs_with_frame_k(tmp_path: Path) -> None:
    master = write_master(tmp_path, written=[True])
    path = write_encoder_file(tmp_path / 'fly001_0.txt', interferometer_y=0)
    reader = VelociprobePositionFileReader.create_position_encoder_instance(
        VelociprobeDiffractionFileReader()
    )

    positions = reader.read(path)
    indexes = positions.get_indexes()
    x_m = positions.get_coordinates_x_m()

    # Trigger 1 (encoder x 0 and 100 nm) is frame 0; trigger 2 (200 and 300 nm) is frame 1.
    assert sorted(set(indexes.tolist())) == [0, 1]
    assert numpy.mean(x_m[indexes == 1]) - numpy.mean(x_m[indexes == 0]) == pytest.approx(200e-9)
    assert _indexes(master)[:2] == [0, 1]


def test_rows_before_the_first_trigger_are_skipped(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = write_encoder_file(tmp_path / 'fly001_0.txt', interferometer_y=0)
    path.write_text('0, -100, 0, 0, -1, 0, 0, 0\n' + path.read_text())
    reader = VelociprobePositionFileReader.create_position_encoder_instance(
        VelociprobeDiffractionFileReader()
    )

    with caplog.at_level('WARNING'):
        positions = reader.read(path)

    assert sorted(set(positions.get_indexes().tolist())) == [0, 1]
    assert 'Skipped 1 rows' in caplog.text


def test_the_interferometer_reader_warns_on_a_column_never_measured(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = write_encoder_file(tmp_path / 'fly001_0.txt', interferometer_y=0)
    reader = VelociprobePositionFileReader.create_laser_interferometer_instance(
        VelociprobeDiffractionFileReader()
    )

    with caplog.at_level('WARNING'):
        reader.read(path)

    assert 'no laser-interferometer y' in caplog.text


def test_the_interferometer_reader_is_quiet_on_a_measured_column(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = write_encoder_file(tmp_path / 'fly001_0.txt', interferometer_y=7)
    reader = VelociprobePositionFileReader.create_laser_interferometer_instance(
        VelociprobeDiffractionFileReader()
    )

    with caplog.at_level('WARNING'):
        reader.read(path)

    assert 'laser-interferometer' not in caplog.text
