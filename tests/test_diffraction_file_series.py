"""Tests for how the diffraction readers identify the members of one scan's series.

Fixtures are synthetic: they reproduce the file-naming conventions observed at each
instrument rather than any one acquisition. The naming is the point -- every reader here
globs siblings out of a directory, and picking the wrong digit field silently assembles
frames from unrelated scans instead of failing.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import h5py
import numpy
import pytest
import tifffile

from ptychodus.api.diffraction import CropRegion
from ptychodus.plugins.aps02id_diffraction_file import APS2IDDiffractionFileReader
from ptychodus.plugins.mda.mda_position_file import RASTER_LINE_INDEX_STRIDE
from ptychodus.plugins import aps02id_diffraction_file
from ptychodus.plugins.aps12id.raw import APS12IDDiffractionFileReader
from ptychodus.plugins.aps19id_isn_diffraction_file import ISNDiffractionFileReader
from ptychodus.plugins.h5_diffraction_file import H5DiffractionFileReader
from ptychodus.plugins.tiff_diffraction_file import TiffDiffractionFileReader

from mda_file_fixtures import write_nested_mda

_DETECTOR_H = 4
_DETECTOR_W = 6
_DATA_PATH = '/entry/data/data'


# The description only supplies the name a registration would show in a file dialog.
# These tests exercise how a reader finds the members of a series, so it is a stub.
_TEST_DESCRIPTION = 'Test Files'


def _aps2id_reader(
    *,
    line_counter_base: int = 1,
    line_counter_base_by_prefix: Mapping[str, int] | None = None,
    mda_name_templates: Sequence[str] = (),
) -> APS2IDDiffractionFileReader:
    return APS2IDDiffractionFileReader(
        description=_TEST_DESCRIPTION,
        line_counter_base=line_counter_base,
        line_counter_base_by_prefix=line_counter_base_by_prefix,
        mda_name_templates=mda_name_templates,
    )


def _tiff_reader() -> TiffDiffractionFileReader:
    return TiffDiffractionFileReader(_TEST_DESCRIPTION)


def _h5_reader(
    *, data_path: str, detector_pixel_size_m: float | None = None
) -> H5DiffractionFileReader:
    return H5DiffractionFileReader(data_path, detector_pixel_size_m, description=_TEST_DESCRIPTION)


def _write_h5(path: Path, num_frames: int, *, data_path: str = _DATA_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    shape = (num_frames, _DETECTOR_H, _DETECTOR_W)
    data = numpy.arange(numpy.prod(shape), dtype=numpy.uint32).reshape(shape)

    with h5py.File(path, 'w') as h5_file:
        h5_file.create_dataset(data_path, data=data)

    return path


def _totals(reader, path: Path) -> tuple[int, list[int], list[str]]:
    dataset = reader.read(path)
    counts = list(dataset.get_metadata().num_patterns_per_array)
    labels = [array.get_label() for array in dataset]
    return len(counts), counts, labels


def test_2id_series_is_scoped_to_one_scan(tmp_path: Path) -> None:
    """2-ID-E names the scan and the frame with the same width, so length cannot choose.

    `fly054_data_001.h5` has two three-digit fields. Selecting the longest digit run ties
    and resolves toward the scan number, which globs frame 1 of every scan in the
    directory -- the defect this pins.
    """
    for scan in (53, 54, 55):
        for frame in (1, 2, 3):
            _write_h5(tmp_path / f'fly{scan:03d}_data_{frame:03d}.h5', 2)

    num_arrays, counts, labels = _totals(_aps2id_reader(), tmp_path / 'fly054_data_001.h5')

    assert num_arrays == 3
    assert counts == [2, 2, 2]
    assert labels == ['fly054_data_001', 'fly054_data_002', 'fly054_data_003']


def test_2id_series_handles_a_six_digit_frame_field(tmp_path: Path) -> None:
    """The Bionanoprobe's frame field is wider than its scan field, and must still win."""
    for scan in (674, 675):
        for frame in range(3):
            _write_h5(tmp_path / f'bnp_fly{scan:04d}_{frame:06d}.h5', 2)

    reader = _aps2id_reader(line_counter_base=0)
    num_arrays, _, labels = _totals(reader, tmp_path / 'bnp_fly0675_000000.h5')

    assert num_arrays == 3
    assert all(label.startswith('bnp_fly0675_') for label in labels)


def test_2id_reader_drops_lines_shorter_than_a_full_line(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Which frames a short line lost is not recorded, so its patterns cannot be placed.

    A one-frame file the detector writes between lines is the shortest of them.
    """
    for frame, num_frames in enumerate((5, 1, 5, 3), start=1):
        _write_h5(tmp_path / f'fly054_data_{frame:03d}.h5', num_frames)

    with caplog.at_level('WARNING'):
        dataset = _aps2id_reader().read(tmp_path / 'fly054_data_001.h5')

    assert list(dataset.get_metadata().num_patterns_per_array) == [5, 5]
    assert [array.get_label() for array in dataset] == ['fly054_data_001', 'fly054_data_003']
    assert 'counters [2, 4]' in caplog.text


def test_2id_reader_supplies_the_eiger_pitch(tmp_path: Path) -> None:
    _write_h5(tmp_path / 'fly054_data_001.h5', 2)
    metadata = _aps2id_reader().read(tmp_path / 'fly054_data_001.h5').get_metadata()

    assert metadata.detector_pixel_geometry is not None
    assert metadata.detector_pixel_geometry.width_m == pytest.approx(75e-6)


def test_isn_series_is_scoped_to_one_scan(tmp_path: Path) -> None:
    """The older ISN naming puts a four-digit scan ahead of a three-digit frame."""
    for scan in (179, 180):
        for frame in (0, 1, 2):
            _write_h5(tmp_path / f'19ide_{scan:04d}_{frame:03d}.h5', 2)

    num_arrays, _, labels = _totals(ISNDiffractionFileReader(), tmp_path / '19ide_0179_000.h5')

    assert num_arrays == 3
    assert all(label.startswith('19ide_0179_') for label in labels)


def test_isn_reader_supplies_a_detector_pitch(tmp_path: Path) -> None:
    """ISN files record no geometry, and a dataset with no pitch cannot build a probe."""
    _write_h5(tmp_path / '19ide_0179_000.h5', 2)
    metadata = ISNDiffractionFileReader().read(tmp_path / '19ide_0179_000.h5').get_metadata()

    assert metadata.detector_pixel_geometry is not None
    assert metadata.detector_pixel_geometry.width_m == pytest.approx(75e-6)


def test_12id_single_frame_files_assemble(tmp_path: Path) -> None:
    """A one-frame-per-file layout stores a 2-D dataset, but an array must yield a stack.

    Returned bare, the pattern fails the 3-D check in AssembledDiffractionData and the
    array is dropped with only a warning -- every array, so the scan assembles to
    nothing. Cropping is worse: the region slice indexes an axis that is not there.
    """
    shape = (_DETECTOR_H, _DETECTOR_W)
    h5py.File(tmp_path / 'sample_0007_master.h5', 'w').close()

    for point in (1, 2):
        path = tmp_path / f'sample_0007_{point:05d}.h5'
        with h5py.File(path, 'w') as h5_file:
            h5_file.create_dataset(_DATA_PATH, data=numpy.ones(shape, dtype=numpy.uint32))

    dataset = APS12IDDiffractionFileReader().read(tmp_path / 'sample_0007_master.h5')

    for array in dataset:
        patterns = array.get_patterns()
        assert patterns.shape == (1, _DETECTOR_H, _DETECTOR_W)

    cropped = dataset[0].get_patterns(read_region=CropRegion(x_range=(1, 3), y_range=(1, 3)))
    assert cropped.shape == (1, 2, 2)


def test_tiff_series_is_scoped_and_counts_its_own_pages(tmp_path: Path) -> None:
    """The TIFF reader shares both defects: the naming tie and the assumed page count."""
    for scan in (54, 55):
        for frame, num_pages in enumerate((3, 1, 2), start=1):
            data = numpy.zeros((num_pages, _DETECTOR_H, _DETECTOR_W), dtype=numpy.uint16)
            # minisblack keeps each frame a separate page; the default would store a
            # three-frame stack as one RGB page with three component planes.
            tifffile.imwrite(
                tmp_path / f'fly{scan:03d}_data_{frame:03d}.tif', data, photometric='minisblack'
            )

    dataset = _tiff_reader().read(tmp_path / 'fly054_data_001.tif')
    labels = [array.get_label() for array in dataset]

    assert labels == ['fly054_data_001', 'fly054_data_002', 'fly054_data_003']
    assert list(dataset.get_metadata().num_patterns_per_array) == [3, 1, 2]

    # Each array carries one index per page it actually holds; a lone index on a stacked
    # file would not match what get_patterns returns.
    indexes = numpy.concatenate([array.get_indexes() for array in dataset])
    assert indexes.tolist() == list(range(6))


def test_tiff_series_spans_an_unpadded_counter_rollover(tmp_path: Path) -> None:
    """areaDetector pads the counter to three digits and then lets it grow.

    A scan past 999 frames therefore holds both `_999` and `_1000`. Requiring the counter
    width of the member that was opened splits that series in two, and the reader loads
    whichever half it was pointed at without saying it dropped the other -- 999 frames of
    1005, silently paired against 1005 positions.
    """
    data = numpy.zeros((_DETECTOR_H, _DETECTOR_W), dtype=numpy.uint16)

    for scan in (15, 16):
        for frame in range(1, 1006):
            tifffile.imwrite(
                tmp_path / f'Star_scan{scan}_9p5keV_{frame:03d}.tif', data, photometric='minisblack'
            )

    reader = _tiff_reader()

    # The entry point must not matter: three- and four-digit members name one series.
    for member in ('Star_scan15_9p5keV_001.tif', 'Star_scan15_9p5keV_1005.tif'):
        dataset = reader.read(tmp_path / member)
        labels = [array.get_label() for array in dataset]

        assert len(labels) == 1005
        assert labels[0] == 'Star_scan15_9p5keV_001'
        assert labels[-1] == 'Star_scan15_9p5keV_1005'

        # Frames sort numerically, not lexicographically: 1000 follows 999, not 001.
        assert labels[998:1001] == [
            'Star_scan15_9p5keV_999',
            'Star_scan15_9p5keV_1000',
            'Star_scan15_9p5keV_1001',
        ]

        # Widening the counter must not widen the scope; scan 16 stays out.
        assert not any('scan16' in label for label in labels)


def test_h5_reader_supplies_a_pitch_only_when_given_one(tmp_path: Path) -> None:
    """The fold_slice registration passes a pitch; the bare reader still reports none."""
    path = _write_h5(tmp_path / 'data_roi0_Ndp4_dp.hdf5', 3, data_path='/dp')

    without = _h5_reader(data_path='/dp').read(path).get_metadata()
    assert without.detector_pixel_geometry is None

    with_pitch = _h5_reader(data_path='/dp', detector_pixel_size_m=75e-6).read(path).get_metadata()
    assert with_pitch.detector_pixel_geometry is not None
    assert with_pitch.detector_pixel_geometry.height_m == pytest.approx(75e-6)


# --- 2-ID line-major numbering
#
# The pairing these produce, against a real MDA raster, is covered in
# tests/test_mda_position_file.py; these pin what the diffraction side contributes.


def _indexes(reader, path: Path) -> list[int]:
    return [int(i) for array in reader.read(path) for i in array.get_indexes()]


def test_2id_reader_numbers_line_major(tmp_path: Path) -> None:
    """A pattern is named by its line and column, so the line comes off the file counter."""
    for frame in (1, 2, 3):
        _write_h5(tmp_path / f'fly007_data_{frame:03d}.h5', 2)

    reader = _aps2id_reader()

    assert _indexes(reader, tmp_path / 'fly007_data_001.h5') == [
        0,
        1,
        RASTER_LINE_INDEX_STRIDE,
        RASTER_LINE_INDEX_STRIDE + 1,
        2 * RASTER_LINE_INDEX_STRIDE,
        2 * RASTER_LINE_INDEX_STRIDE + 1,
    ]


def test_2id_reader_counts_lines_from_the_base_its_series_prefix_selects(tmp_path: Path) -> None:
    """The Bionanoprobe counted its line files from 1 until 2021 and from 0 since."""
    for frame in (0, 1):
        _write_h5(tmp_path / f'bnp_fly0007_{frame:06d}.h5', 2)

    for frame in (1, 2):
        _write_h5(tmp_path / f'scan007_{frame:03d}.h5', 2)

    reader = _aps2id_reader(line_counter_base=1, line_counter_base_by_prefix={'bnp_': 0})
    expected = [0, 1, RASTER_LINE_INDEX_STRIDE, RASTER_LINE_INDEX_STRIDE + 1]

    assert _indexes(reader, tmp_path / 'bnp_fly0007_000000.h5') == expected
    assert _indexes(reader, tmp_path / 'scan007_001.h5') == expected


def test_2id_reader_keeps_line_numbers_across_a_missing_member(tmp_path: Path) -> None:
    """Reading the line off the counter is what keeps a hole from shifting later lines."""
    for frame in (1, 3):
        _write_h5(tmp_path / f'fly007_data_{frame:03d}.h5', 2)

    reader = _aps2id_reader()

    assert _indexes(reader, tmp_path / 'fly007_data_001.h5') == [
        0,
        1,
        2 * RASTER_LINE_INDEX_STRIDE,
        2 * RASTER_LINE_INDEX_STRIDE + 1,
    ]


def test_2id_reader_rejects_a_line_that_reaches_the_stride(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A longer line would run into the next line's numbers, so it is refused."""
    monkeypatch.setattr(aps02id_diffraction_file, 'RASTER_LINE_INDEX_STRIDE', 3)
    _write_h5(tmp_path / 'fly007_data_001.h5', 4)

    with pytest.raises(ValueError, match='reaches the line-major'):
        _aps2id_reader().read(tmp_path / 'fly007_data_001.h5')


def test_2id_reader_rejects_a_counter_below_its_base(tmp_path: Path) -> None:
    """A counter below the base would make the first line negative."""
    for frame in (0, 1):
        _write_h5(tmp_path / f'fly007_data_{frame:03d}.h5', 2)

    with pytest.raises(ValueError, match='counted from 1'):
        _aps2id_reader().read(tmp_path / 'fly007_data_000.h5')


def test_2id_reader_skips_a_member_whose_line_num_disagrees(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The next scan's files, written under this scan's name, restart their line_num at 0."""
    for frame in range(4):
        path = _write_h5(tmp_path / f'bnp_fly0005_{frame:06d}.h5', 3)

        with h5py.File(path, 'a') as h5_file:
            line_num = frame if frame < 2 else frame - 2
            h5_file['/entry/instrument/meta/scan/line_num'] = numpy.full(3, line_num)

    reader = _aps2id_reader(line_counter_base=0)

    with caplog.at_level('WARNING'):
        indexes = _indexes(reader, tmp_path / 'bnp_fly0005_000000.h5')

    assert indexes == [
        0,
        1,
        2,
        RASTER_LINE_INDEX_STRIDE,
        RASTER_LINE_INDEX_STRIDE + 1,
        RASTER_LINE_INDEX_STRIDE + 2,
    ]
    assert 'counters [2, 3]' in caplog.text


def test_2id_reader_skips_members_past_the_rows_of_the_scans_mda(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The next scan's lines can be longer, so they must not set the full line."""
    (tmp_path / 'mda').mkdir()
    write_nested_mda(
        tmp_path / 'mda' / '2xfm_0007.mda', ys=[0.0, 1.0], xs_per_row=[[0.0, 1.0], [0.0, 1.0]]
    )

    for frame, num_frames in ((1, 2), (2, 2), (3, 5), (4, 5)):
        _write_h5(tmp_path / 'ptycho' / f'fly007_data_{frame:03d}.h5', num_frames)

    reader = _aps2id_reader(mda_name_templates=('2xfm_{scan:04d}.mda',))

    with caplog.at_level('WARNING'):
        dataset = reader.read(tmp_path / 'ptycho' / 'fly007_data_001.h5')

    assert list(dataset.get_metadata().num_patterns_per_array) == [2, 2]
    assert 'past the 2 rows' in caplog.text


def test_2id_reader_warns_when_the_scans_mda_is_not_found(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _write_h5(tmp_path / 'fly007_data_001.h5', 2)
    reader = _aps2id_reader(mda_name_templates=('2xfm_{scan:04d}.mda',))

    with caplog.at_level('WARNING'):
        reader.read(tmp_path / 'fly007_data_001.h5')

    assert 'No 2xfm_0007.mda' in caplog.text


def test_2id_reader_skips_an_unreadable_member(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """An interrupted acquisition leaves a zero-length member; the rest is still a scan."""
    for frame in (1, 2, 3):
        _write_h5(tmp_path / f'fly007_data_{frame:03d}.h5', 2)

    (tmp_path / 'fly007_data_002.h5').write_bytes(b'')

    reader = _aps2id_reader()

    with caplog.at_level('WARNING'):
        indexes = _indexes(reader, tmp_path / 'fly007_data_001.h5')

    # The survivors keep their own line numbers, so line two is still line two.
    assert indexes == [0, 1, 2 * RASTER_LINE_INDEX_STRIDE, 2 * RASTER_LINE_INDEX_STRIDE + 1]
    assert 'Skipping unreadable' in caplog.text


def test_2id_reader_rejects_a_series_with_nothing_readable(tmp_path: Path) -> None:
    (tmp_path / 'fly007_data_001.h5').write_bytes(b'')

    reader = _aps2id_reader()

    with pytest.raises(ValueError, match='No readable diffraction files'):
        reader.read(tmp_path / 'fly007_data_001.h5')


def test_2id_reader_widens_the_dtype_across_the_series(tmp_path: Path) -> None:
    """A narrow first member must not size a buffer the rest of the series overflows."""
    for frame, dtype in ((1, numpy.uint16), (2, numpy.uint32)):
        path = tmp_path / f'fly007_data_{frame:03d}.h5'

        with h5py.File(path, 'w') as h5_file:
            h5_file.create_dataset(
                _DATA_PATH, data=numpy.zeros((2, _DETECTOR_H, _DETECTOR_W), dtype=dtype)
            )

    metadata = _aps2id_reader().read(tmp_path / 'fly007_data_001.h5').get_metadata()

    assert metadata.pattern_dtype == numpy.dtype(numpy.uint32)


def test_2id_reader_rejects_a_member_of_a_different_size(tmp_path: Path) -> None:
    _write_h5(tmp_path / 'fly007_data_001.h5', 2)

    with h5py.File(tmp_path / 'fly007_data_002.h5', 'w') as h5_file:
        h5_file.create_dataset(_DATA_PATH, data=numpy.zeros((2, _DETECTOR_H + 1, _DETECTOR_W)))

    with pytest.raises(ValueError, match='but the series is'):
        _aps2id_reader().read(tmp_path / 'fly007_data_001.h5')


def test_2id_reader_warns_when_the_detector_dropped_frames(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A frame dropped mid-line shifts every column after it, and only the counter says so."""
    path = _write_h5(tmp_path / 'fly007_data_001.h5', 4)

    with h5py.File(path, 'a') as h5_file:
        h5_file.create_dataset(
            '/entry/instrument/NDAttributes/NDArrayUniqueId',
            data=numpy.array([10, 11, 13, 14], dtype=numpy.int32),
        )

    reader = _aps2id_reader()

    with caplog.at_level('WARNING'):
        reader.read(path)

    assert 'dropped frames' in caplog.text


def test_2id_reader_is_quiet_when_the_frame_counter_is_consecutive(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = _write_h5(tmp_path / 'fly007_data_001.h5', 4)

    with h5py.File(path, 'a') as h5_file:
        h5_file.create_dataset(
            '/entry/instrument/NDAttributes/NDArrayUniqueId',
            data=numpy.array([10, 11, 12, 13], dtype=numpy.int32),
        )

    reader = _aps2id_reader()

    with caplog.at_level('WARNING'):
        reader.read(path)

    assert caplog.text == ''
