"""Reader for APS 2-ID scans written as one areaDetector HDF5 per scan line.

The Bionanoprobe, the 2-ID-E XFM microprobe and the 2-ID-D microprobe's per-line fly scans
each write a scan as a series of files, one per line, whose last digit field counts the
lines. The positions are in the scan's EPICS MDA file, which names every point by its line
and its place on the line, so patterns are numbered the same way: line-major,
``line * RASTER_LINE_INDEX_STRIDE + column``. A short line, a missing line or a positioner
driven over more points than the detector recorded then costs only its own points.

Which members belong to the scan is decided in three steps:

1. A member recording ``/entry/instrument/meta/scan/line_num`` that disagrees with its
   counter is skipped. One-frame files the detector writes between lines record line 0, and
   the files of the next scan, written under this scan's name when the detector was not
   renamed, restart at line 0.
2. With the scan's MDA found beside the series, members past its last row are skipped,
   since they are the next scan's lines and can be longer than this scan's.
3. The longest remaining member is a full line, and shorter members are skipped, as the
   beamline's own preprocessing does: which frames a short line lost is not recorded.

Bionanoprobe scans from 2019 to 2021 filled a missing line by copying a neighbouring file
(``miss_lines_log.txt``, originals kept as ``*.h5_ori``). Such a copy is read as the line
it is named for, whose positions it was not measured at.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import logging
import re
from typing import Final

import h5py
import numpy

from ptychodus.api.geometry import ImageExtent, PixelGeometry
from ptychodus.api.diffraction import (
    DiffractionArray,
    DiffractionDataset,
    DiffractionDatasetLayoutNode,
    DiffractionFileReader,
    DiffractionMetadata,
    DiffractionPatternDType,
    SimpleDiffractionDataset,
)
from ptychodus.api.plugins import PluginRegistry

from .h5_diffraction_file import H5DiffractionPatternArray, warn_on_dropped_frames
from ptychodus.api.probe_positions import RASTER_LINE_INDEX_STRIDE

from .mda.mda_position_file import MDAFile

logger = logging.getLogger(__name__)

# Splits a series member's stem into its fixed prefix and its frame counter. The
# counter is the last digit run, which `tail` enforces by admitting no digits of its
# own. Identifying it by length instead would break on these instruments: 2-ID-E
# writes `fly054_data_001.h5`, whose scan and frame fields are both three digits, and
# `max(..., key=len)` resolves that tie toward the scan number -- globbing one frame
# from each of hundreds of unrelated scans. The extension is excluded from the match
# because it has digits of its own: ".h5" would otherwise supply the last digit run.
_SERIES_STEM: Final = re.compile(r'(?P<prefix>.*?)(?P<frame>\d+)(?P<tail>\D*)')


def find_scan_mda(directory: Path, names: Sequence[str]) -> Path | None:
    """The first of `names` found beside `directory`, in its parent, or in an ``mda`` there.

    Scan directories nest one level or two below the experiment, whose ``mda`` directory
    holds the scan records, so the experiment's and its parent's are both searched.
    """
    for name in names:
        for candidate in (
            directory / name,
            directory.parent / name,
            directory.parent / 'mda' / name,
            directory.parent.parent / 'mda' / name,
        ):
            if candidate.is_file():
                return candidate

    return None


@dataclass(frozen=True)
class _Member:
    counter: int
    line: int
    file_path: Path
    num_patterns: int
    extent: ImageExtent
    dtype: numpy.dtype


class APS2IDDiffractionFileReader(DiffractionFileReader):
    """Reader for a scan written as one areaDetector HDF5 per scan line.

    A member's line is its counter less `line_counter_base`, or less the value
    `line_counter_base_by_prefix` gives the first prefix the series name starts with; one
    instrument numbered its lines from 1 and later from 0. `mda_name_templates` name the
    scan's MDA file from the series' scan number, the last digit run ahead of the counter,
    as in ``'2xfm_{scan:04d}.mda'``; with none, or none found, every member is a candidate
    line. See the module docstring for how members are chosen.
    """

    # These files carry no detector metadata, so the pitch of the Eiger detectors on
    # these instruments stands in for it. Override it from the metadata page when a
    # different detector is in use.
    DETECTOR_PIXEL_SIZE_M: Final[float] = 75e-6

    def __init__(
        self,
        *,
        description: str,
        line_counter_base: int = 1,
        line_counter_base_by_prefix: Mapping[str, int] | None = None,
        mda_name_templates: Sequence[str] = (),
    ) -> None:
        self._description = description
        self._line_counter_base = line_counter_base
        self._line_counter_base_by_prefix = dict(line_counter_base_by_prefix or {})
        self._mda_name_templates = tuple(mda_name_templates)

    def get_file_description(self) -> str:
        return self._description

    def get_file_extensions(self) -> set[str]:
        return {'.h5', '.hdf5'}

    def _get_file_series(self, file_path: Path) -> tuple[Mapping[int, Path], str, str]:
        """Collect the members of one scan, keyed by counter; return them, a pattern and the prefix.

        Every digit field ahead of the counter -- the scan number here -- is pinned to
        its literal value from *file_path*, so siblings from other scans cannot match.
        """
        member = _SERIES_STEM.fullmatch(file_path.stem)

        if member is None:
            raise ValueError(f'File name "{file_path.name}" carries no frame number.')

        prefix = member['prefix']
        tail = member['tail'] + file_path.suffix
        width = len(member['frame'])
        file_pattern = f'{prefix}(\\d{{{width}}}){tail}'
        series_regex = re.compile(f'{re.escape(prefix)}(?P<frame>\\d{{{width}}}){re.escape(tail)}')
        file_path_dict: dict[int, Path] = dict()

        for fp in file_path.parent.iterdir():
            z = series_regex.fullmatch(fp.name)

            if z:
                file_path_dict[int(z['frame'])] = fp

        return file_path_dict, file_pattern, prefix

    def _get_line_counter_base(self, prefix: str) -> int:
        for series_prefix, base in self._line_counter_base_by_prefix.items():
            if prefix.startswith(series_prefix):
                return base

        return self._line_counter_base

    def _count_mda_rows(self, directory: Path, prefix: str) -> int | None:
        """The number of rows the scan's MDA recorded, or None when it is not found."""
        scan_digits = re.findall(r'\d+', prefix)

        if not self._mda_name_templates or not scan_digits:
            return None

        scan = int(scan_digits[-1])
        names = [template.format(scan=scan) for template in self._mda_name_templates]
        mda_path = find_scan_mda(directory, names)

        if mda_path is None:
            logger.warning(
                'No %s beside "%s"; members past the last scan row cannot be told apart.',
                ' or '.join(names),
                directory,
            )
            return None

        return len(MDAFile.read(mda_path).scan.lower_scans)

    def read(self, file_path: Path) -> DiffractionDataset:
        file_path_mapping, file_pattern, prefix = self._get_file_series(file_path)
        data_path = '/entry/data/data'
        base = self._get_line_counter_base(prefix)
        stride = RASTER_LINE_INDEX_STRIDE

        # The line is read off the member's own counter rather than off its place in the
        # series, so a member that is absent or unreadable leaves a hole instead of pulling
        # every later line one place earlier.
        if min(file_path_mapping, default=base) < base:
            raise ValueError(
                f'Series "{file_pattern}" is numbered from {min(file_path_mapping)}; its'
                f' lines are counted from {base}.'
            )

        num_rows = self._count_mda_rows(file_path.parent, prefix)
        members: list[_Member] = []
        num_unreadable = 0
        mislabeled: list[int] = []
        past_last_row: list[int] = []

        for counter, fp in sorted(file_path_mapping.items()):
            line = counter - base

            try:
                h5_file = h5py.File(fp, 'r')
            except OSError as exc:
                # An interrupted acquisition leaves a zero-length or half-written member.
                # The rest of the series is still a scan, and the lines it does hold keep
                # their own numbers, so the hole costs only its own patterns.
                logger.warning('Skipping unreadable "%s": %s', fp, exc)
                num_unreadable += 1
                continue

            with h5_file:
                h5data = h5_file[data_path]

                if not isinstance(h5data, h5py.Dataset):
                    raise ValueError(f'Expected dataset at "{fp}:{data_path}".')

                h5_line_num = h5_file.get('/entry/instrument/meta/scan/line_num')

                if isinstance(h5_line_num, h5py.Dataset) and h5_line_num.size > 0:
                    if float(numpy.nanmedian(h5_line_num[()])) != line:
                        mislabeled.append(counter)
                        continue

                if num_rows is not None and line >= num_rows:
                    past_last_row.append(counter)
                    continue

                num_patterns, detector_height, detector_width = h5data.shape
                warn_on_dropped_frames(h5_file, fp)
                members.append(
                    _Member(
                        counter,
                        line,
                        fp,
                        num_patterns,
                        ImageExtent(detector_width, detector_height),
                        h5data.dtype,
                    )
                )

        if mislabeled:
            logger.warning(
                'Skipped %d members of "%s" whose recorded line_num disagrees with their'
                " counter (counters %s): stray one-frame files or the next scan's lines.",
                len(mislabeled),
                file_pattern,
                mislabeled,
            )

        if past_last_row:
            logger.warning(
                'Skipped %d members of "%s" past the %d rows the scan recorded (counters %s):'
                " the next scan's lines.",
                len(past_last_row),
                file_pattern,
                num_rows,
                past_last_row,
            )

        full_line = max((member.num_patterns for member in members), default=0)
        short = [member for member in members if member.num_patterns < full_line]

        if short:
            logger.warning(
                'Skipped %d lines of "%s" holding fewer than the %d frames of a full line'
                ' (counters %s): which frames they lost is not recorded.',
                len(short),
                file_pattern,
                full_line,
                [member.counter for member in short],
            )
            members = [member for member in members if member.num_patterns == full_line]

        if not members:
            raise ValueError(
                f'No readable diffraction files matched "{file_pattern}"'
                f' ({num_unreadable} were unreadable).'
            )

        if num_unreadable > 0:
            logger.warning(
                'Read %d of %d members of "%s"; %d were unreadable.',
                len(members),
                len(file_path_mapping),
                file_pattern,
                num_unreadable,
            )

        detector_extent = members[0].extent
        # Widening rather than trusting the first member: these series mix widths -- a
        # one-frame opening line can be uint32 where the rest are uint16 -- and a buffer
        # sized from a narrower first member truncates on assignment.
        pattern_dtype: DiffractionPatternDType = members[0].dtype

        for member in members:
            if member.extent != detector_extent:
                raise ValueError(
                    f'"{member.file_path}" is {member.extent.width_px}x{member.extent.height_px},'
                    f' but the series is {detector_extent.width_px}x{detector_extent.height_px}.'
                )

            if member.num_patterns >= stride:
                raise ValueError(
                    f'"{member.file_path}" holds {member.num_patterns} patterns, which reaches'
                    f' the line-major index stride of {stride}; its numbering would collide'
                    ' with the next line.'
                )

            pattern_dtype = numpy.promote_types(pattern_dtype, member.dtype)

        contents_tree = DiffractionDatasetLayoutNode.create_root()
        array_list: list[DiffractionArray] = list()

        for member in members:
            indexes = numpy.arange(member.num_patterns) + member.line * stride
            array = H5DiffractionPatternArray(
                member.file_path.stem, indexes, member.file_path, data_path
            )
            contents_tree.add_child(array.get_label(), 'HDF5', str(member.counter))
            array_list.append(array)

        metadata = DiffractionMetadata(
            num_patterns_per_array=[member.num_patterns for member in members],
            pattern_dtype=pattern_dtype,
            detector_extent=detector_extent,
            detector_pixel_geometry=PixelGeometry(
                width_m=self.DETECTOR_PIXEL_SIZE_M,
                height_m=self.DETECTOR_PIXEL_SIZE_M,
            ),
            file_path=file_path.parent / file_pattern,
        )
        return SimpleDiffractionDataset(metadata, contents_tree, array_list)


def register_plugins(registry: PluginRegistry) -> None:
    registry.diffraction_file_readers.register_plugin(
        APS2IDDiffractionFileReader(
            description='APS 2-ID-E Microprobe Files',
            mda_name_templates=('2xfm_{scan:04d}.mda',),
        ),
        simple_name='APS_2IDE',
    )
    # The Bionanoprobe numbered its line files from 1 until 2021 (scanNNN_NNN.h5) and from 0
    # since (bnp_flyNNNN_NNNNNN.h5, bnp_NNNN_NNNNNN.h5).
    registry.diffraction_file_readers.register_plugin(
        APS2IDDiffractionFileReader(
            description='APS 2-ID-D Bionanoprobe Files',
            line_counter_base=1,
            line_counter_base_by_prefix={'bnp_': 0},
            mda_name_templates=('bnp_fly{scan:04d}.mda', 'bnp_{scan:04d}.mda'),
        ),
        simple_name='APS_BNP',
    )
