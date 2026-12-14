"""Probe position reader for Bionanoprobe scans of either era.

The instrument wrote probe positions two ways across the upgrade. Afterwards they live
in the EPICS MDA file (``mda/bnp_flyNNNN.mda``). Before it they live in the XRF map beside
the data (``*.mda.h5``), as the two axis vectors ``MAPS/x_axis`` and ``MAPS/y_axis``
spanning a rectangular grid. One reader takes either, choosing by the file's suffix.

Positions are reported as the file states them, in micrometers converted to meters and
not re-centered, in both eras, so the two agree. Both are numbered line-major,
``row * RASTER_LINE_INDEX_STRIDE + column``, as the line files' patterns are, and both carry
the upstream ion chamber as I0 where it was recorded.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final
import logging

import h5py
import numpy

from ptychodus.api.constants import LengthUnit
from ptychodus.api.plugins import PluginRegistry
from ptychodus.api.typing import RealArrayType
from ptychodus.api.probe_positions import (
    ProbePosition,
    ProbePositionFileReader,
    ProbePositionParseError,
    ProbePositionSequence,
)

from ptychodus.api.probe_positions import RASTER_LINE_INDEX_STRIDE

from .mda.mda_position_file import MDAI0Source, MDAPositionFileReader

logger = logging.getLogger(__name__)

_DESCRIPTION: Final[str] = 'APS 2-ID-D Bionanoprobe Files'


class BionanoprobeMAPSPositionFileReader(ProbePositionFileReader):
    """Reader for the ``MAPS`` axis vectors in a pre-APS-U Bionanoprobe XRF map.

    The points are numbered line-major, as the line files' patterns are, and carry MAPS's
    ``US_IC`` scaler as I0 when the map records it, a rate already normalized by the
    elapsed time. MAPS can trim its axes -- a map of an aborted scan can hold half the rows
    its MDA recorded, and a map can drop the last points of each row -- so the scan's MDA
    file is the authoritative source wherever it exists.
    """

    X_AXIS_PATH: Final[str] = 'MAPS/x_axis'
    Y_AXIS_PATH: Final[str] = 'MAPS/y_axis'
    SCALERS_PATH: Final[str] = 'MAPS/scalers'
    SCALER_NAMES_PATH: Final[str] = 'MAPS/scaler_names'

    def get_file_description(self) -> str:
        return 'APS 2-ID-D Bionanoprobe MAPS Files'

    def get_file_extensions(self) -> set[str]:
        return {'.h5', '.hdf5'}

    def _read_axis(self, h5_file: h5py.File, path: str) -> RealArrayType:
        try:
            dataset = h5_file[path]
        except KeyError:
            raise ProbePositionParseError(
                f'"{h5_file.filename}" has no "{path}"; it is not a Bionanoprobe MAPS file.'
            ) from None

        if not isinstance(dataset, h5py.Dataset):
            raise ProbePositionParseError(f'"{path}" in "{h5_file.filename}" is not a dataset.')

        axis = numpy.atleast_1d(numpy.asarray(dataset[()], dtype=float).squeeze())

        if axis.ndim != 1 or axis.size == 0:
            raise ProbePositionParseError(
                f'"{path}" in "{h5_file.filename}" is not a non-empty axis vector '
                f'(shape {axis.shape}).'
            )

        return axis

    def _read_us_ic(self, h5_file: h5py.File, shape: tuple[int, int]) -> RealArrayType | None:
        """The ``US_IC`` scaler map, matched case-insensitively, or None when not recorded."""
        h5_names = h5_file.get(self.SCALER_NAMES_PATH)
        h5_scalers = h5_file.get(self.SCALERS_PATH)

        if not isinstance(h5_names, h5py.Dataset) or not isinstance(h5_scalers, h5py.Dataset):
            return None

        names = [
            (name.decode() if isinstance(name, bytes) else str(name)).casefold()
            for name in h5_names[()]
        ]

        if 'us_ic' not in names or h5_scalers.ndim != 3 or h5_scalers.shape[1:] != shape:
            return None

        us_ic: RealArrayType = numpy.asarray(h5_scalers[names.index('us_ic')], dtype=float)
        return us_ic

    def read(self, file_path: Path) -> ProbePositionSequence:
        with h5py.File(file_path, 'r') as h5_file:
            x_axis = self._read_axis(h5_file, self.X_AXIS_PATH)
            y_axis = self._read_axis(h5_file, self.Y_AXIS_PATH)
            us_ic = self._read_us_ic(h5_file, (y_axis.size, x_axis.size))

        logger.warning(
            'Read a %d x %d position grid from the XRF map "%s". MAPS can trim its axes, so'
            " the scan's MDA file is the authoritative source where it exists.",
            y_axis.size,
            x_axis.size,
            file_path,
        )

        if us_ic is None:
            logger.info('"%s" records no US_IC scaler, so the positions carry no I0.', file_path)

        scale = LengthUnit.MICROMETER.meters_per_unit
        point_list: list[ProbePosition] = []

        # Line-major, as the line files' patterns are numbered.
        for row, y_m in enumerate(y_axis):
            for column, x_m in enumerate(x_axis):
                point_list.append(
                    ProbePosition(
                        index=row * RASTER_LINE_INDEX_STRIDE + column,
                        x_m=float(x_m) * scale,
                        y_m=float(y_m) * scale,
                        i0=None if us_ic is None else float(us_ic[row, column]),
                    )
                )

        return ProbePositionSequence(point_list)


class BionanoprobePositionFileReader(ProbePositionFileReader):
    """Reader for Bionanoprobe probe positions, from an MDA file or a pre-APS-U XRF map.

    The layout is chosen by suffix rather than by trying a parse, since the MDA reader
    checks no signature and misreads any other file.
    """

    def __init__(self) -> None:
        # I0 is the upstream ion chamber, scaler channel 6, over the elapsed time channel 1
        # counts at 50 MHz, as the MAPS configuration states: MAPS's US_IC to 1e-7 from
        # 2017-3 to 2026-3.
        self._mda_reader = MDAPositionFileReader(
            scale_to_meters=1.0e-6,
            description=_DESCRIPTION,
            line_index_stride=RASTER_LINE_INDEX_STRIDE,
            i0_sources=[MDAI0Source('21:D3:scaler1:mca6.VAL', '21:D3:scaler1:mca1.VAL', 50.0e6)],
        )
        self._maps_reader = BionanoprobeMAPSPositionFileReader()

    def get_file_description(self) -> str:
        return _DESCRIPTION

    def get_file_extensions(self) -> set[str]:
        return self._mda_reader.get_file_extensions() | self._maps_reader.get_file_extensions()

    def read(self, file_path: Path) -> ProbePositionSequence:
        suffix = file_path.suffix.casefold()

        if suffix in self._mda_reader.get_file_extensions():
            logger.debug(f'Reading "{file_path.name}" as a Bionanoprobe MDA file.')
            return self._mda_reader.read(file_path)

        if suffix in self._maps_reader.get_file_extensions():
            logger.debug(f'Reading "{file_path.name}" as a pre-APS-U Bionanoprobe XRF map.')
            return self._maps_reader.read(file_path)

        raise ProbePositionParseError(
            f'"{file_path.name}" is neither a Bionanoprobe MDA file (.mda) nor a pre-APS-U'
            ' XRF map (.mda.h5).'
        )


def register_plugins(registry: PluginRegistry) -> None:
    registry.probe_position_file_readers.register_plugin(
        BionanoprobePositionFileReader(),
        simple_name='APS_BNP',
    )
