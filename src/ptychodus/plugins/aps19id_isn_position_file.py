from pathlib import Path
from typing import Final
import logging

import h5py

from ptychodus.api.constants import LengthUnit
from ptychodus.api.plugins import PluginRegistry
from ptychodus.api.probe_positions import (
    ProbePositionSequence,
    ProbePositionFileReader,
    ProbePosition,
    ProbePositionParseError,
)

from .mda.mda_position_file import MDADetectorChannelPositionFileReader

logger = logging.getLogger(__name__)

_DESCRIPTION: Final[str] = 'APS 19-ID-E In-situ Nanoprobe Files'


class ISNPositionFileReader(ProbePositionFileReader):
    """Reader for APS 19-ID-E In-situ Nanoprobe processed position files.

    The position file stores one sample position per detector trigger in
    ``/entry/data/{X_Position,Y_Position}`` (micrometers). Positions are
    paired with diffraction frames by array order, so this reader indexes
    them sequentially rather than by the ``Trigger`` dataset.
    """

    X_POSITION_PATH: Final[str] = '/entry/data/X_Position'
    Y_POSITION_PATH: Final[str] = '/entry/data/Y_Position'

    def get_file_description(self) -> str:
        return _DESCRIPTION

    def get_file_extensions(self) -> set[str]:
        return {'.h5', '.hdf5'}

    def read(self, file_path: Path) -> ProbePositionSequence:
        point_list: list[ProbePosition] = list()

        with h5py.File(file_path, 'r') as h5_file:
            try:
                position_x = h5_file[self.X_POSITION_PATH][()]
                position_y = h5_file[self.Y_POSITION_PATH][()]
            except KeyError as ex:
                raise ProbePositionParseError(f'Missing position dataset in "{file_path}".') from ex

            if position_x.shape != position_y.shape:
                raise ProbePositionParseError('Coordinate array shape mismatch!')

        for idx, (x, y) in enumerate(zip(position_x, position_y)):
            point_list.append(
                ProbePosition(
                    idx,
                    LengthUnit.MICROMETER.to_meters(float(x)),
                    LengthUnit.MICROMETER.to_meters(float(y)),
                )
            )

        return ProbePositionSequence(point_list)


class ISNScanPositionFileReader(ProbePositionFileReader):
    """Reader for In-situ Nanoprobe probe positions, from either era's file.

    Newer scans average the per-trigger readback into a processed SOCKETSERVER HDF5 file;
    older ones leave it in the scan's EPICS MDA file. The layout is chosen by suffix rather
    than by trying a parse, since the MDA reader checks no signature and misreads any other
    file.
    """

    def __init__(self) -> None:
        self._h5_reader = ISNPositionFileReader()
        # ISN fly scans expose one positioner -- the X setpoint -- and record both axis
        # encoders as detector channels, so the positions are read from the channels.
        # Descriptions observed on real 19idAERO files; the index fallbacks match them and
        # are used only if the descriptions ever change.
        self._mda_reader = MDADetectorChannelPositionFileReader(
            scale_to_meters=1.0e-3,
            description=_DESCRIPTION,
            x_channel='X Axis',
            y_channel='Piezo Y',
            x_index_fallback=1,
            y_index_fallback=0,
        )

    def get_file_description(self) -> str:
        return _DESCRIPTION

    def get_file_extensions(self) -> set[str]:
        return self._h5_reader.get_file_extensions() | self._mda_reader.get_file_extensions()

    def read(self, file_path: Path) -> ProbePositionSequence:
        suffix = file_path.suffix.casefold()

        if suffix in self._h5_reader.get_file_extensions():
            logger.debug(f'Reading "{file_path.name}" as an ISN SOCKETSERVER position file.')
            return self._h5_reader.read(file_path)

        if suffix in self._mda_reader.get_file_extensions():
            logger.debug(f'Reading "{file_path.name}" as an ISN MDA file.')
            return self._mda_reader.read(file_path)

        raise ProbePositionParseError(
            f'"{file_path.name}" is neither an ISN SOCKETSERVER position file (.h5) nor an'
            ' EPICS MDA file (.mda).'
        )


def register_plugins(registry: PluginRegistry) -> None:
    registry.probe_position_file_readers.register_plugin(
        ISNScanPositionFileReader(),
        simple_name='APS_ISN',
    )
