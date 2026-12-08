"""Probe position reader for Bionanoprobe scans of either era.

The instrument wrote probe positions two ways across the upgrade. Afterwards they live
in the EPICS MDA file (``mda/bnp_flyNNNN.mda``). Before it they live in the XRF map beside
the data (``*.mda.h5``), as the two axis vectors ``MAPS/x_axis`` and ``MAPS/y_axis``
spanning a rectangular grid. One reader takes either, choosing by the file's suffix.

Positions are reported as the file states them, in micrometers converted to meters and
not re-centered, in both eras, so the two agree.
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

from .mda.mda_position_file import MDAPositionFileReader

logger = logging.getLogger(__name__)

_DESCRIPTION: Final[str] = 'APS 2-ID-D Bionanoprobe Files'


class BionanoprobeMAPSPositionFileReader(ProbePositionFileReader):
    """Reader for the ``MAPS`` axis vectors in a pre-APS-U Bionanoprobe XRF map."""

    X_AXIS_PATH: Final[str] = 'MAPS/x_axis'
    Y_AXIS_PATH: Final[str] = 'MAPS/y_axis'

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

    def read(self, file_path: Path) -> ProbePositionSequence:
        with h5py.File(file_path, 'r') as h5_file:
            x_axis = self._read_axis(h5_file, self.X_AXIS_PATH)
            y_axis = self._read_axis(h5_file, self.Y_AXIS_PATH)

        logger.debug('Read a %d x %d position grid from %s', y_axis.size, x_axis.size, file_path)

        scale = LengthUnit.MICROMETER.meters_per_unit
        point_list: list[ProbePosition] = []

        # Row-major over the grid, so the index matches the frame order the detector
        # wrote: every point of a row before advancing to the next.
        for y_m in y_axis:
            for x_m in x_axis:
                point_list.append(
                    ProbePosition(
                        index=len(point_list),
                        x_m=float(x_m) * scale,
                        y_m=float(y_m) * scale,
                    )
                )

        return ProbePositionSequence(point_list)


class BionanoprobePositionFileReader(ProbePositionFileReader):
    """Reader for Bionanoprobe probe positions, from an MDA file or a pre-APS-U XRF map.

    The layout is chosen by suffix rather than by trying a parse, since the MDA reader
    checks no signature and misreads any other file.
    """

    def __init__(self) -> None:
        self._mda_reader = MDAPositionFileReader(scale_to_meters=1.0e-6, description=_DESCRIPTION)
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
