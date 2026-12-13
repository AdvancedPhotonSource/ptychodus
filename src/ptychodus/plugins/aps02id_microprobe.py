"""Readers for the APS 2-ID-D microprobe, in each layout it wrote before APS-U.

- Step scans (2018--2019) and spiral scans (2018): an Eiger master, ``scanNNN_master.h5`` or
  ``spiralNNN_master.h5``, read by the VelociProbe master reader, with the scan's MDA,
  ``mda/2idd_NNNN.mda``. A step scan's MDA is a raster with a fluorescence spectrum at
  each point; a spiral's drives both axes from a table. Both are numbered by running
  count, one frame per trigger, and I0 is the upstream ion chamber's count at each point
  (``2idd:scaler1_cts1.C``, MAPS's ``US_IC``).
- Per-line fly scans (2021): one areaDetector file per line, ``scanNNN_NNNNNN.h5`` counted
  from 1, with a raster MDA, numbered line-major. I0 is the upstream ion chamber, SIS3820
  channel 3, over the elapsed time channel 1 counts at 50 MHz: MAPS's ``US_IC`` to 1e-7.
- VelociProbe fly scans (2021--2022), from the VelociProbe's years at 2-ID-D: its master
  ``flyNNN_master.h5`` with the position-encoder file ``positions/flyNNN_0.txt``, read by
  the VelociProbe readers unchanged. Nothing records I0 for them.

Positions are in micrometers.
"""

from pathlib import Path
import logging
import re

from ptychodus.api.diffraction import DiffractionDataset, DiffractionFileReader
from ptychodus.api.plugins import PluginRegistry
from ptychodus.api.probe_positions import (
    ProbePositionFileReader,
    ProbePositionParseError,
    ProbePositionSequence,
)

from .aps02id_diffraction_file import APS2IDDiffractionFileReader
from .aps33id_velociprobe.aps33id_velociprobe_diffraction_file import (
    VelociprobeDiffractionFileReader,
)
from .aps33id_velociprobe.aps33id_velociprobe_position_file import (
    VelociprobePositionFileReader,
)
from ptychodus.api.probe_positions import RASTER_LINE_INDEX_STRIDE

from .mda.mda_position_file import MDAI0Source, MDAPositionFileReader

logger = logging.getLogger(__name__)

_DESCRIPTION = 'APS 2-ID-D Microprobe Files'


def _find_master(file_path: Path) -> Path | None:
    """The Eiger master `file_path` is or belongs to, or None for a per-line file."""
    if file_path.stem.endswith('_master'):
        return file_path

    member = re.fullmatch(r'(?P<prefix>.+)_data_\d+', file_path.stem)

    if member is not None:
        master = file_path.with_name(f'{member["prefix"]}_master{file_path.suffix}')

        if master.is_file():
            return master

    return None


class APS2IDDDiffractionFileReader(DiffractionFileReader):
    """Reader for 2-ID-D diffraction patterns: an Eiger master or a per-line series.

    A data file of a master is resolved to its master, so either can be chosen.
    """

    def __init__(self, master_reader: VelociprobeDiffractionFileReader) -> None:
        self._master_reader = master_reader
        self._line_reader = APS2IDDiffractionFileReader(
            description=_DESCRIPTION,
            line_counter_base=1,
            mda_name_templates=('2idd_{scan:04d}.mda',),
        )

    def get_file_description(self) -> str:
        return _DESCRIPTION

    def get_file_extensions(self) -> set[str]:
        return self._line_reader.get_file_extensions()

    def read(self, file_path: Path) -> DiffractionDataset:
        master = _find_master(file_path)

        if master is not None:
            logger.debug(f'Reading "{master.name}" as a 2-ID-D Eiger master.')
            return self._master_reader.read(master)

        logger.debug(f'Reading "{file_path.name}" as a 2-ID-D per-line series.')
        return self._line_reader.read(file_path)


class APS2IDDPositionFileReader(ProbePositionFileReader):
    """Reader for 2-ID-D probe positions: an EPICS MDA file or a VelociProbe encoder file."""

    def __init__(self, master_reader: VelociprobeDiffractionFileReader) -> None:
        self._encoder_reader = VelociprobePositionFileReader.create_position_encoder_instance(
            master_reader
        )
        self._mda_reader = MDAPositionFileReader(
            scale_to_meters=1.0e-6,
            description=_DESCRIPTION,
            line_index_stride=RASTER_LINE_INDEX_STRIDE,
            point_list_positioners=('2idd:m38.VAL', '2idd:m39.VAL'),
            i0_sources=[
                MDAI0Source('2idd:3820:mca3.VAL', '2idd:3820:mca1.VAL', 50.0e6),
                MDAI0Source('2idd:scaler1_cts1.C'),
            ],
        )

    def get_file_description(self) -> str:
        return _DESCRIPTION

    def get_file_extensions(self) -> set[str]:
        return self._encoder_reader.get_file_extensions() | self._mda_reader.get_file_extensions()

    def read(self, file_path: Path) -> ProbePositionSequence:
        suffix = file_path.suffix.casefold()

        if suffix in self._encoder_reader.get_file_extensions():
            logger.debug(f'Reading "{file_path.name}" as a VelociProbe position-encoder file.')
            return self._encoder_reader.read(file_path)

        if suffix in self._mda_reader.get_file_extensions():
            logger.debug(f'Reading "{file_path.name}" as a 2-ID-D MDA file.')
            return self._mda_reader.read(file_path)

        raise ProbePositionParseError(
            f'"{file_path.name}" is neither a 2-ID-D EPICS MDA file (.mda) nor a VelociProbe'
            ' position-encoder file (.txt).'
        )


def register_plugins(registry: PluginRegistry) -> None:
    # The position-encoder reader takes its stage rotation from the master the diffraction
    # reader last read, so the two share one master reader.
    master_reader = VelociprobeDiffractionFileReader()
    registry.diffraction_file_readers.register_plugin(
        APS2IDDDiffractionFileReader(master_reader),
        simple_name='APS_2IDD',
    )
    registry.probe_position_file_readers.register_plugin(
        APS2IDDPositionFileReader(master_reader),
        simple_name='APS_2IDD',
    )
