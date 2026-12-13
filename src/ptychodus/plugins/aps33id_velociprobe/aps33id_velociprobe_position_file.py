from __future__ import annotations
import math
from enum import IntEnum
from pathlib import Path
import csv
import logging

import numpy

from ptychodus.api.constants import LengthUnit
from ptychodus.api.probe_positions import (
    ProbePositionSequence,
    ProbePositionFileReader,
    ProbePosition,
    ProbePositionParseError,
)
from .aps33id_velociprobe_diffraction_file import VelociprobeDiffractionFileReader

__all__ = [
    'VelociprobePositionFileReader',
]

logger = logging.getLogger(__name__)


class VelociprobePositionFileColumn(IntEnum):
    X = 1
    LASER_INTERFEROMETER_Y = 2
    POSITION_ENCODER_Y = 5
    TRIGGER = 7


class VelociprobePositionFileReader(ProbePositionFileReader):
    """Reads the PMAC-written ``positions/flyNNN_0.txt`` encoder file.

    Triggers are numbered from 1 and frames from 0, and frame k is exposed at trigger k + 1,
    so a position's index is its trigger number less one. Several encoder rows share a
    trigger; their positions average into one anchor when paired.
    """

    def __init__(
        self,
        diffraction_reader: VelociprobeDiffractionFileReader,
        y_column: int,
        description: str,
    ) -> None:
        self._diffraction_reader = diffraction_reader
        self._y_column = y_column
        self._description = description

    @classmethod
    def create_laser_interferometer_instance(
        cls, diffraction_reader: VelociprobeDiffractionFileReader
    ) -> VelociprobePositionFileReader:
        return cls(
            diffraction_reader,
            VelociprobePositionFileColumn.LASER_INTERFEROMETER_Y,
            'APS VelociProbe (2-ID-D, 33-ID-C) Files - Laser Interferometer',
        )

    @classmethod
    def create_position_encoder_instance(
        cls, diffraction_reader: VelociprobeDiffractionFileReader
    ) -> VelociprobePositionFileReader:
        return cls(
            diffraction_reader,
            VelociprobePositionFileColumn.POSITION_ENCODER_Y,
            'APS VelociProbe (2-ID-D, 33-ID-C) Files - Position Encoder',
        )

    def get_file_description(self) -> str:
        return self._description

    def get_file_extensions(self) -> set[str]:
        return {'.txt'}

    def _apply_transform(self, positions: ProbePositionSequence) -> ProbePositionSequence:
        stage_rotation_rad = math.radians(self._diffraction_reader.stage_rotation_deg)
        stage_rotation_cos = numpy.cos(stage_rotation_rad)

        x_mean = sum(p.x_m for p in positions) / len(positions)
        y_mean = sum(p.y_m for p in positions) / len(positions)
        point_list: list[ProbePosition] = list()

        for untransformed_point in positions:
            point = ProbePosition(
                untransformed_point.index,
                (untransformed_point.x_m - x_mean) * stage_rotation_cos,
                (untransformed_point.y_m - y_mean),
            )
            point_list.append(point)

        return ProbePositionSequence(point_list)

    def read(self, file_path: Path) -> ProbePositionSequence:
        point_list: list[ProbePosition] = list()
        minimum_column_count = max(col.value for col in VelociprobePositionFileColumn) + 1
        num_before_first_trigger = 0

        with file_path.open(newline='') as csv_file:
            csv_reader = csv.reader(csv_file, delimiter=',')

            for row in csv_reader:
                if row[0].startswith('#'):
                    continue

                if len(row) < minimum_column_count:
                    raise ProbePositionParseError('Bad number of columns!')

                trigger = int(row[VelociprobePositionFileColumn.TRIGGER])

                if trigger < 1:
                    num_before_first_trigger += 1
                    continue

                x_nm = int(row[VelociprobePositionFileColumn.X])
                y_nm = int(row[self._y_column])

                if self._y_column == VelociprobePositionFileColumn.POSITION_ENCODER_Y:
                    y_nm = -y_nm

                point = ProbePosition(
                    trigger - 1,
                    x_nm * LengthUnit.NANOMETER.meters_per_unit,
                    y_nm * LengthUnit.NANOMETER.meters_per_unit,
                )
                point_list.append(point)

        if num_before_first_trigger:
            logger.warning(
                'Skipped %d rows of "%s" recorded before the first trigger.',
                num_before_first_trigger,
                file_path,
            )

        raw_positions = ProbePositionSequence(point_list)

        if self._y_column == VelociprobePositionFileColumn.LASER_INTERFEROMETER_Y and not any(
            point.y_m for point in raw_positions
        ):
            # At 2-ID-D the interferometer column was written but never measured.
            logger.warning(
                '"%s" records no laser-interferometer y; read it with the position-encoder'
                ' reader instead.',
                file_path,
            )

        return self._apply_transform(raw_positions)
