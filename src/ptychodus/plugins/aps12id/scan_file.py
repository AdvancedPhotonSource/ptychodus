"""Readers for APS 12-ID-E Ptycho-SAXS scans in any of their layouts.

The instrument has written three layouts: the raw NeXus master and frame files written
from 2026_2 on, one TIFF frame and one ``.dat`` position file per point, and processed
master and line files. One reader per kind of data takes any file of any layout. A TIFF
frame or a ``.dat`` file is told by its suffix; an HDF5 file is processed or raw by what
it holds (:func:`is_processed_scan`).
"""

from __future__ import annotations

from pathlib import Path
import logging

from ptychodus.api.diffraction import DiffractionDataset, DiffractionFileReader
from ptychodus.api.probe_positions import (
    ProbePositionFileReader,
    ProbePositionParseError,
    ProbePositionSequence,
)

from .processed import (
    APS12IDProcessedDiffractionFileReader,
    APS12IDProcessedPositionFileReader,
    is_processed_scan,
)
from .raw import APS12IDDiffractionFileReader, APS12IDPositionFileReader
from .tiff import APS12IDTIFFDiffractionFileReader, APS12IDTIFFPositionFileReader

logger = logging.getLogger(__name__)


class APS12IDScanDiffractionFileReader(DiffractionFileReader):
    """Reader for 12-ID-E diffraction patterns: raw, TIFF or processed."""

    def __init__(self) -> None:
        self._raw_reader = APS12IDDiffractionFileReader()
        self._tiff_reader = APS12IDTIFFDiffractionFileReader()
        self._processed_reader = APS12IDProcessedDiffractionFileReader()

    def get_file_description(self) -> str:
        return self._raw_reader.get_file_description()

    def get_file_extensions(self) -> set[str]:
        return self._raw_reader.get_file_extensions() | self._tiff_reader.get_file_extensions()

    def read(self, file_path: Path) -> DiffractionDataset:
        suffix = file_path.suffix.casefold()

        if suffix in self._tiff_reader.get_file_extensions():
            logger.debug(f'Reading "{file_path.name}" as a 12-ID-E TIFF scan.')
            return self._tiff_reader.read(file_path)

        if suffix in self._raw_reader.get_file_extensions():
            if is_processed_scan(file_path):
                logger.debug(f'Reading "{file_path.name}" as a processed 12-ID-E scan.')
                return self._processed_reader.read(file_path)

            logger.debug(f'Reading "{file_path.name}" as a raw 12-ID-E scan.')
            return self._raw_reader.read(file_path)

        raise ValueError(
            f'"{file_path.name}" is neither a 12-ID-E HDF5 file, raw or processed (.h5, .hdf5),'
            ' nor a TIFF frame (.tif, .tiff).'
        )


class APS12IDScanPositionFileReader(ProbePositionFileReader):
    """Reader for 12-ID-E probe positions: raw, ``.dat`` or processed."""

    def __init__(self) -> None:
        self._raw_reader = APS12IDPositionFileReader()
        self._tiff_reader = APS12IDTIFFPositionFileReader()
        self._processed_reader = APS12IDProcessedPositionFileReader()

    def get_file_description(self) -> str:
        return self._raw_reader.get_file_description()

    def get_file_extensions(self) -> set[str]:
        return self._raw_reader.get_file_extensions() | self._tiff_reader.get_file_extensions()

    def read(self, file_path: Path) -> ProbePositionSequence:
        suffix = file_path.suffix.casefold()

        if suffix in self._tiff_reader.get_file_extensions():
            logger.debug(f'Reading "{file_path.name}" as a 12-ID-E TIFF scan.')
            return self._tiff_reader.read(file_path)

        if suffix in self._raw_reader.get_file_extensions():
            if is_processed_scan(file_path):
                logger.debug(f'Reading "{file_path.name}" as a processed 12-ID-E scan.')
                return self._processed_reader.read(file_path)

            logger.debug(f'Reading "{file_path.name}" as a raw 12-ID-E scan.')
            return self._raw_reader.read(file_path)

        raise ProbePositionParseError(
            f'"{file_path.name}" is neither a 12-ID-E HDF5 file, raw or processed (.h5, .hdf5),'
            ' nor a TIFF scan position file (.dat).'
        )
