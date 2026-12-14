"""Reader for VelociProbe master files, at 2-ID-D before APS-U and at 33-ID-C since.

The master is a Dectris NXmx file whose ``/entry/data`` links to the data files. Frames
are numbered from 0 across them; frame k is exposed at trigger k + 1 of the PMAC position
file, whose reader numbers positions to match. Three quirks of the 2-ID-D era are handled here:

- The acquisition script requested ten times the images a scan needed and aborted when the
  motion finished, so a master links to data files that were never written. Those after
  the last written file are left out. One missing between written files keeps its place:
  its frames would have been numbered, so later frames keep their numbers.
- 2021 masters record the detector distance in millimetres under a unit of metres
  (``2335.0``). A distance no ptychography instrument reaches is read as millimetres.
  Some 2018 masters record ``0.0``, which is reported as unknown.
- Frames recorded after the acquisition stopped hold the fill value and run past the last
  trigger, so pairing by index leaves them without positions.
"""

from __future__ import annotations
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import overload
import logging

import h5py
import numpy

from ptychodus.api.geometry import ImageExtent, PixelGeometry
from ptychodus.api.io import resolve_external_link_path
from ptychodus.api.diffraction import (
    BadPixels,
    BeamCenter,
    DiffractionArray,
    DiffractionDataset,
    DiffractionDatasetLayoutNode,
    DiffractionFileReader,
    DiffractionMetadata,
)

from ..h5_diffraction_file import H5DiffractionPatternArray, H5DiffractionFileTreeBuilder

logger = logging.getLogger(__name__)

# No ptychography instrument puts its detector this far away, so a distance recorded above
# it is the 2021 masters' millimetres under a unit of metres.
_MILLIMETER_DISTANCE_THRESHOLD_M = 100.0


@dataclass(frozen=True)
class DataGroup:
    array_list: list[DiffractionArray] = field(default_factory=list)

    @classmethod
    def read(cls, group: h5py.Group, num_patterns_per_array: int) -> DataGroup:
        master_file_path = Path(group.file.filename)
        members: list[tuple[str, Path, str, int | None]] = list()

        for name, _ in sorted(group.items()):
            h5_item = group.get(name, getlink=True)

            if isinstance(h5_item, h5py.ExternalLink):
                external_path = resolve_external_link_path(
                    master_file_path.parent, h5_item.filename
                )

                # Each member is measured rather than assumed to hold
                # `num_patterns_per_array`: a scan whose last file is short otherwise gets
                # indexes that overrun it, and assembly drops the array with only a
                # warning.
                try:
                    with h5py.File(external_path, 'r') as external_file:
                        num_patterns: int | None = external_file[str(h5_item.path)].shape[0]
                except (OSError, KeyError):
                    num_patterns = None

                members.append((name, external_path, str(h5_item.path), num_patterns))

        written = [k for k, (*_, num_patterns) in enumerate(members) if num_patterns is not None]
        num_trailing = len(members) - (written[-1] + 1 if written else 0)
        num_missing = 0
        array_list: list[DiffractionArray] = list()
        offset = 0

        for name, external_path, data_path, num_patterns in members[: len(members) - num_trailing]:
            if num_patterns is None:
                # Its frames would have been numbered, so later frames keep their numbers.
                num_missing += 1
                offset += num_patterns_per_array
                continue

            array = H5DiffractionPatternArray(
                label=name,
                indexes=numpy.arange(num_patterns) + offset,
                file_path=external_path,
                data_path=data_path,
            )
            array_list.append(array)
            offset += num_patterns

        if num_trailing:
            logger.info(
                'Left out %d data files the master "%s" links to after the last one written.',
                num_trailing,
                master_file_path,
            )

        if num_missing:
            logger.warning(
                'Skipped %d data files of "%s" missing between written ones; later frames'
                ' keep their numbers.',
                num_missing,
                master_file_path,
            )

        return cls(array_list)

    def __iter__(self) -> Iterator[DiffractionArray]:
        return iter(self.array_list)

    @overload
    def __getitem__(self, index: int) -> DiffractionArray: ...

    @overload
    def __getitem__(self, index: slice) -> Sequence[DiffractionArray]: ...

    def __getitem__(self, index: int | slice) -> DiffractionArray | Sequence[DiffractionArray]:
        return self.array_list[index]

    def __len__(self) -> int:
        return len(self.array_list)


@dataclass(frozen=True)
class DetectorSpecificGroup:
    nimages: int
    ntrigger: int
    photon_energy_eV: float  # noqa: N815
    x_pixels_in_detector: int
    y_pixels_in_detector: int

    @property
    def num_patterns_total(self) -> int:
        return max(self.nimages, self.ntrigger)

    @classmethod
    def read(cls, group: h5py.Group) -> DetectorSpecificGroup:
        nimages = group['nimages']
        ntrigger = group['ntrigger']
        photon_energy = group['photon_energy']
        assert photon_energy.attrs['units'] == b'eV'
        x_pixels_in_detector = group['x_pixels_in_detector']
        y_pixels_in_detector = group['y_pixels_in_detector']
        return cls(
            int(nimages[()]),
            int(ntrigger[()]),
            float(photon_energy[()]),
            int(x_pixels_in_detector[()]),
            int(y_pixels_in_detector[()]),
        )


@dataclass(frozen=True)
class DetectorGroup:
    detector_specific: DetectorSpecificGroup
    detector_distance_m: float | None
    beam_center_x_px: int
    beam_center_y_px: int
    x_pixel_size_m: float
    y_pixel_size_m: float

    @classmethod
    def read(cls, group: h5py.Group) -> DetectorGroup:
        detector_specific = DetectorSpecificGroup.read(group['detectorSpecific'])
        h5_detector_distance = group['detector_distance']
        assert h5_detector_distance.attrs['units'] == b'm'
        h5_beam_center_x = group['beam_center_x']
        assert h5_beam_center_x.attrs['units'] == b'pixel'
        h5_beam_center_y = group['beam_center_y']
        assert h5_beam_center_y.attrs['units'] == b'pixel'
        h5_x_pixel_size = group['x_pixel_size']
        assert h5_x_pixel_size.attrs['units'] == b'm'
        h5_y_pixel_size = group['y_pixel_size']
        assert h5_y_pixel_size.attrs['units'] == b'm'
        detector_distance_m: float | None = float(h5_detector_distance[()])

        if detector_distance_m == 0.0:
            logger.warning('The master records a detector distance of 0 m; it is left unknown.')
            detector_distance_m = None
        elif (
            detector_distance_m is not None
            and detector_distance_m > _MILLIMETER_DISTANCE_THRESHOLD_M
        ):
            logger.warning(
                'The master records a detector distance of %g m; reading it as millimetres.',
                detector_distance_m,
            )
            detector_distance_m /= 1000.0

        return cls(
            detector_specific,
            detector_distance_m,
            int(h5_beam_center_x[()]),
            int(h5_beam_center_y[()]),
            float(h5_x_pixel_size[()]),
            float(h5_y_pixel_size[()]),
        )


@dataclass(frozen=True)
class InstrumentGroup:
    detector: DetectorGroup

    @classmethod
    def read(cls, group: h5py.Group) -> InstrumentGroup:
        detector = DetectorGroup.read(group['detector'])
        return cls(detector)


@dataclass(frozen=True)
class GoniometerGroup:
    chi_deg: float

    @classmethod
    def read(cls, group: h5py.Group) -> GoniometerGroup:
        chi_item = group['chi']
        chi_space = chi_item.id.get_space()

        assert chi_item.attrs['units'] == b'degree'

        if chi_space.get_simple_extent_type() == h5py.h5s.SCALAR:
            chi_deg = float(chi_item[()])
        elif isinstance(chi_item, h5py.Dataset):
            chi_deg = float(chi_item[0])
        else:
            raise ValueError('Failed to read goniometer angle (chi)!')

        return cls(chi_deg)


@dataclass(frozen=True)
class SampleGroup:
    goniometer: GoniometerGroup

    @classmethod
    def read(cls, group: h5py.Group) -> SampleGroup:
        goniometer = GoniometerGroup.read(group['goniometer'])
        return cls(goniometer)


@dataclass(frozen=True)
class EntryGroup:
    data: DataGroup
    instrument: InstrumentGroup
    sample: SampleGroup

    @classmethod
    def read(cls, group: h5py.Group, num_patterns_per_array: int) -> EntryGroup:
        data = DataGroup.read(group['data'], num_patterns_per_array)
        instrument = InstrumentGroup.read(group['instrument'])
        sample = SampleGroup.read(group['sample'])
        return cls(data, instrument, sample)


class VelociprobeDiffractionDataset(DiffractionDataset):
    def __init__(
        self,
        metadata: DiffractionMetadata,
        contents_tree: DiffractionDatasetLayoutNode,
        entry: EntryGroup,
    ) -> None:
        self._metadata = metadata
        self._contents_tree = contents_tree
        self._entry = entry

    def get_metadata(self) -> DiffractionMetadata:
        return self._metadata

    def get_layout(self) -> DiffractionDatasetLayoutNode:
        return self._contents_tree

    def get_bad_pixels(self) -> BadPixels:
        extent = self._metadata.detector_extent
        return numpy.zeros((extent.height_px, extent.width_px), dtype=numpy.bool)

    @overload
    def __getitem__(self, index: int) -> DiffractionArray: ...

    @overload
    def __getitem__(self, index: slice) -> Sequence[DiffractionArray]: ...

    def __getitem__(self, index: int | slice) -> DiffractionArray | Sequence[DiffractionArray]:
        return self._entry.data[index]

    def __len__(self) -> int:
        return len(self._entry.data)


class VelociprobeDiffractionFileReader(DiffractionFileReader):
    def __init__(self) -> None:
        super().__init__()
        self._tree_builder = H5DiffractionFileTreeBuilder()
        self.stage_rotation_deg = 0.0  # TODO This is a hack; remove when able!

    def get_file_description(self) -> str:
        return 'APS VelociProbe (2-ID-D, 33-ID-C) Files'

    def get_file_extensions(self) -> set[str]:
        return {'.h5', '.hdf5'}

    def read(self, file_path: Path) -> DiffractionDataset:
        with h5py.File(file_path, 'r') as h5_file:
            h5_dataset = h5_file['/entry/data/data_000001']
            num_patterns_per_array = h5_dataset.shape[0]
            pattern_dtype = h5_dataset.dtype

            entry = EntryGroup.read(h5_file['entry'], num_patterns_per_array)
            detector = entry.instrument.detector
            detector_pixel_geometry = PixelGeometry(
                detector.x_pixel_size_m,
                detector.y_pixel_size_m,
            )
            beam_center = BeamCenter(
                detector.beam_center_x_px,
                detector.beam_center_y_px,
            )
            detector_specific = detector.detector_specific
            detector_extent = ImageExtent(
                detector_specific.x_pixels_in_detector,
                detector_specific.y_pixels_in_detector,
            )
            photon_energy_eV = detector_specific.photon_energy_eV  # noqa: N806

            # Taken from the arrays themselves. Dividing the declared total by the
            # nominal per-array length undercounts whenever the two disagree -- a real
            # fly720 master advertises ten members and a total that floors to nine, and
            # the tenth then has no metadata entry at all.
            num_patterns_per_array_list = [
                len(array.get_indexes()) for array in entry.data.array_list
            ]
            num_triggers = detector_specific.ntrigger

            if 1 < num_triggers and sum(num_patterns_per_array_list) < num_triggers:
                logger.warning(
                    '"%s" holds %d frames for %d triggers; which frames were dropped is not'
                    ' recorded, so pairing after the first drop is uncertain.',
                    file_path,
                    sum(num_patterns_per_array_list),
                    num_triggers,
                )

            metadata = DiffractionMetadata(
                num_patterns_per_array=num_patterns_per_array_list,
                pattern_dtype=pattern_dtype,
                detector_distance_m=detector.detector_distance_m,
                detector_extent=detector_extent,
                detector_pixel_geometry=detector_pixel_geometry,
                beam_center=beam_center,
                photon_energy_eV=photon_energy_eV,
                file_path=file_path,
            )
            contents_tree = self._tree_builder.build(h5_file)
            dataset = VelociprobeDiffractionDataset(metadata, contents_tree, entry)

            # vvv TODO This is a hack; remove when able! vvv
            self.stage_rotation_deg = entry.sample.goniometer.chi_deg

        return dataset
