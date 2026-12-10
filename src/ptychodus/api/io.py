"""Standard-layout I/O for assembled diffraction data, products and fluorescence data."""

from __future__ import annotations
from enum import StrEnum
from pathlib import Path
import logging
import re

import h5py
import numpy

from .assemble import AssembledDiffractionData
from .diffraction import Polarization
from .typing import RealArrayType
from .fluorescence import ElementMap, FluorescenceDataset
from .geometry import PixelGeometry
from .object import Object, ObjectCenter
from .probe import ProbeEnsemble
from .probe_positions import (
    ProbePositionSequence,
    ProbePosition,
)
from .product import LossValue, Product, ProductMetadata
from .propagate import ExitWavePropagation
from .scattering.geometry import ScatteringGeometry

__all__ = [
    'CheckpointImage',
    'FluorescenceFileKeys',
    'StandardFileLayout',
    'load_diffraction_data',
    'load_fluorescence_data',
    'load_product',
    'parse_exit_wave_propagation',
    'parse_polarization',
    'read_exit_wave_propagation',
    'read_photon_energy_eV',
    'save_diffraction_data',
    'save_fluorescence_data',
    'save_product',
    'sanitize_path_component',
    'resolve_external_link_path',
]

logger = logging.getLogger(__name__)

_UNSAFE_PATH_CHARS = re.compile(r'[^A-Za-z0-9._-]')
_MAX_PATH_COMPONENT_LENGTH = 128


def sanitize_path_component(name: str, *, fallback: str = 'unnamed') -> str:
    """Reduce an untrusted name to a single safe path component.

    Product names are read verbatim from user-supplied files, so they must never reach a
    filesystem join or a remote shell command unfiltered. Separators, shell metacharacters,
    and leading dots are replaced so the result cannot traverse directories, expand in a
    shell, or create a hidden entry.
    """
    cleaned = _UNSAFE_PATH_CHARS.sub('_', name).strip(' .')
    return cleaned[:_MAX_PATH_COMPONENT_LENGTH] or fallback


def resolve_external_link_path(base_directory: Path, filename: str) -> Path:
    """Resolve an HDF5 external-link target against the directory holding the master file.

    The target is chosen by whoever wrote the master file, so an absolute path or a parent
    traversal would let a crafted dataset pull in any HDF5 file the user can read. Symlinks
    are deliberately not resolved: beamline data directories legitimately contain them.
    """
    link_path = Path(filename)

    if link_path.is_absolute() or '..' in link_path.parts:
        raise ValueError(f'Refusing external link outside the data directory: {filename!r}')

    return base_directory / link_path


class StandardFileLayout(StrEnum):
    """Conventional file names used in the ptychodus standard HDF5 workflow directory."""

    DIFFRACTION = 'diffraction.h5'
    FLUORESCENCE = 'fluorescence.h5'
    # Stem only; the per-library extensions come from
    # TrainableReconstructor.get_model_file_extensions(). A model is saved as
    # f'{directory}/{MODEL_BASENAME}{extensions[0]}' and read from any of them.
    MODEL_BASENAME = 'model'
    PRODUCT = 'product.h5'
    # One options document and one log per action, each named after the action, so a
    # directory reconstructed and then enhanced keeps both runs' files without a clash,
    # and a tool finds them by the action it performs without knowing the library. An
    # options document names what it configures (library and algorithm, or enhancer)
    # beside the library's own options, as ptychodus.api.options reads and writes it.
    # A log holds a run's records, appended to rather than replaced.
    RECONSTRUCT_OPTIONS = 'reconstruct_options.yaml'
    RECONSTRUCT_LOG = 'reconstruct.log'
    TRAIN_OPTIONS = 'train_options.yaml'
    TRAIN_LOG = 'train.log'
    ENHANCE_XRF_OPTIONS = 'enhance_xrf_options.yaml'
    ENHANCE_XRF_LOG = 'enhance_xrf.log'
    # A directory rather than a file: the CheckpointImage previews of a reconstruction,
    # one per image per checkpoint. Name them with CheckpointImage.checkpoint_path.
    IMAGES = 'images'

    def path(self, directory: Path) -> Path:
        return directory / self.value

    def checkpoint_path(self, directory: Path, progress: int) -> Path:
        # A checkpoint: the result as it stood at one progress value, written beside the
        # final file and never modified afterwards.
        return directory / _checkpoint_file_name(self.value, progress)

    def rank_path(self, directory: Path, rank: int) -> Path:
        # One file per process of a multi-process launch, so ranks never share one; the
        # main process (rank 0) keeps the plain name.
        if rank == 0:
            return self.path(directory)

        p = Path(self.value)
        return directory / f'{p.stem}.rank{rank:02d}{p.suffix}'


class CheckpointImage(StrEnum):
    """PNG previews of a reconstruction, written to ``StandardFileLayout.IMAGES`` at each checkpoint.

    Each name is ``<subject>_<quantity>``. The images are for viewing only: the
    checkpoint product written at the same progress holds the values, and each PNG's text
    metadata states how its values map to gray levels.
    """

    OBJECT_PHASE = 'object_phase.png'
    OBJECT_AMPLITUDE = 'object_amplitude.png'
    # One image per layer of a multislice object, numbered from the entrance layer.
    OBJECT_LAYER_PHASE = 'object_layer_phase.png'
    OBJECT_LAYER_AMPLITUDE = 'object_layer_amplitude.png'
    PROBE_PHASE = 'probe_phase.png'
    PROBE_AMPLITUDE = 'probe_amplitude.png'
    LOSS = 'loss.png'
    PROBE_POSITIONS = 'probe_positions.png'
    PROBE_POSITIONS_AFFINE = 'probe_positions_affine.png'

    @property
    def is_per_layer(self) -> bool:
        return self in (CheckpointImage.OBJECT_LAYER_PHASE, CheckpointImage.OBJECT_LAYER_AMPLITUDE)

    def checkpoint_path(
        self, directory: Path, progress: int, *, layer_number: int | None = None
    ) -> Path:
        """Return the image at `progress` under `directory`'s images folder, numbered as
        :meth:`StandardFileLayout.checkpoint_path` numbers products.

        A per-layer image takes the `layer_number` it shows, written after ``layer``:
        ``object_layer00_phase.000100.png``.

        Raises:
            ValueError: If `layer_number` is missing for a per-layer image, or given for
                any other.
        """
        file_name = self.value

        if self.is_per_layer:
            if layer_number is None:
                raise ValueError(f'{self.name} needs a layer number.')

            file_name = file_name.replace('_layer_', f'_layer{layer_number:02d}_', 1)
        elif layer_number is not None:
            raise ValueError(f'{self.name} shows no single layer.')

        images_directory = StandardFileLayout.IMAGES.path(directory)
        return images_directory / _checkpoint_file_name(file_name, progress)


def _checkpoint_file_name(file_name: str, progress: int) -> str:
    p = Path(file_name)
    return f'{p.stem}.{progress:06d}{p.suffix}'


class DiffractionFileKeys(StrEnum):
    """HDF5 dataset and attribute names for the assembled diffraction data file."""

    PATTERNS = 'patterns'
    DETECTOR_PIXEL_HEIGHT = 'detector_pixel_height_m'
    DETECTOR_PIXEL_WIDTH = 'detector_pixel_width_m'
    INDEXES = 'indexes'
    BAD_PIXELS = 'bad_pixels'
    BACKGROUND = 'background'
    FLAT_FIELD = 'flat_field'


def load_diffraction_data(
    file: Path,
    *,
    mmap_file: Path | None = None,
    mmap_chunk_patterns: int = 1024,
) -> AssembledDiffractionData:
    """Load assembled diffraction data from an HDF5 file written by :func:`save_diffraction_data`.

    When ``mmap_file`` is given, the patterns are staged into a read-only ``numpy.memmap``
    backed by that path rather than held in RAM; indexes and bad pixels are small and load
    normally. The caller owns ``mmap_file`` — it is overwritten if present and never removed.
    ``mmap_chunk_patterns`` sets how many patterns are copied from HDF5 into the memory map
    per read.

    A background or flat field the patterns were not corrected for is loaded when the
    file carries one; files without them load as before.
    """
    with h5py.File(file, 'r') as h5_file:
        h5_indexes = h5_file[DiffractionFileKeys.INDEXES]

        if not isinstance(h5_indexes, h5py.Dataset):
            raise ValueError('Indexes are not a dataset!')

        h5_patterns = h5_file[DiffractionFileKeys.PATTERNS]

        if not isinstance(h5_patterns, h5py.Dataset):
            raise ValueError('Patterns are not a dataset!')

        detector_pixel_geometry = PixelGeometry(
            width_m=float(h5_patterns.attrs[DiffractionFileKeys.DETECTOR_PIXEL_WIDTH]),
            height_m=float(h5_patterns.attrs[DiffractionFileKeys.DETECTOR_PIXEL_HEIGHT]),
        )

        h5_bad_pixels = h5_file[DiffractionFileKeys.BAD_PIXELS]

        if not isinstance(h5_bad_pixels, h5py.Dataset):
            raise ValueError('Bad pixels are not a dataset!')

        if mmap_file is None:
            patterns = h5_patterns[()]
        else:
            # HDF5 cannot be memory mapped directly, so stage patterns block by block into
            # mmap_file, then reopen read-only so nothing downstream can dirty the caller's
            # scratch file.
            staging = numpy.memmap(
                mmap_file, dtype=h5_patterns.dtype, mode='w+', shape=h5_patterns.shape
            )
            for lo in range(0, h5_patterns.shape[0], mmap_chunk_patterns):
                hi = lo + mmap_chunk_patterns
                staging[lo:hi] = h5_patterns[lo:hi]
            staging.flush()
            del staging
            patterns = numpy.memmap(
                mmap_file, dtype=h5_patterns.dtype, mode='r', shape=h5_patterns.shape
            )

        background = None
        h5_background = h5_file.get(DiffractionFileKeys.BACKGROUND)
        if isinstance(h5_background, h5py.Dataset):
            background = h5_background[()]

        flat_field = None
        h5_flat_field = h5_file.get(DiffractionFileKeys.FLAT_FIELD)
        if isinstance(h5_flat_field, h5py.Dataset):
            flat_field = h5_flat_field[()]

        return AssembledDiffractionData(
            h5_indexes[()],
            patterns,
            detector_pixel_geometry,
            h5_bad_pixels[()],
            background=background,
            flat_field=flat_field,
        )


def save_diffraction_data(
    file: Path, data: AssembledDiffractionData, *, compression: str = 'lzf'
) -> None:
    """Write assembled diffraction data to an HDF5 file."""
    with h5py.File(file, 'w') as h5_file:
        h5_file.create_dataset(
            DiffractionFileKeys.INDEXES, data=data._indexes, compression=compression
        )
        h5_patterns = h5_file.create_dataset(
            DiffractionFileKeys.PATTERNS, data=data._patterns, compression=compression
        )
        detector_pixel_geometry = data.get_pixel_geometry()
        h5_patterns.attrs[DiffractionFileKeys.DETECTOR_PIXEL_WIDTH] = (
            detector_pixel_geometry.width_m
        )
        h5_patterns.attrs[DiffractionFileKeys.DETECTOR_PIXEL_HEIGHT] = (
            detector_pixel_geometry.height_m
        )
        h5_file.create_dataset(
            DiffractionFileKeys.BAD_PIXELS, data=data._bad_pixels, compression=compression
        )
        background = data.get_background()
        if background is not None:
            h5_file.create_dataset(
                DiffractionFileKeys.BACKGROUND, data=background, compression=compression
            )

        flat_field = data.get_flat_field()
        if flat_field is not None:
            h5_file.create_dataset(
                DiffractionFileKeys.FLAT_FIELD, data=flat_field, compression=compression
            )


class ProductFileKeys(StrEnum):
    """HDF5 dataset and attribute names for the product file."""

    NAME = 'name'
    COMMENTS = 'comments'
    DETECTOR_OBJECT_DISTANCE = 'detector_object_distance_m'
    FOCUS_OBJECT_DISTANCE = 'focus_object_distance_m'
    PHOTON_ENERGY = 'photon_energy_eV'
    PROBE_PHOTON_COUNT = 'probe_photon_count'
    EXPOSURE_TIME = 'exposure_time_s'
    MASS_ATTENUATION = 'mass_attenuation_m2_per_kg'
    TOMOGRAPHY_ANGLE = 'tomography_angle_deg'
    # The APS 4-ID POLAR XMCD sample tilt; not part of the scattering geometry below.
    TILT_ANGLE = 'tilt_angle_deg'
    POLARIZATION = 'polarization'
    EXIT_WAVE_PROPAGATION = 'exit_wave_propagation'
    I0_PHOTONS_PER_COUNT = 'i0_photons_per_count'
    # ScatteringGeometry; absent in files that predate it, which read as forward.
    TWO_THETA = 'two_theta_deg'
    DETECTOR_GAMMA = 'detector_gamma_deg'
    INCIDENCE_ANGLE = 'incidence_angle_deg'
    PROBE_ARRAY = 'probe'
    OPR_WEIGHTS = 'opr_weights'
    PROBE_PIXEL_HEIGHT = 'pixel_height_m'
    PROBE_PIXEL_WIDTH = 'pixel_width_m'
    PROBE_POSITION_INDEXES = 'probe_position_indexes'
    PROBE_POSITION_X = 'probe_position_x_m'
    PROBE_POSITION_Y = 'probe_position_y_m'
    PROBE_PHOTON_COUNTS = 'probe_photon_counts'
    OBJECT_ARRAY = 'object'
    OBJECT_CENTER_X = 'center_x_m'
    OBJECT_CENTER_Y = 'center_y_m'
    OBJECT_LAYER_SPACING = 'object_layer_spacing_m'
    OBJECT_PIXEL_HEIGHT = 'pixel_height_m'
    OBJECT_PIXEL_WIDTH = 'pixel_width_m'
    LOSS_EPOCHS = 'loss_epochs'
    LOSS_VALUES = 'loss_values'


def parse_exit_wave_propagation(
    raw: object, legacy_far_field: object, source: object
) -> ExitWavePropagation:
    """Decode a stored exit-wave propagation, falling back to the pre-rename far-field flag.

    A file that records neither is Fraunhofer, the default. An unrecognized value warns and
    is treated as absent.
    """
    if isinstance(raw, bytes):
        raw = raw.decode('utf-8', errors='replace')

    if raw is not None:
        try:
            return ExitWavePropagation(str(raw))
        except ValueError:
            logger.warning('Unknown exit-wave propagation %r in %s; ignoring it.', raw, source)

    if legacy_far_field is None:
        return ExitWavePropagation.FRAUNHOFER

    # Angular spectrum was the only propagation a near-field flag could mean.
    if bool(legacy_far_field):
        return ExitWavePropagation.FRAUNHOFER

    return ExitWavePropagation.ANGULAR_SPECTRUM


def parse_polarization(raw: object, source: object) -> Polarization | None:
    """Decode a stored polarization, or None (with a warning) when it is unrecognized."""
    if isinstance(raw, bytes):
        raw = raw.decode('utf-8', errors='replace')

    try:
        return Polarization(str(raw))
    except ValueError:
        logger.warning('Unknown polarization %r in %s; setting polarization=None.', raw, source)
        return None


def read_exit_wave_propagation(h5_file: h5py.File) -> ExitWavePropagation:
    """Read a product file's exit-wave propagation, accepting the pre-rename far-field flag."""
    # A frozen historical spelling rather than part of the key vocabulary: it is never
    # written, so it has no place in ProductFileKeys.
    legacy_key = 'far_field'
    return parse_exit_wave_propagation(
        h5_file.attrs.get(ProductFileKeys.EXIT_WAVE_PROPAGATION),
        h5_file.attrs.get(legacy_key),
        h5_file.filename,
    )


def read_photon_energy_eV(h5_file: h5py.File) -> float:  # noqa: N802
    """Read the photon energy, accepting the pre-rename attribute name.

    Unlike the other product attributes this one has no sensible default -- every
    wavelength downstream follows from it -- so a missing value raises rather than
    silently becoming zero.
    """
    # A frozen historical spelling rather than part of the key vocabulary: it is never
    # written, so it has no place in ProductFileKeys.
    legacy_key = 'probe_energy_eV'

    for key in (ProductFileKeys.PHOTON_ENERGY, legacy_key):
        try:
            return float(h5_file.attrs[key])
        except KeyError:
            continue

    raise KeyError(
        f'Product is missing {ProductFileKeys.PHOTON_ENERGY!s} (and the legacy {legacy_key}).'
    )


def load_product(file: Path) -> Product:
    """Load a data product from an HDF5 file written by :func:`save_product`."""
    point_list: list[ProbePosition] = []

    with h5py.File(file, 'r') as h5_file:
        name = str(h5_file.attrs.get(ProductFileKeys.NAME, 'Unnamed'))
        comments = str(h5_file.attrs.get(ProductFileKeys.COMMENTS, ''))
        probe_photon_count = float(h5_file.attrs.get(ProductFileKeys.PROBE_PHOTON_COUNT, 0.0))
        exposure_time_s = float(h5_file.attrs.get(ProductFileKeys.EXPOSURE_TIME, 0.0))
        i0_photons_per_count = float(h5_file.attrs.get(ProductFileKeys.I0_PHOTONS_PER_COUNT, 0.0))
        mass_attenuation_m2_per_kg = float(h5_file.attrs.get(ProductFileKeys.MASS_ATTENUATION, 0.0))
        tomography_angle_deg = float(h5_file.attrs.get(ProductFileKeys.TOMOGRAPHY_ANGLE, 0.0))
        tilt_angle_deg = float(h5_file.attrs.get(ProductFileKeys.TILT_ANGLE, 0.0))
        focus_object_distance_m = float(
            h5_file.attrs.get(ProductFileKeys.FOCUS_OBJECT_DISTANCE, 0.0)
        )
        exit_wave_propagation = read_exit_wave_propagation(h5_file)

        polarization: Polarization | None = None
        if ProductFileKeys.POLARIZATION in h5_file.attrs:
            polarization = parse_polarization(h5_file.attrs[ProductFileKeys.POLARIZATION], file)

        scattering_geometry = ScatteringGeometry(
            two_theta_deg=float(h5_file.attrs.get(ProductFileKeys.TWO_THETA, 0.0)),
            detector_gamma_deg=float(h5_file.attrs.get(ProductFileKeys.DETECTOR_GAMMA, 0.0)),
            incidence_angle_deg=float(h5_file.attrs.get(ProductFileKeys.INCIDENCE_ANGLE, 90.0)),
        )

        metadata = ProductMetadata(
            name=name,
            comments=comments,
            detector_distance_m=float(h5_file.attrs[ProductFileKeys.DETECTOR_OBJECT_DISTANCE]),
            photon_energy_eV=read_photon_energy_eV(h5_file),
            probe_photon_count=probe_photon_count,
            exposure_time_s=exposure_time_s,
            mass_attenuation_m2_per_kg=mass_attenuation_m2_per_kg,
            tomography_angle_deg=tomography_angle_deg,
            focus_object_distance_m=focus_object_distance_m,
            tilt_angle_deg=tilt_angle_deg,
            polarization=polarization,
            exit_wave_propagation=exit_wave_propagation,
            i0_photons_per_count=i0_photons_per_count,
            scattering_geometry=scattering_geometry,
        )

        h5_object = h5_file[ProductFileKeys.OBJECT_ARRAY]

        if not isinstance(h5_object, h5py.Dataset):
            raise ValueError('Object array is not a dataset!')

        object_pixel_geometry = PixelGeometry(
            width_m=float(h5_object.attrs[ProductFileKeys.OBJECT_PIXEL_WIDTH]),
            height_m=float(h5_object.attrs[ProductFileKeys.OBJECT_PIXEL_HEIGHT]),
        )
        object_center = ObjectCenter(
            x_m=float(h5_object.attrs[ProductFileKeys.OBJECT_CENTER_X]),
            y_m=float(h5_object.attrs[ProductFileKeys.OBJECT_CENTER_Y]),
        )

        try:
            h5_object_layer_spacing = h5_file[ProductFileKeys.OBJECT_LAYER_SPACING]
        except KeyError:
            logger.debug('Object layer spacing not found.')
            layer_spacing_m = []
        else:
            if isinstance(h5_object_layer_spacing, h5py.Dataset):
                layer_spacing_m = h5_object_layer_spacing[()]
            else:
                raise ValueError('Object layer spacing is not a dataset!')

        object_ = Object(
            array=h5_object[()],
            pixel_geometry=object_pixel_geometry,
            center=object_center,
            layer_spacing_m=layer_spacing_m,
        )

        h5_probe = h5_file[ProductFileKeys.PROBE_ARRAY]

        if not isinstance(h5_probe, h5py.Dataset):
            raise ValueError('Probe array is not a dataset!')

        probe_pixel_geometry = PixelGeometry(
            width_m=float(
                h5_probe.attrs.get(ProductFileKeys.PROBE_PIXEL_WIDTH, object_pixel_geometry.width_m)
            ),
            height_m=float(
                h5_probe.attrs.get(
                    ProductFileKeys.PROBE_PIXEL_HEIGHT, object_pixel_geometry.height_m
                )
            ),
        )

        try:
            h5_opr_weights = h5_file[ProductFileKeys.OPR_WEIGHTS]
        except KeyError:
            logger.debug('OPR weights not found.')
            opr_weights = None
        else:
            if isinstance(h5_opr_weights, h5py.Dataset):
                opr_weights = h5_opr_weights[()]
            else:
                raise ValueError('OPR weights is not a dataset!')

        probe = ProbeEnsemble(
            array=h5_probe[()],
            opr_weights=opr_weights,
            pixel_geometry=probe_pixel_geometry,
        )

        h5_position_indexes = h5_file[ProductFileKeys.PROBE_POSITION_INDEXES]

        if not isinstance(h5_position_indexes, h5py.Dataset):
            raise ValueError('Probe position indexes is not a dataset!')

        h5_position_x = h5_file[ProductFileKeys.PROBE_POSITION_X]

        if not isinstance(h5_position_x, h5py.Dataset):
            raise ValueError('Probe position X is not a dataset!')

        h5_position_y = h5_file[ProductFileKeys.PROBE_POSITION_Y]

        if not isinstance(h5_position_y, h5py.Dataset):
            raise ValueError('Probe position Y is not a dataset!')

        # The all-or-nothing invariant on ProbePositionSequence means save_product only
        # writes probe_photon_counts when every position had a count; a present
        # dataset therefore aligns 1:1 with probe_position_indexes and needs no dict.
        i0: RealArrayType | None = None
        h5_i0 = h5_file.get(ProductFileKeys.PROBE_PHOTON_COUNTS)
        if isinstance(h5_i0, h5py.Dataset):
            i0 = h5_i0[()]

        indexes = h5_position_indexes[()]
        xs = h5_position_x[()]
        ys = h5_position_y[()]
        for i, (idx, x_m, y_m) in enumerate(zip(indexes, xs, ys)):
            i0_reading = None if i0 is None else float(i0[i])
            point = ProbePosition(idx, x_m, y_m, i0=i0_reading)
            point_list.append(point)

        losses: list[LossValue] = []

        try:
            h5_loss_epochs = h5_file[ProductFileKeys.LOSS_EPOCHS]
            h5_loss_values = h5_file[ProductFileKeys.LOSS_VALUES]
        except KeyError:
            logger.debug('Losses not found!')
        else:
            if not isinstance(h5_loss_epochs, h5py.Dataset):
                raise ValueError('Loss epochs are not a dataset!')

            if not isinstance(h5_loss_values, h5py.Dataset):
                raise ValueError('Loss values are not a dataset!')

            for epoch, value in zip(h5_loss_epochs[()], h5_loss_values[()]):
                loss = LossValue(epoch, value)
                losses.append(loss)

    return Product(
        metadata=metadata,
        probe_positions=ProbePositionSequence(point_list),
        probes=probe,
        object_=object_,
        losses=losses,
    )


def save_product(file: Path, product: Product) -> None:
    """Write a data product to an HDF5 file."""
    position_indexes = product.probe_positions.get_indexes()
    position_x_m = product.probe_positions.get_coordinates_x_m()
    position_y_m = product.probe_positions.get_coordinates_y_m()
    i0 = product.probe_positions.get_i0()

    with h5py.File(file, 'w') as h5_file:
        metadata = product.metadata
        h5_file.attrs[ProductFileKeys.NAME] = metadata.name
        h5_file.attrs[ProductFileKeys.COMMENTS] = metadata.comments
        h5_file.attrs[ProductFileKeys.DETECTOR_OBJECT_DISTANCE] = metadata.detector_distance_m
        h5_file.attrs[ProductFileKeys.PHOTON_ENERGY] = metadata.photon_energy_eV
        h5_file.attrs[ProductFileKeys.PROBE_PHOTON_COUNT] = metadata.probe_photon_count
        h5_file.attrs[ProductFileKeys.EXPOSURE_TIME] = metadata.exposure_time_s
        h5_file.attrs[ProductFileKeys.MASS_ATTENUATION] = metadata.mass_attenuation_m2_per_kg
        h5_file.attrs[ProductFileKeys.TOMOGRAPHY_ANGLE] = metadata.tomography_angle_deg
        h5_file.attrs[ProductFileKeys.FOCUS_OBJECT_DISTANCE] = metadata.focus_object_distance_m
        h5_file.attrs[ProductFileKeys.TILT_ANGLE] = metadata.tilt_angle_deg
        h5_file.attrs[ProductFileKeys.EXIT_WAVE_PROPAGATION] = metadata.exit_wave_propagation.value
        h5_file.attrs[ProductFileKeys.I0_PHOTONS_PER_COUNT] = metadata.i0_photons_per_count
        scattering_geometry = metadata.scattering_geometry
        h5_file.attrs[ProductFileKeys.TWO_THETA] = scattering_geometry.two_theta_deg
        h5_file.attrs[ProductFileKeys.DETECTOR_GAMMA] = scattering_geometry.detector_gamma_deg
        h5_file.attrs[ProductFileKeys.INCIDENCE_ANGLE] = scattering_geometry.incidence_angle_deg
        if metadata.polarization is not None:
            h5_file.attrs[ProductFileKeys.POLARIZATION] = metadata.polarization.value

        h5_file.create_dataset(ProductFileKeys.PROBE_POSITION_INDEXES, data=position_indexes)
        h5_file.create_dataset(ProductFileKeys.PROBE_POSITION_X, data=position_x_m)
        h5_file.create_dataset(ProductFileKeys.PROBE_POSITION_Y, data=position_y_m)
        if i0 is not None:
            h5_file.create_dataset(
                ProductFileKeys.PROBE_PHOTON_COUNTS,
                data=i0,
            )

        probe = product.probes
        h5_probe = h5_file.create_dataset(ProductFileKeys.PROBE_ARRAY, data=probe.get_array())

        try:
            opr_weights = probe.get_opr_weights()
        except ValueError:
            pass
        else:
            h5_file.create_dataset(ProductFileKeys.OPR_WEIGHTS, data=opr_weights)

        probe_pixel_geometry = probe.get_pixel_geometry()
        h5_probe.attrs[ProductFileKeys.PROBE_PIXEL_WIDTH] = probe_pixel_geometry.width_m
        h5_probe.attrs[ProductFileKeys.PROBE_PIXEL_HEIGHT] = probe_pixel_geometry.height_m

        object_ = product.object_
        object_geometry = object_.get_geometry()
        h5_object = h5_file.create_dataset(ProductFileKeys.OBJECT_ARRAY, data=object_.get_array())
        h5_object.attrs[ProductFileKeys.OBJECT_CENTER_X] = object_geometry.center_x_m
        h5_object.attrs[ProductFileKeys.OBJECT_CENTER_Y] = object_geometry.center_y_m
        h5_object.attrs[ProductFileKeys.OBJECT_PIXEL_WIDTH] = object_geometry.pixel_width_m
        h5_object.attrs[ProductFileKeys.OBJECT_PIXEL_HEIGHT] = object_geometry.pixel_height_m
        h5_file.create_dataset(ProductFileKeys.OBJECT_LAYER_SPACING, data=object_.layer_spacing_m)

        loss_epochs: list[int] = []
        loss_values: list[float] = []

        for loss in product.losses:
            loss_epochs.append(loss.epoch)
            loss_values.append(loss.value)

        h5_file.create_dataset(ProductFileKeys.LOSS_EPOCHS, data=loss_epochs)
        h5_file.create_dataset(ProductFileKeys.LOSS_VALUES, data=loss_values)


class FluorescenceFileKeys(StrEnum):
    """HDF5 paths for the primary XRF-Maps NNLS layout used by :func:`save_fluorescence_data`."""

    COUNTS_PER_SECOND = '/MAPS/XRF_Analyzed/NNLS/Counts_Per_Sec'
    CHANNEL_NAMES = '/MAPS/XRF_Analyzed/NNLS/Channel_Names'


_FLUORESCENCE_LOAD_PATHS: tuple[tuple[str, str], ...] = (
    (FluorescenceFileKeys.COUNTS_PER_SECOND, FluorescenceFileKeys.CHANNEL_NAMES),
    ('/MAPS/XRF_Analyzed/Fitted/Counts_Per_Sec', '/MAPS/XRF_Analyzed/Fitted/Channel_Names'),
    ('/MAPS/XRF_fits', '/MAPS/channel_names'),
)


def _locate_fluorescence_datasets(h5_file: h5py.File) -> tuple[h5py.Dataset, h5py.Dataset]:
    for cps_path, names_path in _FLUORESCENCE_LOAD_PATHS:
        cps = h5_file.get(cps_path)
        names = h5_file.get(names_path)
        if isinstance(cps, h5py.Dataset) and isinstance(names, h5py.Dataset):
            return cps, names

    tried = ', '.join(cps for cps, _ in _FLUORESCENCE_LOAD_PATHS)
    raise KeyError(f'No known fluorescence layout in file (tried: {tried}).')


def _split_h5_path(data_path: str) -> tuple[str, str]:
    stripped = data_path.strip('/')
    parts = stripped.rsplit('/', 1)
    if len(parts) == 1:
        return '/', parts[0]
    return '/' + parts[0], parts[1]


def load_fluorescence_data(file: Path) -> FluorescenceDataset:
    """Load a fluorescence dataset from an XRF-Maps HDF5 file.

    Recognises the v10 NNLS layout (``/MAPS/XRF_Analyzed/NNLS/...``, preferred),
    the v10 iterative-matrix-fitting layout (``/MAPS/XRF_Analyzed/Fitted/...``),
    and the legacy v9 layout (``/MAPS/XRF_fits`` + ``/MAPS/channel_names``).
    """
    element_maps: list[ElementMap] = []

    with h5py.File(file, 'r') as h5_file:
        h5_counts_per_second, h5_channel_names = _locate_fluorescence_datasets(h5_file)

        counts_per_second = h5_counts_per_second[...]
        channel_names = h5_channel_names[...]

        for bname, cps in zip(channel_names, counts_per_second):
            if isinstance(bname, bytes):
                name = bname.decode('utf-8', errors='replace')
            else:
                name = str(bname)
            element_maps.append(ElementMap(name, cps))

        counts_per_second_path = h5_counts_per_second.name
        channel_names_path = h5_channel_names.name

    return FluorescenceDataset(
        _element_maps=element_maps,
        counts_per_second_path=counts_per_second_path,
        channel_names_path=channel_names_path,
    )


def save_fluorescence_data(file: Path, dataset: FluorescenceDataset) -> None:
    """Write a fluorescence dataset to an HDF5 file at the paths the dataset carries."""
    counts_group_path, counts_ds_name = _split_h5_path(dataset.counts_per_second_path)
    names_group_path, names_ds_name = _split_h5_path(dataset.channel_names_path)

    channel_names = [emap.name for emap in dataset]
    counts_per_second = [emap.counts_per_second for emap in dataset]

    with h5py.File(file, 'w') as h5_file:
        counts_group = h5_file.require_group(counts_group_path)
        counts_group.create_dataset(counts_ds_name, data=numpy.stack(counts_per_second))
        names_group = h5_file.require_group(names_group_path)
        names_group.create_dataset(names_ds_name, data=channel_names, dtype='S256')
