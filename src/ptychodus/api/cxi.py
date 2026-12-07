"""Reading and writing CXI (Coherent X-ray Imaging, version 1.6) files.

A CXI translation is the sample's offset from the beam in a right-handed frame with y up
and z downstream, and images follow CXI's default detector orientation, whose rows step
towards -y and columns towards -x. Under that orientation the translation equals the probe
position in ptychodus coordinates, so positions are written and read without a sign change.
"""

from __future__ import annotations
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import IntFlag, StrEnum
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import cast, TypeVar
import logging
import re
import warnings

import h5py
import numpy

from .constants import (
    ELECTRON_VOLT_J,
    energy_eV_to_J,
    energy_eV_to_wavelength_m,
    energy_J_to_eV,
    wavelength_m_to_energy_eV,
)
from .diffraction import (
    BadPixels,
    BeamCenter,
    DetectorBackground,
    DiffractionDataset,
    DiffractionIndexes,
    DiffractionMetadata,
    DiffractionPatterns,
    FlatField,
    PixelMap,
)
from .typing import AnyArrayType, ComplexArrayType, NumberArrayType, RealArrayType
from .preprocess.diffraction import inpaint_bad_pixels, zero_bad_pixels
from .geometry import ImageExtent, PixelGeometry
from .io import parse_exit_wave_propagation, parse_polarization
from .object import Object, ObjectCenter
from .probe import ProbeEnsemble
from .probe_positions import (
    ProbePositionSequence,
    ProbePosition,
    calculate_probe_positions_geometry,
)
from .product import LossValue, Product, ProductMetadata
from .propagate import (
    compute_detector_pixel_geometry,
    compute_object_plane_pixel_geometry,
)
from .reconstruct import ReconstructInput
from .scattering.geometry import ScatteringGeometry

__all__ = [
    'CXIDiffractionContents',
    'CXIFileKeys',
    'CXIPixelMask',
    'CXIVariant',
    'load_cxi_background',
    'load_cxi_bad_pixels',
    'load_cxi_diffraction_contents',
    'load_cxi_flat_field',
    'load_cxi_product',
    'save_cxi_diffraction',
    'save_cxi_product',
    'save_cxi_reconstruct_input',
]

_T = TypeVar('_T')

logger = logging.getLogger(__name__)


def _repair_bad_pixels(
    parameters: ReconstructInput, *, inpaint: bool
) -> tuple[DiffractionPatterns, BadPixels]:
    """Repair the patterns, and return them with the mask saying which pixels were filled.

    An absent mask becomes an all-False one, so a writer always has a mask to store.
    """
    patterns = parameters.diffraction_patterns
    bad_pixels = parameters.bad_pixels

    if bad_pixels is None:
        bad_pixels = numpy.zeros(patterns.shape[1:], dtype=bool)

    repaired = (
        inpaint_bad_pixels(patterns, bad_pixels)
        if inpaint
        else zero_bad_pixels(patterns, bad_pixels)
    )

    return repaired, bad_pixels


class CXIVariant(StrEnum):
    """Layout written for the reconstruction and detector fields a CXI file leaves open.

    Every variant stores translations, energies and detector geometry identically, and
    every variant keeps what ptychodus needs to read its own file back exactly in the
    ``ptychodus`` group of the entry. They differ in where the object, probe and
    detector corrections go, so the file suits the program that will read it.
    """

    STANDARD = 'standard'
    """Strict CXI 1.6: object and probe in titled ``image_N`` groups."""
    SHARP = 'sharp'
    """SHARP's layout: object in ``image_1``, probe in its ``process_1/final_illumination``."""
    CDTOOLS = 'cdtools'
    """cdtools' raw-data layout: adds ``source_1/wavelength`` and ``detector_1/qe_mask``."""


class CXIFileKeys(StrEnum):
    """HDF5 paths ptychodus writes in a CXI file.

    Keys starting with ``/`` are relative to the file root; the rest are relative to
    the entry group (``/entry_1`` when written), and ``entry[key]`` resolves both.
    Names without a slash past the image keys are members of an ``image_N`` group.
    """

    CXI_VERSION = '/cxi_version'
    NUMBER_OF_ENTRIES = '/number_of_entries'

    TITLE = 'title'
    EXPERIMENT_DESCRIPTION = 'experiment_description'
    PROGRAM_NAME = 'program_name'

    SOURCE = 'instrument_1/source_1'
    SOURCE_ENERGY = 'instrument_1/source_1/energy'
    SOURCE_WAVELENGTH = 'instrument_1/source_1/wavelength'
    SOURCE_ILLUMINATION = 'instrument_1/source_1/illumination'

    DETECTOR = 'instrument_1/detector_1'
    DETECTOR_DATA = 'instrument_1/detector_1/data'
    DETECTOR_DISTANCE = 'instrument_1/detector_1/distance'
    DETECTOR_X_PIXEL_SIZE = 'instrument_1/detector_1/x_pixel_size'
    DETECTOR_Y_PIXEL_SIZE = 'instrument_1/detector_1/y_pixel_size'
    DETECTOR_BASIS_VECTORS = 'instrument_1/detector_1/basis_vectors'
    DETECTOR_CORNER_POSITION = 'instrument_1/detector_1/corner_position'
    DETECTOR_MASK = 'instrument_1/detector_1/mask'
    DETECTOR_TRANSLATION = 'instrument_1/detector_1/translation'
    DETECTOR_DATA_DARK = 'instrument_1/detector_1/data_dark'
    DETECTOR_QE_MASK = 'instrument_1/detector_1/qe_mask'

    SAMPLE_NAME = 'sample_1/name'
    SAMPLE_TRANSLATION = 'sample_1/geometry_1/translation'

    DATA_1 = 'data_1'
    DATA_1_DATA = 'data_1/data'
    DATA_1_TRANSLATION = 'data_1/translation'
    DATA_2_DATA = 'data_2/data'

    IMAGE_1 = 'image_1'
    IMAGE_2 = 'image_2'
    FINAL_ILLUMINATION = 'image_1/process_1/final_illumination'

    IMAGE_DATA = 'data'
    IMAGE_DATA_TYPE = 'data_type'
    IMAGE_DATA_SPACE = 'data_space'
    IMAGE_DIMENSIONALITY = 'dimensionality'
    IMAGE_SIZE = 'image_size'
    IMAGE_PROCESS = 'process_1'
    IMAGE_MODE = 'mode'
    IMAGE_LAYER = 'layer'
    PROCESS_PROGRAM = 'program'
    PROCESS_VERSION = 'version'
    PROCESS_DATE = 'date'

    PTYCHODUS = 'ptychodus'
    LAYOUT_VERSION = 'layout_version'
    VARIANT = 'variant'
    DIFFRACTION_INDEXES = 'ptychodus/diffraction_indexes'
    FLAT_FIELD = 'ptychodus/flat_field'
    PROBE_POSITION_INDEXES = 'ptychodus/probe_position_indexes'
    PROBE_PHOTON_COUNTS = 'ptychodus/probe_photon_counts'
    PROBE = 'ptychodus/probe'
    PROBE_PIXEL_WIDTH = 'ptychodus/probe_pixel_width_m'
    PROBE_PIXEL_HEIGHT = 'ptychodus/probe_pixel_height_m'
    PROBE_OPR_MODES = 'ptychodus/probe_opr_modes'
    OPR_WEIGHTS = 'ptychodus/opr_weights'
    OBJECT = 'ptychodus/object'
    OBJECT_PIXEL_WIDTH = 'ptychodus/object_pixel_width_m'
    OBJECT_PIXEL_HEIGHT = 'ptychodus/object_pixel_height_m'
    OBJECT_CENTER_X = 'ptychodus/object_center_x_m'
    OBJECT_CENTER_Y = 'ptychodus/object_center_y_m'
    OBJECT_LAYER_SPACING = 'ptychodus/object_layer_spacing_m'
    LOSS_EPOCHS = 'ptychodus/loss_epochs'
    LOSS_VALUES = 'ptychodus/loss_values'
    PROBE_PHOTON_COUNT = 'ptychodus/probe_photon_count'
    EXPOSURE_TIME = 'ptychodus/exposure_time_s'
    MASS_ATTENUATION = 'ptychodus/mass_attenuation_m2_per_kg'
    TOMOGRAPHY_ANGLE = 'ptychodus/tomography_angle_deg'
    # The APS 4-ID POLAR XMCD sample tilt; not part of the scattering geometry below.
    TILT_ANGLE = 'ptychodus/tilt_angle_deg'
    FOCUS_OBJECT_DISTANCE = 'ptychodus/focus_object_distance_m'
    POLARIZATION = 'ptychodus/polarization'
    EXIT_WAVE_PROPAGATION = 'ptychodus/exit_wave_propagation'
    I0_PHOTONS_PER_COUNT = 'ptychodus/i0_photons_per_count'
    TWO_THETA = 'ptychodus/two_theta_deg'
    DETECTOR_GAMMA = 'ptychodus/detector_gamma_deg'
    INCIDENCE_ANGLE = 'ptychodus/incidence_angle_deg'
    BEAM_CENTER_X = 'ptychodus/beam_center_x_px'
    BEAM_CENTER_Y = 'ptychodus/beam_center_y_px'


class CXIPixelMask(IntFlag):
    """Bits of a CXI detector mask; a pixel with none of them set is good."""

    INVALID = 0x00000001
    """The pixel is invalid (CXI standard)."""
    HAS_SIGNAL = 0x00001000
    """The pixel's signal is above background (CXI standard); informational, not bad."""
    REPAIRED = 0x40000000
    """The value was filled in rather than measured. A high bit, as CXI asks of its users."""


@dataclass(frozen=True)
class CXIDiffractionContents:
    """Where a CXI file keeps its patterns, and everything known about them but the values.

    `data_path` is the absolute HDF5 path of the pattern dataset, so the patterns can
    be read later without holding the file open.
    """

    data_path: str
    indexes: DiffractionIndexes
    bad_pixels: BadPixels | None
    background: DetectorBackground | None
    flat_field: FlatField | None
    metadata: DiffractionMetadata


def _get_or_none(getter: Callable[[], _T]) -> _T | None:
    """Call a getter that raises ValueError for a missing value, mapping that to None."""
    try:
        return getter()
    except ValueError:
        return None


# ---------- CXI reading ----------


def _open_cxi_entry(h5_file: h5py.File, entry: str | None) -> h5py.Group:
    """Return the requested entry, else ``entry_1``, else the lowest-numbered ``entry_N``."""
    if entry is not None:
        group = h5_file.get(entry)

        if not isinstance(group, h5py.Group):
            raise KeyError(f'CXI file has no entry "{entry}".')

        return group

    numbered = sorted(
        (int(name.removeprefix('entry_')), name)
        for name in h5_file
        if re.fullmatch(r'entry_\d+', name) and isinstance(h5_file.get(name), h5py.Group)
    )

    if not numbered:
        raise ValueError('CXI file has no entry_N group.')

    return h5_file[numbered[0][1]]


def _read_cxi_array(group: h5py.Group, key: str) -> AnyArrayType | None:
    item = group.get(key)
    return numpy.asarray(item[()]) if isinstance(item, h5py.Dataset) else None


def _read_cxi_string(group: h5py.Group, key: str) -> str | None:
    item = group.get(key)

    if not isinstance(item, h5py.Dataset):
        return None

    value = item[()]

    if isinstance(value, numpy.ndarray):
        value = value.ravel()[0] if value.size else ''

    if isinstance(value, bytes):
        return value.decode('utf-8', errors='replace')

    return str(value)


def _read_cxi_float(group: h5py.Group, key: str) -> float | None:
    """Read a scalar quantity in SI units, or None when absent or unusable.

    A per-frame array (CXI allows one wherever a value can change during a scan) is
    reduced to its median. A ``units`` attribute naming a common length or energy
    unit is converted; without one the value is taken to be SI, as CXI requires.
    """
    unit_scales = {
        'm': 1.0,
        'mm': 1.0e-3,
        'um': 1.0e-6,
        'µm': 1.0e-6,
        'nm': 1.0e-9,
        'J': 1.0,
        'eV': ELECTRON_VOLT_J,
        'keV': 1.0e3 * ELECTRON_VOLT_J,
    }
    item = group.get(key)

    if not isinstance(item, h5py.Dataset):
        return None

    try:
        values = numpy.asarray(item[()], dtype=numpy.float64)
    except (TypeError, ValueError):
        logger.warning('Ignoring non-numeric %s.', item.name)
        return None

    if values.size == 0 or not numpy.isfinite(values).any():
        return None

    value = numpy.nanmedian(values)
    units = item.attrs.get('units')

    if isinstance(units, bytes):
        units = units.decode('utf-8', errors='replace')

    if units is not None:
        scale = unit_scales.get(str(units).strip())

        if scale is None:
            logger.warning('Ignoring unknown units %r on %s; assuming SI.', units, item.name)
        else:
            value = value * scale

    return float(value)


def _read_cxi_photon_energy_eV(entry: h5py.Group) -> float | None:  # noqa: N802
    """Photon energy from the source, else from the beam, else from a wavelength."""
    for key in (CXIFileKeys.SOURCE_ENERGY, 'instrument_1/beam_1/incident_energy'):
        energy_J = _read_cxi_float(entry, key)  # noqa: N806

        if energy_J is not None and energy_J > 0.0:
            return energy_J_to_eV(energy_J)

    for key in ('instrument_1/beam_1/incident_wavelength', CXIFileKeys.SOURCE_WAVELENGTH):
        wavelength_m = _read_cxi_float(entry, key)

        if wavelength_m is not None and wavelength_m > 0.0:
            return wavelength_m_to_energy_eV(wavelength_m)

    return None


def _read_cxi_scattering_geometry(entry: h5py.Group) -> ScatteringGeometry | None:
    """The scattering geometry the extension group records, or None if it records none."""
    two_theta_deg = _read_cxi_float(entry, CXIFileKeys.TWO_THETA)
    detector_gamma_deg = _read_cxi_float(entry, CXIFileKeys.DETECTOR_GAMMA)
    incidence_angle_deg = _read_cxi_float(entry, CXIFileKeys.INCIDENCE_ANGLE)

    if two_theta_deg is None and detector_gamma_deg is None and incidence_angle_deg is None:
        return None

    return ScatteringGeometry(
        two_theta_deg=0.0 if two_theta_deg is None else two_theta_deg,
        detector_gamma_deg=0.0 if detector_gamma_deg is None else detector_gamma_deg,
        incidence_angle_deg=90.0 if incidence_angle_deg is None else incidence_angle_deg,
    )


def _scattering_geometry_datasets(
    geometry: ScatteringGeometry,
) -> tuple[tuple[CXIFileKeys, float], ...]:
    """The extension datasets that record *geometry*."""
    return (
        (CXIFileKeys.TWO_THETA, geometry.two_theta_deg),
        (CXIFileKeys.DETECTOR_GAMMA, geometry.detector_gamma_deg),
        (CXIFileKeys.INCIDENCE_ANGLE, geometry.incidence_angle_deg),
    )


def _read_cxi_basis_vectors(
    entry: h5py.Group,
) -> RealArrayType | None:
    """Return the detector basis as a (2, 3) array, rows for the slow and fast axes.

    A per-frame stack contributes its first frame, and a basis stored transposed,
    as (3, 2), is turned the right way round; the two shapes cannot be confused.
    """
    basis = _read_cxi_array(entry, CXIFileKeys.DETECTOR_BASIS_VECTORS)

    if basis is None:
        return None

    vectors = basis.astype(numpy.float64)

    if vectors.ndim == 3:
        vectors = vectors[0]

    if vectors.shape == (3, 2):
        vectors = vectors.T

    if vectors.shape != (2, 3) or not numpy.isfinite(vectors).all():
        logger.warning('Ignoring basis_vectors of shape %s.', vectors.shape)
        return None

    return vectors


def _read_cxi_detector_pixel_geometry(entry: h5py.Group) -> PixelGeometry | None:
    """Detector pitch from the pixel sizes, else from the basis vectors."""
    width_m = _read_cxi_float(entry, CXIFileKeys.DETECTOR_X_PIXEL_SIZE)
    height_m = _read_cxi_float(entry, CXIFileKeys.DETECTOR_Y_PIXEL_SIZE)
    basis = _read_cxi_basis_vectors(entry)

    if basis is not None:
        slow_m = float(numpy.linalg.norm(basis[0]))
        fast_m = float(numpy.linalg.norm(basis[1]))

        if slow_m > 0.0 and fast_m > 0.0:
            # CXI's default orientation steps rows towards -y and columns towards -x.
            is_default = numpy.allclose(basis[0] / slow_m, (0, -1, 0), atol=1e-6) and (
                numpy.allclose(basis[1] / fast_m, (-1, 0, 0), atol=1e-6)
            )

            if not is_default:
                logger.warning(
                    'Detector basis_vectors are not in the default orientation; the'
                    ' patterns are read as stored, without reorienting them.'
                )

            width_m = fast_m if width_m is None else width_m
            height_m = slow_m if height_m is None else height_m

    width_m = height_m if width_m is None else width_m
    height_m = width_m if height_m is None else height_m

    if width_m is None or height_m is None or width_m <= 0.0 or height_m <= 0.0:
        return None

    return PixelGeometry(width_m=width_m, height_m=height_m)


def _read_cxi_detector_distance_m(entry: h5py.Group) -> float | None:
    """Detector distance, else the corner position's distance along the detector normal."""
    distance_m = _read_cxi_float(entry, CXIFileKeys.DETECTOR_DISTANCE)

    if distance_m is not None and distance_m > 0.0:
        return distance_m

    corner = _read_cxi_array(entry, CXIFileKeys.DETECTOR_CORNER_POSITION)

    if corner is None:
        return None

    corner = numpy.asarray(corner, dtype=numpy.float64).reshape(-1, 3)[0]
    basis = _read_cxi_basis_vectors(entry)

    if basis is not None:
        normal = numpy.cross(basis[0], basis[1])
        norm = numpy.linalg.norm(normal)

        if norm > 0.0:
            return float(abs(numpy.dot(corner, normal / norm)))

    return float(abs(corner[2]))


def _read_cxi_bad_pixels(
    entry: h5py.Group, extent: ImageExtent | None, *, ignored_mask_bits: int
) -> BadPixels | None:
    """Read the detector mask as bad pixels: any bit outside `ignored_mask_bits` is bad.

    A per-frame mask is combined so a pixel bad in any frame is bad. A mask that does
    not match `extent` is ignored with a warning.
    """
    mask = _read_cxi_array(entry, CXIFileKeys.DETECTOR_MASK)

    if mask is None:
        return None

    # Widen first: narrow signed masks cannot represent the complement of a high bit.
    bad_pixels = (mask.astype(numpy.int64) & ~int(ignored_mask_bits)) != 0

    if bad_pixels.ndim == 3:
        bad_pixels = bad_pixels.any(axis=0)

    if bad_pixels.ndim != 2 or (extent is not None and bad_pixels.shape != extent.get_shape()):
        logger.warning('Ignoring a detector mask of shape %s.', mask.shape)
        return None

    return bad_pixels


def _read_cxi_pixel_map(
    entry: h5py.Group, keys: Sequence[str], extent: ImageExtent | None
) -> PixelMap | None:
    """Read the first map found under `keys`, averaging a stack over its leading axes."""
    for key in keys:
        pixel_map = _read_cxi_array(entry, key)

        if pixel_map is None:
            continue

        values = pixel_map.astype(numpy.float64)

        if values.ndim > 2:
            with warnings.catch_warnings():
                # An all-NaN pixel stays NaN, which marks it bad downstream.
                warnings.simplefilter('ignore', RuntimeWarning)
                values = numpy.nanmean(values.reshape(-1, *values.shape[-2:]), axis=0)

        if values.ndim != 2 or (extent is not None and values.shape != extent.get_shape()):
            logger.warning('Ignoring %s of shape %s.', key, values.shape)
            return None

        return cast(PixelMap, values)

    return None


def _read_cxi_background(
    entry: h5py.Group, extent: ImageExtent | None
) -> DetectorBackground | None:
    return _read_cxi_pixel_map(entry, (CXIFileKeys.DETECTOR_DATA_DARK,), extent)


def _read_cxi_flat_field(entry: h5py.Group, extent: ImageExtent | None) -> FlatField | None:
    return _read_cxi_pixel_map(
        entry, (CXIFileKeys.FLAT_FIELD, CXIFileKeys.DETECTOR_QE_MASK), extent
    )


def _find_cxi_patterns(entry: h5py.Group) -> h5py.Dataset:
    for key in (CXIFileKeys.DATA_1_DATA, CXIFileKeys.DETECTOR_DATA):
        item = entry.get(key)

        if isinstance(item, h5py.Dataset) and item.ndim in (2, 3) and item.dtype.kind in 'uif':
            return item

    raise ValueError('CXI entry holds no diffraction patterns in data_1 or detector_1.')


def _read_cxi_diffraction_contents(
    entry: h5py.Group, file_path: Path, *, ignored_mask_bits: int
) -> CXIDiffractionContents:
    patterns = _find_cxi_patterns(entry)
    num_patterns = 1 if patterns.ndim == 2 else patterns.shape[0]
    height_px, width_px = patterns.shape[-2:]
    extent = ImageExtent(width_px=width_px, height_px=height_px)

    indexes = numpy.arange(num_patterns)
    stored_indexes = _read_cxi_array(entry, CXIFileKeys.DIFFRACTION_INDEXES)

    if stored_indexes is not None:
        if stored_indexes.shape == (num_patterns,):
            indexes = stored_indexes.astype(numpy.intp)
        else:
            logger.warning('Ignoring %d stored pattern indexes.', stored_indexes.size)

    probe_photon_count = _read_cxi_float(entry, CXIFileKeys.PROBE_PHOTON_COUNT)
    beam_center_x = _read_cxi_float(entry, CXIFileKeys.BEAM_CENTER_X)
    beam_center_y = _read_cxi_float(entry, CXIFileKeys.BEAM_CENTER_Y)
    raw_polarization = _read_cxi_string(entry, CXIFileKeys.POLARIZATION)
    # SAMPLE_NAME leads because that is the field; TITLE is the alternative spelling
    # the product reader already treats as interchangeable with it.
    sample_name = _read_cxi_string(entry, CXIFileKeys.SAMPLE_NAME) or _read_cxi_string(
        entry, CXIFileKeys.TITLE
    )

    metadata = DiffractionMetadata(
        num_patterns_per_array=[num_patterns],
        pattern_dtype=patterns.dtype,
        detector_extent=extent,
        detector_distance_m=_read_cxi_detector_distance_m(entry),
        detector_pixel_geometry=_read_cxi_detector_pixel_geometry(entry),
        beam_center=(
            None
            if beam_center_x is None or beam_center_y is None
            else BeamCenter(x_px=int(beam_center_x), y_px=int(beam_center_y))
        ),
        photon_energy_eV=_read_cxi_photon_energy_eV(entry),
        probe_photon_count=None if probe_photon_count is None else int(probe_photon_count),
        exposure_time_s=_read_cxi_float(entry, CXIFileKeys.EXPOSURE_TIME),
        tomography_angle_deg=_read_cxi_float(entry, CXIFileKeys.TOMOGRAPHY_ANGLE),
        tilt_angle_deg=_read_cxi_float(entry, CXIFileKeys.TILT_ANGLE),
        polarization=(
            None if raw_polarization is None else parse_polarization(raw_polarization, file_path)
        ),
        sample_name=sample_name or None,
        file_path=file_path,
        scattering_geometry=_read_cxi_scattering_geometry(entry),
    )

    if 'instrument_1/detector_1/data_white' in entry:
        logger.debug('Ignoring detector_1/data_white, which ptychodus has no use for.')

    return CXIDiffractionContents(
        data_path=patterns.name,
        indexes=indexes,
        bad_pixels=_read_cxi_bad_pixels(entry, extent, ignored_mask_bits=ignored_mask_bits),
        background=_read_cxi_background(entry, extent),
        flat_field=_read_cxi_flat_field(entry, extent),
        metadata=metadata,
    )


def load_cxi_diffraction_contents(
    file_path: Path,
    *,
    entry: str | None = None,
    ignored_mask_bits: int = CXIPixelMask.HAS_SIGNAL,
) -> CXIDiffractionContents:
    """Read everything about a CXI file's diffraction patterns except the pattern values.

    Patterns come from ``data_1/data``, else ``detector_1/data``. Detector geometry
    comes from the pixel sizes or basis vectors, the distance from ``distance`` or
    the corner position, and the energy from the source or beam. The mask marks a
    pixel bad when any of its bits outside `ignored_mask_bits` is set. The background
    comes from ``data_dark`` and the flat-field response from ``ptychodus/flat_field``
    or ``qe_mask``. `entry` selects an entry; by default ``entry_1``.
    """
    with h5py.File(file_path, 'r') as h5_file:
        group = _open_cxi_entry(h5_file, entry)
        return _read_cxi_diffraction_contents(group, file_path, ignored_mask_bits=ignored_mask_bits)


def load_cxi_bad_pixels(
    file_path: Path,
    *,
    entry: str | None = None,
    ignored_mask_bits: int = CXIPixelMask.HAS_SIGNAL,
) -> BadPixels:
    """Read the detector mask of a CXI file, which may hold nothing else.

    Raises ValueError when the file has no mask.
    """
    with h5py.File(file_path, 'r') as h5_file:
        group = _open_cxi_entry(h5_file, entry)
        bad_pixels = _read_cxi_bad_pixels(group, None, ignored_mask_bits=ignored_mask_bits)

    if bad_pixels is None:
        raise ValueError(f'"{file_path}" has no usable detector mask.')

    return bad_pixels


def load_cxi_background(file_path: Path, *, entry: str | None = None) -> DetectorBackground:
    """Read the detector background (``data_dark``) of a CXI file; ValueError if absent."""
    with h5py.File(file_path, 'r') as h5_file:
        background = _read_cxi_background(_open_cxi_entry(h5_file, entry), None)

    if background is None:
        raise ValueError(f'"{file_path}" has no detector background.')

    return background


def load_cxi_flat_field(file_path: Path, *, entry: str | None = None) -> FlatField:
    """Read the flat-field response of a CXI file; ValueError if absent."""
    with h5py.File(file_path, 'r') as h5_file:
        flat_field = _read_cxi_flat_field(_open_cxi_entry(h5_file, entry), None)

    if flat_field is None:
        raise ValueError(f'"{file_path}" has no flat field.')

    return flat_field


def _read_cxi_probe_positions(entry: h5py.Group) -> ProbePositionSequence:
    translation = None

    for key in (
        CXIFileKeys.SAMPLE_TRANSLATION,
        CXIFileKeys.DATA_1_TRANSLATION,
        CXIFileKeys.DETECTOR_TRANSLATION,
    ):
        translation = _read_cxi_array(entry, key)

        if translation is not None:
            break

    if translation is None:
        logger.warning('CXI entry has no translations; returning no probe positions.')
        return ProbePositionSequence()

    translation = translation.astype(numpy.float64)

    if translation.ndim != 2 or translation.shape[1] not in (2, 3):
        raise ValueError(f'Translations must have shape (N, 2) or (N, 3); got {translation.shape}.')

    num_positions = translation.shape[0]
    indexes = numpy.arange(num_positions)
    stored_indexes = _read_cxi_array(entry, CXIFileKeys.PROBE_POSITION_INDEXES)

    if stored_indexes is not None:
        if stored_indexes.shape == (num_positions,):
            indexes = stored_indexes.astype(numpy.intp)
        else:
            logger.warning('Ignoring %d stored position indexes.', stored_indexes.size)

    i0 = _read_cxi_array(entry, CXIFileKeys.PROBE_PHOTON_COUNTS)

    if i0 is not None and i0.shape != (num_positions,):
        logger.warning('Ignoring %d stored I0 readings.', i0.size)
        i0 = None

    return ProbePositionSequence(
        [
            ProbePosition(
                int(index),
                float(x_m),
                float(y_m),
                None if i0 is None else float(i0[number]),
            )
            for number, (index, x_m, y_m) in enumerate(
                zip(indexes, translation[:, 0], translation[:, 1])
            )
        ]
    )


def _as_complex_image(array: AnyArrayType, name: str) -> ComplexArrayType:
    if numpy.iscomplexobj(array):
        return cast(ComplexArrayType, array)

    logger.warning('%s is real-valued; reading it as a complex image with no phase.', name)
    return array.astype(numpy.complex64)


def _find_titled_cxi_images(entry: h5py.Group) -> dict[str, h5py.Group]:
    """Map each ``image_N`` group's lowercase title to the group; untitled ones key ''."""
    images: dict[str, h5py.Group] = {}

    for name in sorted(entry, key=lambda text: (len(text), text)):
        group = entry.get(name)

        if re.fullmatch(r'image_\d+', name) and isinstance(group, h5py.Group):
            title = (_read_cxi_string(group, CXIFileKeys.TITLE) or '').strip().lower()
            images.setdefault(title, group)

    return images


def _image_pixel_geometry(group: h5py.Group, shape: tuple[int, ...]) -> PixelGeometry | None:
    image_size = _read_cxi_array(group, CXIFileKeys.IMAGE_SIZE)

    if image_size is None or image_size.size < 2 or len(shape) < 2:
        return None

    width_m = float(image_size.ravel()[0]) / shape[-1]
    height_m = float(image_size.ravel()[1]) / shape[-2]
    return PixelGeometry(width_m, height_m) if width_m > 0.0 and height_m > 0.0 else None


def _read_extension_pixel_geometry(
    entry: h5py.Group, width_key: str, height_key: str
) -> PixelGeometry | None:
    width_m = _read_cxi_float(entry, width_key)
    height_m = _read_cxi_float(entry, height_key)

    if width_m is None or height_m is None or width_m <= 0.0 or height_m <= 0.0:
        return None

    return PixelGeometry(width_m, height_m)


def _read_cxi_float_or_zero(group: h5py.Group, key: str) -> float:
    """:func:`_read_cxi_float`, with zero where the quantity is absent or unusable."""
    value = _read_cxi_float(group, key)
    return 0.0 if value is None else value


def _read_cxi_product_metadata(entry: h5py.Group, file_path: Path) -> ProductMetadata:
    name = (
        _read_cxi_string(entry, CXIFileKeys.TITLE)
        or _read_cxi_string(entry, CXIFileKeys.SAMPLE_NAME)
        or file_path.stem
    )
    detector_distance_m = _read_cxi_detector_distance_m(entry)
    photon_energy_eV = _read_cxi_photon_energy_eV(entry)  # noqa: N806

    if detector_distance_m is None:
        logger.warning('%s records no detector distance; using 0.', file_path)

    if photon_energy_eV is None:
        logger.warning('%s records no photon energy; using 0.', file_path)

    raw_polarization = _read_cxi_string(entry, CXIFileKeys.POLARIZATION)
    # The pre-rename far-field flag, read only as a fallback and never written.
    legacy_far_field = _read_cxi_array(entry, 'ptychodus/far_field')

    return ProductMetadata(
        name=name,
        comments=_read_cxi_string(entry, CXIFileKeys.EXPERIMENT_DESCRIPTION) or '',
        detector_distance_m=0.0 if detector_distance_m is None else detector_distance_m,
        photon_energy_eV=0.0 if photon_energy_eV is None else photon_energy_eV,
        probe_photon_count=_read_cxi_float_or_zero(entry, CXIFileKeys.PROBE_PHOTON_COUNT),
        exposure_time_s=_read_cxi_float_or_zero(entry, CXIFileKeys.EXPOSURE_TIME),
        mass_attenuation_m2_per_kg=_read_cxi_float_or_zero(entry, CXIFileKeys.MASS_ATTENUATION),
        tomography_angle_deg=_read_cxi_float_or_zero(entry, CXIFileKeys.TOMOGRAPHY_ANGLE),
        focus_object_distance_m=_read_cxi_float_or_zero(entry, CXIFileKeys.FOCUS_OBJECT_DISTANCE),
        tilt_angle_deg=_read_cxi_float_or_zero(entry, CXIFileKeys.TILT_ANGLE),
        polarization=(
            None if raw_polarization is None else parse_polarization(raw_polarization, file_path)
        ),
        exit_wave_propagation=parse_exit_wave_propagation(
            _read_cxi_string(entry, CXIFileKeys.EXIT_WAVE_PROPAGATION),
            legacy_far_field,
            file_path,
        ),
        i0_photons_per_count=_read_cxi_float_or_zero(entry, CXIFileKeys.I0_PHOTONS_PER_COUNT),
        scattering_geometry=_read_cxi_scattering_geometry(entry) or ScatteringGeometry(),
    )


def _compute_sample_plane_pixel_geometry(
    entry: h5py.Group, metadata: ProductMetadata, shape: tuple[int, ...]
) -> PixelGeometry | None:
    """The object-plane pitch implied by the detector pitch, energy and distance."""
    detector_pixel_geometry = _read_cxi_detector_pixel_geometry(entry)

    if detector_pixel_geometry is None or len(shape) < 2:
        return None

    if not metadata.exit_wave_propagation.is_near_field and (
        metadata.photon_energy_eV <= 0.0 or metadata.detector_distance_m <= 0.0
    ):
        return None

    return compute_object_plane_pixel_geometry(
        detector_pixel_geometry,
        ImageExtent(width_px=shape[-1], height_px=shape[-2]),
        exit_wave_propagation=metadata.exit_wave_propagation,
        wavelength_m=metadata.photon_wavelength_m,
        detector_distance_m=metadata.detector_distance_m,
        magnification=metadata.magnification,
    )


def _read_cxi_probe(
    entry: h5py.Group,
    images: dict[str, h5py.Group],
    metadata: ProductMetadata,
    num_positions: int,
) -> ProbeEnsemble:
    probe_group: h5py.Group | None = None
    array = _read_cxi_array(entry, CXIFileKeys.PROBE)

    if array is None and 'probe' in images:
        probe_group = images['probe']
        array = _read_cxi_array(probe_group, CXIFileKeys.IMAGE_DATA)
        opr_modes = _read_cxi_array(entry, CXIFileKeys.PROBE_OPR_MODES)

        if array is not None and opr_modes is not None:
            modes = array if array.ndim == 3 else array[numpy.newaxis, ...]

            if opr_modes.shape[1:] == modes.shape:
                array = numpy.concatenate((modes[numpy.newaxis, ...], opr_modes))
            else:
                logger.warning('Ignoring OPR modes of shape %s.', opr_modes.shape)

    for key in (CXIFileKeys.FINAL_ILLUMINATION, CXIFileKeys.SOURCE_ILLUMINATION):
        if array is None:
            array = _read_cxi_array(entry, key)

    if array is None:
        return ProbeEnsemble(None, None, None)

    array = _as_complex_image(array, 'Probe')
    opr_weights = _read_cxi_array(entry, CXIFileKeys.OPR_WEIGHTS)
    num_coherent_modes = array.shape[0] if array.ndim == 4 else 1

    if opr_weights is not None and opr_weights.shape != (num_positions, num_coherent_modes):
        logger.warning('Ignoring OPR weights of shape %s.', opr_weights.shape)
        opr_weights = None

    pixel_geometry = _read_extension_pixel_geometry(
        entry, CXIFileKeys.PROBE_PIXEL_WIDTH, CXIFileKeys.PROBE_PIXEL_HEIGHT
    )

    if pixel_geometry is None and probe_group is not None:
        pixel_geometry = _image_pixel_geometry(probe_group, array.shape)

    if pixel_geometry is None:
        pixel_geometry = _compute_sample_plane_pixel_geometry(entry, metadata, array.shape)

    return ProbeEnsemble(
        array,
        None if opr_weights is None else opr_weights.astype(numpy.float64),
        pixel_geometry,
    )


def _read_cxi_object(
    entry: h5py.Group,
    images: dict[str, h5py.Group],
    positions: ProbePositionSequence,
    probe_pixel_geometry: PixelGeometry | None,
) -> Object:
    object_group: h5py.Group | None = None
    array = _read_cxi_array(entry, CXIFileKeys.OBJECT)

    if array is None:
        object_group = images.get('object')

        if object_group is None and set(images) == {''}:
            object_group = images['']

        if object_group is not None:
            array = _read_cxi_array(object_group, CXIFileKeys.IMAGE_DATA)

    if array is None:
        array = _read_cxi_array(entry, 'instrument_1/detector_1/initial_image')

    if array is None:
        return Object(None, None, None)

    array = _as_complex_image(array, 'Object')
    num_layers = array.shape[0] if array.ndim == 3 else 1
    layer_spacing = _read_cxi_array(entry, CXIFileKeys.OBJECT_LAYER_SPACING)

    if layer_spacing is None and object_group is not None:
        layer_offsets = _read_cxi_array(object_group, CXIFileKeys.IMAGE_LAYER)

        if layer_offsets is not None:
            layer_spacing = numpy.diff(layer_offsets.astype(numpy.float64))

    layer_spacing_m = [] if layer_spacing is None else [float(v) for v in layer_spacing.ravel()]

    if len(layer_spacing_m) != num_layers - 1:
        if layer_spacing_m or num_layers > 1:
            logger.warning(
                'Object has %d layers but %d layer spacings; using zero spacing.',
                num_layers,
                len(layer_spacing_m),
            )

        layer_spacing_m = [0.0] * (num_layers - 1)

    pixel_geometry = _read_extension_pixel_geometry(
        entry, CXIFileKeys.OBJECT_PIXEL_WIDTH, CXIFileKeys.OBJECT_PIXEL_HEIGHT
    )

    if pixel_geometry is None and object_group is not None:
        pixel_geometry = _image_pixel_geometry(object_group, array.shape)

    if pixel_geometry is None:
        pixel_geometry = probe_pixel_geometry

    center_x_m = _read_cxi_float(entry, CXIFileKeys.OBJECT_CENTER_X)
    center_y_m = _read_cxi_float(entry, CXIFileKeys.OBJECT_CENTER_Y)

    if center_x_m is None or center_y_m is None:
        # Centering the object on the scan keeps every position on it.
        positions_geometry = calculate_probe_positions_geometry(positions)
        center_x_m = 0.0 if positions_geometry is None else positions_geometry.center_x_m
        center_y_m = 0.0 if positions_geometry is None else positions_geometry.center_y_m

    return Object(
        array,
        pixel_geometry,
        ObjectCenter(center_x_m, center_y_m),
        layer_spacing_m,
    )


def _read_cxi_losses(entry: h5py.Group) -> list[LossValue]:
    values = _read_cxi_array(entry, CXIFileKeys.LOSS_VALUES)

    if values is None:
        return []

    values = numpy.atleast_1d(values)
    epochs = _read_cxi_array(entry, CXIFileKeys.LOSS_EPOCHS)

    if epochs is None or numpy.atleast_1d(epochs).shape != values.shape:
        epochs = numpy.arange(values.size)

    return [
        LossValue(int(epoch), float(value))
        for epoch, value in zip(numpy.atleast_1d(epochs), values)
    ]


def load_cxi_product(file_path: Path, *, entry: str | None = None) -> Product:
    """Read a data product (positions, probe, object and metadata) from a CXI file.

    The object comes from the ``image_N`` titled ``object``, else a lone untitled
    image, else ``detector_1/initial_image``; the probe from the image titled
    ``probe``, else ``image_1/process_1/final_illumination``, else
    ``source_1/illumination``. Arrays ptychodus stored in full in its own group take
    precedence. A missing probe or object reads as an empty one, so a file holding
    only measured data still yields its positions. Pixel sizes missing from the file
    are computed from the detector geometry, and a missing object center centers the
    object on the scan.
    """
    with h5py.File(file_path, 'r') as h5_file:
        group = _open_cxi_entry(h5_file, entry)
        metadata = _read_cxi_product_metadata(group, file_path)
        positions = _read_cxi_probe_positions(group)
        images = _find_titled_cxi_images(group)
        probes = _read_cxi_probe(group, images, metadata, len(positions))
        object_ = _read_cxi_object(
            group, images, positions, _get_or_none(probes.get_pixel_geometry)
        )
        losses = _read_cxi_losses(group)

    return Product(
        metadata=metadata,
        probe_positions=positions,
        probes=probes,
        object_=object_,
        losses=losses,
    )


# ---------- CXI writing ----------


@dataclass(frozen=True)
class _CXIDiffractionPayload:
    """Diffraction data on its way into a CXI file, from whichever source it came."""

    metadata: DiffractionMetadata
    blocks: Iterable[tuple[DiffractionIndexes, DiffractionPatterns]]
    bad_pixels: BadPixels
    bad_pixel_flags: int
    background: DetectorBackground | None
    flat_field: FlatField | None


def _replace_cxi_dataset(group: h5py.Group, key: str, value: object) -> None:
    if key in group:
        del group[key]

    group.create_dataset(key, data=value)


def _write_cxi_energy(
    entry: h5py.Group,
    photon_energy_eV: float | None,  # noqa: N803
    variant: CXIVariant,
) -> None:
    if photon_energy_eV is None or photon_energy_eV <= 0.0:
        return

    _replace_cxi_dataset(entry, CXIFileKeys.SOURCE_ENERGY, energy_eV_to_J(photon_energy_eV))

    if variant == CXIVariant.CDTOOLS:
        _replace_cxi_dataset(
            entry, CXIFileKeys.SOURCE_WAVELENGTH, energy_eV_to_wavelength_m(photon_energy_eV)
        )


def _write_cxi_diffraction(
    entry: h5py.Group,
    payload: _CXIDiffractionPayload,
    variant: CXIVariant,
    compression: str | None,
) -> None:
    metadata = payload.metadata
    height_px, width_px = payload.bad_pixels.shape
    patterns_dataset: h5py.Dataset | None = None
    index_list: list[DiffractionIndexes] = []

    for indexes, patterns in payload.blocks:
        if patterns.ndim == 2:
            patterns = patterns[numpy.newaxis, ...]

        if patterns_dataset is None:
            patterns_dataset = entry.create_dataset(
                CXIFileKeys.DETECTOR_DATA,
                shape=(0, height_px, width_px),
                maxshape=(None, height_px, width_px),
                chunks=(1, height_px, width_px),
                dtype=patterns.dtype,
                compression=compression,
            )

        offset = patterns_dataset.shape[0]
        patterns_dataset.resize(offset + patterns.shape[0], axis=0)
        patterns_dataset[offset:] = patterns
        index_list.append(numpy.asarray(indexes))

    if patterns_dataset is None:
        patterns_dataset = entry.create_dataset(
            CXIFileKeys.DETECTOR_DATA,
            shape=(0, height_px, width_px),
            maxshape=(None, height_px, width_px),
            chunks=(1, height_px, width_px),
            dtype=metadata.pattern_dtype,
            compression=compression,
        )

    patterns_dataset.attrs['axes'] = 'translation:y:x'
    entry[CXIFileKeys.DATA_1_DATA] = h5py.SoftLink(patterns_dataset.name)
    entry.create_dataset(
        CXIFileKeys.DIFFRACTION_INDEXES,
        data=(
            numpy.concatenate(index_list) if index_list else numpy.zeros(0, dtype=numpy.intp)
        ).astype(numpy.int64),
    )

    mask = numpy.where(payload.bad_pixels, payload.bad_pixel_flags, 0).astype(numpy.uint32)
    entry.create_dataset(CXIFileKeys.DETECTOR_MASK, data=mask, compression=compression)

    if metadata.detector_distance_m is not None:
        _replace_cxi_dataset(entry, CXIFileKeys.DETECTOR_DISTANCE, metadata.detector_distance_m)

    pixel_geometry = metadata.detector_pixel_geometry

    if pixel_geometry is not None:
        entry.create_dataset(CXIFileKeys.DETECTOR_X_PIXEL_SIZE, data=pixel_geometry.width_m)
        entry.create_dataset(CXIFileKeys.DETECTOR_Y_PIXEL_SIZE, data=pixel_geometry.height_m)
        basis = numpy.array(
            [[0.0, -pixel_geometry.height_m, 0.0], [-pixel_geometry.width_m, 0.0, 0.0]]
        )
        entry.create_dataset(
            CXIFileKeys.DETECTOR_BASIS_VECTORS,
            data=basis.T if variant == CXIVariant.CDTOOLS else basis,
        )
        # The outer corner of pixel (0, 0), which the default basis puts at +x and +y of
        # the beam; the beam center is a pixel-center coordinate, by default the DC pixel
        # N // 2 that a crop centers the beam on.
        beam_center_x = width_px // 2
        beam_center_y = height_px // 2

        if metadata.beam_center is not None:
            beam_center_x = metadata.beam_center.x_px
            beam_center_y = metadata.beam_center.y_px

        corner_position = (
            (beam_center_x + 0.5) * pixel_geometry.width_m,
            (beam_center_y + 0.5) * pixel_geometry.height_m,
            0.0 if metadata.detector_distance_m is None else metadata.detector_distance_m,
        )
        entry.create_dataset(CXIFileKeys.DETECTOR_CORNER_POSITION, data=corner_position)

    _write_cxi_energy(entry, metadata.photon_energy_eV, variant)

    if payload.background is not None:
        entry.create_dataset(
            CXIFileKeys.DETECTOR_DATA_DARK, data=payload.background, compression=compression
        )

    if payload.flat_field is not None:
        entry.create_dataset(
            CXIFileKeys.FLAT_FIELD, data=payload.flat_field, compression=compression
        )

        if variant == CXIVariant.CDTOOLS:
            entry.create_dataset(
                CXIFileKeys.DETECTOR_QE_MASK, data=payload.flat_field, compression=compression
            )

    optional_scalars = (
        (CXIFileKeys.PROBE_PHOTON_COUNT, metadata.probe_photon_count),
        (CXIFileKeys.EXPOSURE_TIME, metadata.exposure_time_s),
        (CXIFileKeys.TOMOGRAPHY_ANGLE, metadata.tomography_angle_deg),
        (CXIFileKeys.TILT_ANGLE, metadata.tilt_angle_deg),
    )

    for key, value in optional_scalars:
        if value is not None:
            _replace_cxi_dataset(entry, key, value)

    if metadata.scattering_geometry is not None:
        for key, value in _scattering_geometry_datasets(metadata.scattering_geometry):
            _replace_cxi_dataset(entry, key, value)

    if metadata.polarization is not None:
        _replace_cxi_dataset(entry, CXIFileKeys.POLARIZATION, str(metadata.polarization))

    if metadata.beam_center is not None:
        entry.create_dataset(CXIFileKeys.BEAM_CENTER_X, data=metadata.beam_center.x_px)
        entry.create_dataset(CXIFileKeys.BEAM_CENTER_Y, data=metadata.beam_center.y_px)


def _write_cxi_process(group: h5py.Group) -> h5py.Group:
    try:
        ptychodus_version = version('ptychodus')
    except PackageNotFoundError:
        ptychodus_version = 'unknown'

    process = group.require_group(CXIFileKeys.IMAGE_PROCESS)
    process.create_dataset(CXIFileKeys.PROCESS_PROGRAM, data='ptychodus')
    process.create_dataset(CXIFileKeys.PROCESS_VERSION, data=ptychodus_version)
    process.create_dataset(
        CXIFileKeys.PROCESS_DATE, data=datetime.now(timezone.utc).isoformat(timespec='seconds')
    )
    return process


def _write_cxi_image(
    entry: h5py.Group,
    name: str,
    *,
    title: str,
    array: NumberArrayType,
    axis_name: str,
    axis_values: NumberArrayType,
    pixel_geometry: PixelGeometry | None,
) -> h5py.Dataset:
    """Write one image group: 2-D when `array` holds one plane, else with a named axis."""
    group = entry.create_group(name)
    group.create_dataset(CXIFileKeys.TITLE, data=title)

    if array.shape[0] == 1:
        data = group.create_dataset(CXIFileKeys.IMAGE_DATA, data=array[0])
    else:
        data = group.create_dataset(CXIFileKeys.IMAGE_DATA, data=array)
        data.attrs['axes'] = f'{axis_name}:y:x'
        group.create_dataset(axis_name, data=axis_values)

    group.create_dataset(CXIFileKeys.IMAGE_DATA_TYPE, data='amplitude')
    group.create_dataset(CXIFileKeys.IMAGE_DATA_SPACE, data='real')
    group.create_dataset(CXIFileKeys.IMAGE_DIMENSIONALITY, data=2)

    if pixel_geometry is not None:
        height_px, width_px = array.shape[-2:]
        group.create_dataset(
            CXIFileKeys.IMAGE_SIZE,
            data=(width_px * pixel_geometry.width_m, height_px * pixel_geometry.height_m, 0.0),
        )

    _write_cxi_process(group)

    for member, target in (
        ('source_1', CXIFileKeys.SOURCE),
        ('detector_1', CXIFileKeys.DETECTOR),
    ):
        if target in entry:
            group[member] = h5py.SoftLink(entry[target].name)

    return data


def _write_cxi_product(
    entry: h5py.Group, product: Product, variant: CXIVariant, *, has_patterns: bool
) -> None:
    metadata = product.metadata

    if metadata.name:
        _replace_cxi_dataset(entry, CXIFileKeys.TITLE, metadata.name)
        _replace_cxi_dataset(entry, CXIFileKeys.SAMPLE_NAME, metadata.name)

    if metadata.comments:
        _replace_cxi_dataset(entry, CXIFileKeys.EXPERIMENT_DESCRIPTION, metadata.comments)

    _replace_cxi_dataset(entry, CXIFileKeys.DETECTOR_DISTANCE, metadata.detector_distance_m)
    _write_cxi_energy(entry, metadata.photon_energy_eV, variant)

    positions = product.probe_positions
    translation = numpy.zeros((len(positions), 3))
    translation[:, 0] = positions.get_coordinates_x_m()
    translation[:, 1] = positions.get_coordinates_y_m()
    translation_dataset = entry.create_dataset(CXIFileKeys.SAMPLE_TRANSLATION, data=translation)
    entry.create_dataset(
        CXIFileKeys.PROBE_POSITION_INDEXES, data=positions.get_indexes().astype(numpy.int64)
    )
    i0 = positions.get_i0()

    if i0 is not None:
        entry.create_dataset(CXIFileKeys.PROBE_PHOTON_COUNTS, data=i0)

    if has_patterns:
        entry[CXIFileKeys.DATA_1_TRANSLATION] = h5py.SoftLink(translation_dataset.name)
        entry[CXIFileKeys.DETECTOR_TRANSLATION] = h5py.SoftLink(translation_dataset.name)

    probes = product.probes
    object_ = product.object_
    probe_array = probes.get_array()
    object_array = object_.get_array()
    probe_pixel_geometry = _get_or_none(probes.get_pixel_geometry)
    object_pixel_geometry = _get_or_none(object_.get_pixel_geometry)
    has_probe = probes.width_px > 0 and probes.height_px > 0
    has_object = object_.width_px > 0 and object_.height_px > 0
    primary_image: h5py.Dataset | None = None

    if variant == CXIVariant.SHARP:
        dropped = (has_probe and probe_array.shape[:2] != (1, 1)) or (
            has_object and object_array.shape[0] != 1
        )

        if dropped:
            logger.warning(
                'The SHARP layout holds one probe mode and one object layer; the rest are'
                ' kept only in the ptychodus group.'
            )

        if has_object:
            image = entry.create_group(CXIFileKeys.IMAGE_1)
            primary_image = image.create_dataset(CXIFileKeys.IMAGE_DATA, data=object_array[0])
            _write_cxi_process(image)

            if has_probe:
                entry.create_dataset(CXIFileKeys.FINAL_ILLUMINATION, data=probe_array[0, 0])

        if has_probe:
            _replace_cxi_dataset(entry, CXIFileKeys.SOURCE_ILLUMINATION, probe_array[0, 0])

        if dropped and has_probe:
            entry.create_dataset(CXIFileKeys.PROBE, data=probe_array)

        if dropped and has_object:
            entry.create_dataset(CXIFileKeys.OBJECT, data=object_array)
    else:
        image_names = iter((CXIFileKeys.IMAGE_1, CXIFileKeys.IMAGE_2))

        if has_object:
            layer_offsets = numpy.concatenate(([0.0], numpy.cumsum(object_.layer_spacing_m)))
            primary_image = _write_cxi_image(
                entry,
                next(image_names),
                title='object',
                array=object_array,
                axis_name=CXIFileKeys.IMAGE_LAYER,
                axis_values=layer_offsets,
                pixel_geometry=object_pixel_geometry,
            )

        if has_probe:
            probe_image = _write_cxi_image(
                entry,
                next(image_names),
                title='probe',
                array=probe_array[0],
                axis_name=CXIFileKeys.IMAGE_MODE,
                axis_values=numpy.arange(probe_array.shape[1]),
                pixel_geometry=probe_pixel_geometry,
            )
            primary_image = probe_image if primary_image is None else primary_image

            if probe_array.shape[0] > 1:
                entry.create_dataset(CXIFileKeys.PROBE_OPR_MODES, data=probe_array[1:])

    # Every entry needs a Data class: the patterns are data_1 when present, and the
    # reconstruction follows; with neither image, the translations stand in.
    if primary_image is not None:
        data_key = CXIFileKeys.DATA_2_DATA if has_patterns else CXIFileKeys.DATA_1_DATA
        entry[data_key] = h5py.SoftLink(primary_image.name)
    elif not has_patterns:
        entry[CXIFileKeys.DATA_1_DATA] = h5py.SoftLink(translation_dataset.name)

    opr_weights = probes.get_opr_weights_or_none()

    if opr_weights is not None:
        entry.create_dataset(CXIFileKeys.OPR_WEIGHTS, data=opr_weights)

    if probe_pixel_geometry is not None:
        entry.create_dataset(CXIFileKeys.PROBE_PIXEL_WIDTH, data=probe_pixel_geometry.width_m)
        entry.create_dataset(CXIFileKeys.PROBE_PIXEL_HEIGHT, data=probe_pixel_geometry.height_m)

    if object_pixel_geometry is not None:
        entry.create_dataset(CXIFileKeys.OBJECT_PIXEL_WIDTH, data=object_pixel_geometry.width_m)
        entry.create_dataset(CXIFileKeys.OBJECT_PIXEL_HEIGHT, data=object_pixel_geometry.height_m)

    object_center = _get_or_none(object_.get_center)

    if object_center is not None:
        entry.create_dataset(CXIFileKeys.OBJECT_CENTER_X, data=object_center.x_m)
        entry.create_dataset(CXIFileKeys.OBJECT_CENTER_Y, data=object_center.y_m)

    if object_.layer_spacing_m:
        entry.create_dataset(
            CXIFileKeys.OBJECT_LAYER_SPACING,
            data=numpy.asarray(object_.layer_spacing_m, dtype=numpy.float64),
        )

    if product.losses:
        entry.create_dataset(
            CXIFileKeys.LOSS_EPOCHS,
            data=numpy.array([loss.epoch for loss in product.losses], dtype=numpy.int64),
        )
        entry.create_dataset(
            CXIFileKeys.LOSS_VALUES,
            data=numpy.array([loss.value for loss in product.losses], dtype=numpy.float64),
        )

    for key, value in (
        (CXIFileKeys.PROBE_PHOTON_COUNT, metadata.probe_photon_count),
        (CXIFileKeys.EXPOSURE_TIME, metadata.exposure_time_s),
        (CXIFileKeys.MASS_ATTENUATION, metadata.mass_attenuation_m2_per_kg),
        (CXIFileKeys.TOMOGRAPHY_ANGLE, metadata.tomography_angle_deg),
        (CXIFileKeys.TILT_ANGLE, metadata.tilt_angle_deg),
        (CXIFileKeys.FOCUS_OBJECT_DISTANCE, metadata.focus_object_distance_m),
        (CXIFileKeys.EXIT_WAVE_PROPAGATION, metadata.exit_wave_propagation.value),
        (CXIFileKeys.I0_PHOTONS_PER_COUNT, metadata.i0_photons_per_count),
        *_scattering_geometry_datasets(metadata.scattering_geometry),
    ):
        _replace_cxi_dataset(entry, key, value)

    if metadata.polarization is None:
        if CXIFileKeys.POLARIZATION in entry:
            del entry[CXIFileKeys.POLARIZATION]
    else:
        _replace_cxi_dataset(entry, CXIFileKeys.POLARIZATION, str(metadata.polarization))


def _write_cxi_file(
    file_path: Path,
    *,
    diffraction: _CXIDiffractionPayload | None,
    product: Product | None,
    variant: CXIVariant,
    compression: str | None,
) -> None:
    with h5py.File(file_path, 'w') as h5_file:
        h5_file.create_dataset(CXIFileKeys.CXI_VERSION, data=160)
        h5_file.create_dataset(CXIFileKeys.NUMBER_OF_ENTRIES, data=1)
        entry = h5_file.create_group('entry_1')
        entry.create_dataset(CXIFileKeys.PROGRAM_NAME, data='ptychodus')
        extension = entry.create_group(CXIFileKeys.PTYCHODUS)
        extension.attrs[CXIFileKeys.LAYOUT_VERSION] = 1
        extension.attrs[CXIFileKeys.VARIANT] = str(variant)

        if diffraction is not None:
            _write_cxi_diffraction(entry, diffraction, variant, compression)

        if product is not None:
            _write_cxi_product(entry, product, variant, has_patterns=diffraction is not None)


def save_cxi_diffraction(
    file_path: Path,
    dataset: DiffractionDataset,
    *,
    variant: CXIVariant = CXIVariant.STANDARD,
    compression: str | None = 'gzip',
) -> None:
    """Write a diffraction dataset to a CXI file, one array after another.

    The mask flags bad pixels as invalid; the dataset's background and flat field,
    when present, are written as ``data_dark`` and as a flat-field response. gzip is
    the default because every HDF5 build can read it.
    """
    payload = _CXIDiffractionPayload(
        metadata=dataset.get_metadata(),
        blocks=((array.get_indexes(), array.get_patterns()) for array in dataset),
        bad_pixels=dataset.get_bad_pixels(),
        bad_pixel_flags=int(CXIPixelMask.INVALID),
        background=dataset.get_background(),
        flat_field=dataset.get_flat_field(),
    )
    _write_cxi_file(
        file_path, diffraction=payload, product=None, variant=variant, compression=compression
    )


def save_cxi_product(
    file_path: Path, product: Product, *, variant: CXIVariant = CXIVariant.STANDARD
) -> None:
    """Write a data product to a CXI file.

    Translations are written unchanged as CXI sample translations; the module
    docstring explains why no sign change is needed.
    """
    _write_cxi_file(file_path, diffraction=None, product=product, variant=variant, compression=None)


def _derive_detector_pixel_geometry(product: Product, extent: ImageExtent) -> PixelGeometry | None:
    """The detector pitch the product's sample-plane pitch implies, or None if unknown."""
    metadata = product.metadata

    try:
        if metadata.exit_wave_propagation.is_near_field:
            sample_pixel_geometry = product.object_.get_pixel_geometry()
        elif metadata.photon_energy_eV <= 0.0 or metadata.detector_distance_m <= 0.0:
            return None
        else:
            sample_pixel_geometry = product.probes.get_pixel_geometry()

        return compute_detector_pixel_geometry(
            sample_pixel_geometry,
            extent,
            exit_wave_propagation=metadata.exit_wave_propagation,
            wavelength_m=metadata.photon_wavelength_m,
            detector_distance_m=metadata.detector_distance_m,
            magnification=metadata.magnification,
        )
    except (ValueError, ZeroDivisionError):
        return None


def save_cxi_reconstruct_input(
    file_path: Path,
    parameters: ReconstructInput,
    *,
    variant: CXIVariant = CXIVariant.STANDARD,
    inpaint_bad_pixels: bool = False,
    compression: str | None = 'gzip',
) -> None:
    """Write everything a reconstruction starts from to one CXI file.

    Patterns, mask, detector maps and the initial product share one entry. Bad pixels
    are zeroed and flagged invalid; with `inpaint_bad_pixels` they are filled instead
    and also flagged as repaired. The detector pitch is derived from the product's
    sample-plane pitch, since the patterns no longer record their own.
    """
    patterns, bad_pixels = _repair_bad_pixels(parameters, inpaint=inpaint_bad_pixels)
    product = parameters.product
    num_patterns, height_px, width_px = patterns.shape
    extent = ImageExtent(width_px=width_px, height_px=height_px)
    indexes = product.probe_positions.get_indexes()

    if len(indexes) != num_patterns:
        indexes = numpy.arange(num_patterns)

    flags = CXIPixelMask.INVALID

    if inpaint_bad_pixels:
        flags |= CXIPixelMask.REPAIRED

    payload = _CXIDiffractionPayload(
        metadata=DiffractionMetadata(
            num_patterns_per_array=[num_patterns],
            pattern_dtype=patterns.dtype,
            detector_extent=extent,
            detector_distance_m=product.metadata.detector_distance_m,
            detector_pixel_geometry=_derive_detector_pixel_geometry(product, extent),
            photon_energy_eV=product.metadata.photon_energy_eV,
        ),
        blocks=[(indexes, patterns)],
        bad_pixels=bad_pixels,
        bad_pixel_flags=int(flags),
        background=parameters.background,
        flat_field=parameters.flat_field,
    )
    _write_cxi_file(
        file_path, diffraction=payload, product=product, variant=variant, compression=compression
    )
