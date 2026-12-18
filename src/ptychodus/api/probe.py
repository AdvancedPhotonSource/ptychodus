"""Probe (illumination function) data structures and file I/O plugin interfaces."""

from __future__ import annotations
from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path
import logging
import math

import numpy
from scipy.fft import fft2

from .accumulate import DiffractionMoments
from .assemble import AssembledDiffractionData
from .constants import format_length
from .files import FileReader, FileWriter
from .fourier import fourier_shift_2d
from .geometry import ImageExtent, PixelGeometry
from .interpolate import interpolate_at_indexes, resample_complex_on_grid, split_whole_pixel
from .probe_positions import ProbePosition
from .propagate import (
    ExitWavePropagation,
    compute_object_plane_pixel_geometry,
    intensity,
)
from .scattering.geometry import ScatteringGeometry
from .typing import BooleanArrayType, ComplexArrayType, IntegerArrayType, RealArrayType

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ProbeTransverseCoordinates:
    """2D Cartesian coordinate arrays for the transverse plane of the probe, in meters."""

    x_m: RealArrayType
    y_m: RealArrayType

    @property
    def position_r_m(self) -> RealArrayType:
        return numpy.hypot(self.y_m, self.x_m)

    @property
    def angle_rad(self) -> RealArrayType:
        return numpy.arctan2(self.y_m, self.x_m)


def _axis_offset_px(size_px: int) -> float:
    """How far pixel ``size_px // 2`` lies past the midpoint ``(size_px - 1) / 2``."""
    return size_px // 2 - (size_px - 1) / 2


@dataclass(frozen=True)
class PatchBounds:
    """Indexing bounds and sub-pixel offset for a probe-sized patch anchored at a float object-pixel center.

    ``x_slice`` and ``y_slice`` are numpy slices that select a
    ``height_px x width_px`` region from an object canvas at the integer
    lower-left corner. ``dx`` and ``dy`` are the residual sub-pixel offsets
    that a Fourier shift must apply to the probe.
    """

    x_slice: slice
    y_slice: slice
    dx: float
    dy: float


@dataclass(frozen=True)
class ProbeGeometry:
    """Pixel dimensions and physical size of the probe array."""

    width_px: int
    height_px: int
    pixel_width_m: float
    pixel_height_m: float

    @classmethod
    def from_detector(
        cls,
        detector_pixel_geometry: PixelGeometry,
        image_extent: ImageExtent,
        *,
        exit_wave_propagation: ExitWavePropagation,
        wavelength_m: float,
        detector_distance_m: float,
        magnification: float,
        binning_factor: int = 1,
    ) -> ProbeGeometry:
        """Sample-plane probe geometry under a declared exit-wave propagation.

        Fraunhofer and Fresnel-transform propagation sample the Fourier relation
        ``dx_sample = lambda |z_d| / (N dx_detector)``, where the magnification cancels;
        the angular spectrum projects the detector pixel back, ``dx_sample = dx_detector / M``.
        The magnification is required so that a cone beam cannot default to ``M = 1``. See
        :func:`ptychodus.api.propagate.compute_object_plane_pixel_geometry`.

        *binning_factor* ``U`` builds the wave grid of a forward model that sums ``U x U``
        blocks of simulated intensity into one detector pixel: the detector simulated at
        ``U`` times the pixels and ``1 / U`` of the pitch. The grid is ``U`` times
        *image_extent*; Fraunhofer and the Fresnel transform keep the pitch and widen the
        window ``U`` times, and the angular spectrum keeps the window and divides the pitch
        by ``U``.
        """
        pixel_geometry = compute_object_plane_pixel_geometry(
            detector_pixel_geometry,
            image_extent,
            exit_wave_propagation=exit_wave_propagation,
            wavelength_m=wavelength_m,
            detector_distance_m=detector_distance_m,
            magnification=magnification,
            binning_factor=binning_factor,
        )
        return cls(
            width_px=image_extent.width_px * binning_factor,
            height_px=image_extent.height_px * binning_factor,
            pixel_width_m=pixel_geometry.width_m,
            pixel_height_m=pixel_geometry.height_m,
        )

    @property
    def width_m(self) -> float:
        return self.width_px * self.pixel_width_m

    @property
    def height_m(self) -> float:
        return self.height_px * self.pixel_height_m

    def get_pixel_geometry(self) -> PixelGeometry:
        return PixelGeometry(
            width_m=self.pixel_width_m,
            height_m=self.pixel_height_m,
        )

    @property
    def axis_offset_x_px(self) -> float:
        """How far the beam axis, pixel ``width_px // 2``, lies from the array midpoint.

        0.5 on an even axis and 0 on an odd one, where the two coincide. The axis sits on
        the FFT bin convention's origin, the same index as a detector's DC pixel, so a
        flat-phase pupil transforms to a probe centered on it with no phase ramp.
        """
        return _axis_offset_px(self.width_px)

    @property
    def axis_offset_y_px(self) -> float:
        """See :attr:`axis_offset_x_px`; along the rows."""
        return _axis_offset_px(self.height_px)

    def get_transverse_coordinates(self) -> ProbeTransverseCoordinates:
        """Coordinates of every pixel, measured from the beam axis at pixel ``N // 2``."""
        Y, X = numpy.mgrid[: self.height_px, : self.width_px]  # noqa: N806
        x_px = X - self.width_px // 2
        y_px = Y - self.height_px // 2
        return ProbeTransverseCoordinates(
            x_m=x_px * self.pixel_width_m, y_m=y_px * self.pixel_height_m
        )

    def resolve_patch_bounds(
        self, cx: float, cy: float, *, snap_tolerance_px: float = 1.0e-9
    ) -> PatchBounds:
        """Locate a ``height_px x width_px`` patch whose beam axis falls at ``(cx, cy)``.

        The probe's axis, pixel ``N // 2`` of each axis as in
        ``get_transverse_coordinates``, is placed on the object-pixel center. Returns the
        numpy slices for the floored lower-left corner and the residual sub-pixel offset
        in ``[0, 1)`` that a Fourier shift must apply. A residual within
        *snap_tolerance_px* of a whole pixel is taken as that pixel, so round-off in the
        coordinate does not turn an aligned placement into a near-full-pixel Fourier
        shift that wraps an edge of the probe.
        """
        x_lower, dx = split_whole_pixel(
            cx - self.width_px // 2, snap_tolerance_px=snap_tolerance_px
        )
        y_lower, dy = split_whole_pixel(
            cy - self.height_px // 2, snap_tolerance_px=snap_tolerance_px
        )
        return PatchBounds(
            x_slice=slice(x_lower, x_lower + self.width_px),
            y_slice=slice(y_lower, y_lower + self.height_px),
            dx=dx,
            dy=dy,
        )

    def __str__(self) -> str:
        pixel_geometry = self.get_pixel_geometry()
        width_label = format_length(self.pixel_width_m)

        if pixel_geometry.is_square:
            pitch = f'{width_label}/px'
        else:
            pitch = f'{width_label} x {format_length(self.pixel_height_m)}/px'

        return f'{self.width_px} x {self.height_px} px @ {pitch}'


class ProbeGeometryProvider(ABC):
    """Abstract source of detector and probe geometry."""

    @property
    @abstractmethod
    def detector_distance_m(self) -> float:
        pass

    @property
    @abstractmethod
    def exit_wave_propagation(self) -> ExitWavePropagation:
        """How the exit wave reaches the detector, which fixes the probe's frame and grid."""

    @property
    @abstractmethod
    def focus_object_distance_m(self) -> float:
        """Signed position of the beam focus, with the origin at the object.

        The beamline frame, +z downstream, so a focus upstream of the object -- the
        ordinary magnifying geometry -- is negative. Zero means no focusing optic.
        A probe formed by one is sampled this far past its focus, which is the same
        displacement with the opposite sign.
        """

    @property
    def defocus_distance_m(self) -> float:
        """How far past its focus the probe is sampled, the negated `focus_object_distance_m`.

        Positive downstream of the focus, where the beam diverges, and negative upstream of
        it. This is the one statement of that displacement, restated in the probe's frame;
        zero means no focusing optic.
        """
        return -self.focus_object_distance_m

    @property
    @abstractmethod
    def probe_photon_count(self) -> float:
        pass

    @property
    @abstractmethod
    def photon_wavelength_m(self) -> float:
        pass

    @property
    @abstractmethod
    def probe_power_W(self) -> float:  # noqa: N802
        pass

    @property
    @abstractmethod
    def num_probe_positions(self) -> int:
        pass

    @abstractmethod
    def get_detector_pixel_geometry(self) -> PixelGeometry:
        pass

    @abstractmethod
    def get_probe_geometry(self) -> ProbeGeometry:
        pass

    @abstractmethod
    def get_assembled_data(self) -> AssembledDiffractionData | None:
        """The diffraction data the product is bound to, or None while it is bound to none.

        Read at the point of use rather than kept, so a generator run for another
        product, or for a product rebound to other data, sees the data it has now.
        """

    @abstractmethod
    def get_diffraction_moments(self) -> DiffractionMoments | None:
        """The bound data's diffraction moments, or None while unbound or not yet computed.

        Accumulated once from the assembled patterns, so a generator needing only their
        statistics does not pass over every pattern itself.
        """

    @property
    def scattering_geometry(self) -> ScatteringGeometry:
        """The geometry a model probe is carried into the exit frame of; forward by default.

        A provider describing an off-axis product overrides this, so a probe generated
        across the incident beam can be resampled onto the exit frame the product is in.
        """
        return ScatteringGeometry()


class Probe:
    """Probe (illumination function) stored as a (modes, height, width) complex array.

    Amplitude is in photons per pixel, so ``sum(abs(array)**2)`` is the number of photons
    the probe carries in one exposure -- a count, not an intensity per unit area. An
    operation that changes the sampling therefore preserves that plain sum rather than an
    area-weighted integral: both :func:`resample_probe_ensemble`, which re-expresses a
    probe on a different pitch, and the propagators in :mod:`ptychodus.api.propagate`,
    which carry a field to another plane, leave it unchanged. Diffraction patterns are
    counted the same way, which is what makes the two comparable: a probe illuminating a
    transparent object yields patterns totalling ``sum(abs(array)**2)``.
    """

    def __init__(
        self,
        array: ComplexArrayType,
        pixel_geometry: PixelGeometry,
    ) -> None:
        if numpy.iscomplexobj(array):
            match array.ndim:
                case 2:
                    self._array = array[numpy.newaxis, :, :]
                case 3:
                    self._array = array
                case _:
                    raise ValueError('Probe must be a 2- or 3-dimensional ndarray.')

        self._pixel_geometry = pixel_geometry

        power = numpy.sum(intensity(self._array), axis=(-2, -1))
        powersum = numpy.sum(power)

        if powersum > 0.0:
            power /= powersum

        self._mode_relative_power = power.tolist()

    @property
    def nbytes(self) -> int:
        return self._array.nbytes

    def copy(self) -> Probe:
        return Probe(
            array=self._array.copy(),
            pixel_geometry=self._pixel_geometry.copy(),
        )

    def get_array(self) -> ComplexArrayType:
        return self._array

    def get_pixel_geometry(self) -> PixelGeometry:
        return self._pixel_geometry

    @property
    def dtype(self) -> numpy.dtype[numpy.complexfloating]:
        return self._array.dtype

    @property
    def width_px(self) -> int:
        return self._array.shape[-1]

    @property
    def height_px(self) -> int:
        return self._array.shape[-2]

    @property
    def num_incoherent_modes(self) -> int:
        return self._array.shape[-3]

    def get_incoherent_mode(self, number: int) -> ComplexArrayType:
        return self._array[number, :, :]

    def get_incoherent_modes_flattened(self) -> ComplexArrayType:
        return self._array.transpose((1, 0, 2)).reshape(self.height_px, -1)

    def get_incoherent_mode_relative_power(self, number: int) -> float:
        return self._mode_relative_power[number]

    def get_coherence(self) -> float:
        """The purity of the probe's state: ``sum(p**2)`` over the relative powers of its
        orthogonalized modes, one when coherent and ``1/N`` for N equally powerful modes.

        The orthogonalized powers do not depend on how a reconstruction split the state
        into modes; see :func:`compute_probe_mode_spectrum`. NaN when the probe carries no
        power.
        """
        try:
            return compute_probe_mode_spectrum(self).purity
        except ValueError:
            return float('nan')

    def get_intensity(self) -> RealArrayType:
        return numpy.sum(intensity(self._array), axis=-3)

    def get_power_spectrum(self) -> RealArrayType:
        """Incoherent-sum power spectrum ``|FFT(psi)|^2`` over the mode axis.

        No fftshift is applied: Shannon entropy is permutation-invariant, so the
        frequency ordering is irrelevant for entropy calculations.
        """
        return numpy.sum(intensity(fft2(self._array, axes=(-2, -1))), axis=-3)


def orthogonalize_probe_modes(probe: Probe) -> Probe:
    """Re-express ``probe``'s incoherent modes as the eigenmodes of the state they describe.

    Any set of modes that mix incoherently describes one mutual coherence function, and
    so do infinitely many others: reordered, rotated into another orthogonal basis, or
    split into a different number of non-orthogonal modes. The singular value
    decomposition of the stacked modes picks the one orthogonal set sorted by
    descending power, unique up to a global phase per mode, so the result no longer
    depends on how a reconstruction happened to split the state. The total power and
    the incoherent intensity are unchanged.
    """
    array = probe.get_array()
    stacked = array.reshape(array.shape[0], -1).astype(numpy.complex128)
    _, singular_values, right = numpy.linalg.svd(stacked, full_matrices=False)
    orthogonal = (singular_values[:, numpy.newaxis] * right).reshape(array.shape)
    return Probe(orthogonal.astype(array.dtype), probe.get_pixel_geometry())


@dataclass(frozen=True)
class ProbeModeSpectrum:
    """Power spectrum of a probe's orthogonalized incoherent modes."""

    relative_power: RealArrayType
    """Fraction of the total power in each orthogonal mode, descending; sums to one."""
    purity: float
    """``sum(p**2)`` of the relative powers: one for a coherent probe, ``1/N`` for N equal modes."""
    von_neumann_entropy: float
    """``-sum(p log p)`` of the relative powers, in nats: zero for a coherent probe."""
    effective_mode_count: float
    """``exp(von_neumann_entropy)``: the number of equally powerful modes with that entropy."""


def compute_probe_mode_spectrum(probe: Probe) -> ProbeModeSpectrum:
    """Measure how ``probe``'s power divides among its orthogonalized modes.

    The powers are the squared singular values of the stacked modes, the eigenvalues of
    the density matrix they describe, so every figure here is independent of how the
    state was split into modes; see :func:`orthogonalize_probe_modes`.

    Raises:
        ValueError: If the probe carries no power.
    """
    array = probe.get_array()
    stacked = array.reshape(array.shape[0], -1).astype(numpy.complex128)
    power = numpy.square(numpy.linalg.svd(stacked, compute_uv=False))
    total_power = numpy.sum(power)

    if not total_power > 0.0:
        raise ValueError('Cannot compute a mode spectrum: the probe carries no power.')

    relative_power = power / total_power
    nonzero = relative_power[relative_power > 0.0]
    entropy = -numpy.sum(nonzero * numpy.log(nonzero))

    return ProbeModeSpectrum(
        relative_power=relative_power,
        purity=float(numpy.sum(numpy.square(relative_power))),
        von_neumann_entropy=float(entropy),
        effective_mode_count=float(numpy.exp(entropy)),
    )


def shift_probe(probe: Probe, *, shift_y_px: float, shift_x_px: float) -> Probe:
    """Translate every incoherent mode of ``probe`` by ``(shift_y_px, shift_x_px)``.

    The translation is applied as a Fourier phase ramp, matching :func:`shift_object`, so
    the complex phase survives and the shift is exact for a bandlimited wavefield at
    subpixel offsets. It is circular: content pushed past one edge reappears at the
    opposite one, which is inert for a probe whose support sits well inside the frame.
    A probe carries no world-coordinate center, so no metadata is adjusted.
    """
    if shift_y_px == 0.0 and shift_x_px == 0.0:
        return probe

    return Probe(
        array=fourier_shift_2d(probe.get_array(), dx=shift_x_px, dy=shift_y_px),
        pixel_geometry=probe.get_pixel_geometry().copy(),
    )


class ProbeEnsemble:
    """Position-dependent probe ensemble stored as a (coherent, incoherent, height, width) array.

    Supports optional OPR (orthogonal probe relaxation) weights for per-position probe
    variation. Deliberately not a sequence: without OPR weights a single probe describes
    every probe position, so there is no element count to report and no index that is out
    of range. :meth:`get_probe` names what an index means instead, and
    :attr:`num_opr_positions` answers how many positions the weights describe.
    """

    def __init__(
        self,
        array: ComplexArrayType | None,
        opr_weights: RealArrayType | None,
        pixel_geometry: PixelGeometry | None,
    ) -> None:
        if array is None:
            self._array: ComplexArrayType = numpy.zeros((1, 1, 0, 0), dtype=complex)
        elif numpy.iscomplexobj(array):
            match array.ndim:
                case 2:
                    self._array = array[numpy.newaxis, numpy.newaxis, ...]
                case 3:
                    self._array = array[numpy.newaxis, ...]
                case 4:
                    self._array = array
                case _:
                    raise ValueError('Probe must be 2-, 3-, or 4-dimensional ndarray.')
        else:
            raise TypeError('Probe must be a complex-valued ndarray')

        if opr_weights is None:
            self._opr_weights = None
        elif numpy.issubdtype(opr_weights.dtype, numpy.floating):
            if opr_weights.ndim == 2:
                num_weights_actual = opr_weights.shape[1]
                num_weights_expected = self._array.shape[0]

                if num_weights_actual == num_weights_expected:
                    self._opr_weights = opr_weights
                else:
                    raise ValueError(
                        (
                            'inconsistent number of opr weights!'
                            f' actual={num_weights_actual}'
                            f' expected={num_weights_expected}'
                        )
                    )
            else:
                raise ValueError('opr_weights must be 2-dimensional ndarray')
        else:
            raise TypeError('opr_weights must be a floating-point ndarray')

        self._pixel_geometry = pixel_geometry

    @classmethod
    def from_probe(cls, probe: Probe) -> ProbeEnsemble:
        """Wrap a single :class:`Probe` as an ensemble with no OPR basis."""
        return cls(
            array=probe.get_array(),
            opr_weights=None,
            pixel_geometry=probe.get_pixel_geometry(),
        )

    def copy(self) -> ProbeEnsemble:
        return ProbeEnsemble(
            self._array.copy(),
            None if self._opr_weights is None else self._opr_weights.copy(),
            None if self._pixel_geometry is None else self._pixel_geometry.copy(),
        )

    def get_array(self) -> ComplexArrayType:
        return self._array

    def get_opr_weights(self) -> RealArrayType:
        if self._opr_weights is None:
            raise ValueError('Missing opr_weights!')

        return self._opr_weights

    def get_opr_weights_or_none(self) -> RealArrayType | None:
        return self._opr_weights

    def get_pixel_geometry(self) -> PixelGeometry:
        if self._pixel_geometry is None:
            raise ValueError('Missing probe pixel geometry!')

        return self._pixel_geometry

    @property
    def dtype(self) -> numpy.dtype[numpy.complexfloating]:
        return self._array.dtype

    @property
    def nbytes(self) -> int:
        sz = self._array.nbytes

        if self._opr_weights is not None:
            sz += self._opr_weights.nbytes

        return sz

    @property
    def num_coherent_modes(self) -> int:
        return self._array.shape[0]

    @property
    def num_incoherent_modes(self) -> int:
        return self._array.shape[1]

    @property
    def height_px(self) -> int:
        return self._array.shape[2]

    @property
    def width_px(self) -> int:
        return self._array.shape[3]

    @property
    def axis_offset_x_px(self) -> float:
        """See :attr:`ProbeGeometry.axis_offset_x_px`; needs no pixel geometry."""
        return _axis_offset_px(self.width_px)

    @property
    def axis_offset_y_px(self) -> float:
        """See :attr:`ProbeGeometry.axis_offset_y_px`; needs no pixel geometry."""
        return _axis_offset_px(self.height_px)

    @property
    def num_opr_positions(self) -> int | None:
        """Probe positions the OPR weights describe.

        ``None`` when there are no weights, which is not zero positions but every
        position: one probe then describes the whole scan.
        """
        return None if self._opr_weights is None else self._opr_weights.shape[0]

    def iter_position_probes(
        self, positions: Sequence[ProbePosition]
    ) -> Iterator[tuple[ProbePosition, Probe]]:
        """Yield ``(probe_position, probe)`` pairs for every probe position, in order.

        Without OPR weights one probe describes the whole scan and is yielded at every
        position. With them each position takes its own weight row, and weights carrying
        more rows than the scan has positions are left unused -- a scan that is a prefix
        of the one that solved the probe still pairs row for row.

        Raises:
            ValueError: when the OPR weights describe fewer positions than the scan
                holds, which leaves later positions with no row to take. Reconcile the
                weights with an OPR weight policy before pairing them with this scan.
        """
        num_positions = len(positions)
        num_opr_positions = self.num_opr_positions

        if num_opr_positions is not None and num_opr_positions < num_positions:
            raise ValueError(
                f'Probe carries OPR weights for {num_opr_positions} probe position(s)'
                f' but the product has {num_positions}!'
            )

        for index, position in enumerate(positions):
            yield position, self.get_probe(index)

    def get_probe(self, position_index: int) -> Probe:
        """Return the probe at probe position ``position_index``.

        Without OPR weights one probe describes the whole scan and every position
        yields it. With them the index selects a weight row, which is why the valid
        range is the row count rather than anything about the scan.

        Raises:
            IndexError: when ``position_index`` is negative, or when OPR weights are
                present and it falls outside them. A position index is a non-negative
                ordinal rather than a Python sequence index, so a negative value is
                refused instead of counting from the end.
        """
        if position_index < 0:
            raise IndexError(f'Probe position index {position_index} is negative!')

        num_opr_positions = self.num_opr_positions

        if num_opr_positions is not None and position_index >= num_opr_positions:
            raise IndexError(
                f'Probe position index {position_index} is out of range for OPR weights'
                f' describing {num_opr_positions} position(s)!'
            )

        array = self._array[0, :, :, :].copy()

        if self._opr_weights is not None:
            array[0, :, :] = numpy.tensordot(
                self._opr_weights[position_index, :], self._array[:, 0, :, :], axes=1
            )

        return Probe(array, self.get_pixel_geometry())

    def get_opr_basis(self) -> ComplexArrayType:
        """Coherent modes at incoherent index 0, shape ``(num_coherent_modes, h, w)``.

        This is the basis the OPR weights mix. It is the whole stack regardless of
        whether weights are present; an ensemble without them simply never mixes it.
        """
        return self._array[:, 0, :, :]

    def compose_opr_field(self, weights: RealArrayType) -> ComplexArrayType:
        """Mix the coherent basis by ``weights`` into one complex field.

        :meth:`get_probe` composes a position's dominant incoherent mode from that
        position's weight row. Passing a row here gives the same field, and passing
        anything else gives the field that weighting would produce -- a deviation
        from the across-scan mean, for instance, which is not a stored row.
        """
        return numpy.tensordot(weights, self.get_opr_basis(), axes=1)

    def get_mean_probe(self) -> Probe:
        """Return the one probe standing for the whole scan.

        Without OPR weights that is the probe itself. With them, the dominant incoherent
        mode is the field composed at the across-scan mean weights, and the stable
        incoherent modes are kept as they are. Mixing the fields before squaring carries
        slightly less power than averaging the per-position intensities would, since
        ``|mean field|^2 <= mean |field|^2``; shot-to-shot variation is a property of the
        ensemble, not of this probe.
        """
        array = self._array[0, :, :, :].copy()

        if self._opr_weights is not None and self._opr_weights.shape[0] > 0:
            array[0, :, :] = self.compose_opr_field(self._opr_weights.mean(axis=0))

        return Probe(array, self.get_pixel_geometry())

    def get_geometry(self) -> ProbeGeometry:
        pixel_geometry = self.get_pixel_geometry()

        return ProbeGeometry(
            width_px=self.width_px,
            height_px=self.height_px,
            pixel_width_m=pixel_geometry.width_m,
            pixel_height_m=pixel_geometry.height_m,
        )

    def __repr__(self) -> str:
        return f'{self._array.dtype}{self._array.shape}'


@dataclass(frozen=True)
class OPRModeStatistics:
    """Across-scan statistics for one coherent (OPR) mode."""

    mean_weight: float
    """Mean of this mode's weight over all probe positions."""

    weight_deviation: float
    """Standard deviation of this mode's weight over all probe positions."""

    variance_fraction: float
    """Share of the across-scan variance attributed to this mode, in ``[0, 1]``.

    This is the mode's own contribution ``var(w[:, c]) * G[c, c]`` divided by the sum of
    those contributions over every mode, so the fractions sum to one. The cross terms
    between modes are left out, which makes the split exact for an orthogonal coherent
    basis and approximate otherwise; :attr:`OPRModeSeries.relative_variation` keeps them
    and so is exact either way.

    Zero throughout in the degenerate case where no mode's weight varies at all -- a
    single probe position, or a basis carrying no power -- since there is then no
    variance to apportion.
    """


@dataclass(frozen=True)
class OPRModeSeries:
    """Per-probe-position OPR diagnostics for a probe ensemble.

    Row ``i`` of every per-position array describes probe position ``i`` by row order,
    which is how a probe ensemble pairs with a sequence of probe positions; it is not
    the scan index.

    Powers are expressed the way a probe array stores them, as the sum of ``abs(psi)**2``
    over the pixels of a mode, so they are comparable with
    :attr:`ptychodus.api.product.ProductMetadata.probe_photon_count` and with each other
    but not with raw detector counts.
    """

    opr_weight: RealArrayType
    """OPR weights, shape ``(num_positions, num_coherent_modes)``."""

    primary_mode_photon_count: RealArrayType
    """Power in the OPR-composed incoherent mode 0, shape ``(num_positions,)``."""

    deviation_photon_count: RealArrayType
    """Power in the difference between that mode and its across-scan mean, shape
    ``(num_positions,)``. This isolates what OPR models: it is zero at every position of
    an ensemble whose weight rows are all equal."""

    secondary_mode_photon_count: float
    """Power in incoherent modes 1 and above.

    A probe ensemble composes only incoherent mode 0 from the coherent basis, so the
    remaining modes are the same at every probe position and their power is one number
    rather than a series.
    """

    mode_statistics: Sequence[OPRModeStatistics]
    """One entry per coherent mode, in mode order."""

    effective_mode_count: int
    """Coherent modes needed to account for the requested share of the across-scan
    variance, counting from the largest contributor down.

    The answer to how many coherent modes a reconstruction actually needs. Zero in the
    degenerate case where the variance is exactly zero; an ensemble whose weight rows
    agree only to roundoff reports one, alongside a :attr:`relative_variation` that
    rounds to nothing.
    """

    @property
    def num_positions(self) -> int:
        return self.opr_weight.shape[0]

    @property
    def num_coherent_modes(self) -> int:
        return self.opr_weight.shape[1]

    @property
    def total_photon_count(self) -> RealArrayType:
        """Whole-probe power per position: the composed mode plus the fixed remainder.

        This differs from :attr:`primary_mode_photon_count` by a constant, so the two
        curves have the same shape and the constant is the power the unvarying modes
        carry.
        """
        return self.primary_mode_photon_count + self.secondary_mode_photon_count

    @property
    def relative_variation(self) -> float:
        """Mean deviation power as a fraction of mean composed-mode power.

        The single number answering whether the OPR basis is doing anything: ``0.0`` for
        an ensemble that does not vary across the scan, and growing with the share of the
        illumination that the weights move around. Unlike the per-mode
        :attr:`OPRModeStatistics.variance_fraction` split, this keeps the cross terms
        between modes and so is exact for a non-orthogonal basis too.

        Returns ``0.0`` when the probe carries no power.
        """
        if self.primary_mode_photon_count.size == 0:
            return 0.0

        mean_primary = self.primary_mode_photon_count.mean()

        if mean_primary <= 0.0:
            return 0.0

        return float(self.deviation_photon_count.mean() / mean_primary)

    def get_mean_weight(self) -> RealArrayType:
        """Across-scan mean of each coherent mode's weight, shape ``(num_modes,)``."""
        return numpy.array([stat.mean_weight for stat in self.mode_statistics])

    def save_npz(self, file_path: Path) -> None:
        numpy.savez_compressed(
            file_path,
            allow_pickle=False,
            opr_weight=self.opr_weight,
            primary_mode_photon_count=self.primary_mode_photon_count,
            deviation_photon_count=self.deviation_photon_count,
            total_photon_count=self.total_photon_count,
            secondary_mode_photon_count=self.secondary_mode_photon_count,
            mean_weight=self.get_mean_weight(),
            weight_deviation=numpy.array([stat.weight_deviation for stat in self.mode_statistics]),
            variance_fraction=numpy.array(
                [stat.variance_fraction for stat in self.mode_statistics]
            ),
            effective_mode_count=self.effective_mode_count,
            relative_variation=self.relative_variation,
        )


def _evaluate_weight_quadratic_form(weight: RealArrayType, gram: RealArrayType) -> RealArrayType:
    """Row-wise ``w G w`` over a Hermitian Gram matrix's real part, floored at zero.

    Algebraically each row evaluates a sum of squared magnitudes and so cannot be
    negative, but routing it through the Gram matrix subtracts large terms: a weight row
    that nearly annihilates the basis can land a hair below zero by roundoff. A power
    must not be negative, so the floor applies unconditionally rather than at a
    caller-chosen tolerance.
    """
    value = numpy.einsum('nc,cd,nd->n', weight, gram, weight)
    return numpy.maximum(value, 0.0)


def compute_opr_mode_series(
    probes: ProbeEnsemble, *, variance_fraction_threshold: float = 0.95
) -> OPRModeSeries:
    """Reduce an OPR probe ensemble to per-position diagnostics.

    A probe ensemble composes incoherent mode 0 at probe position ``i`` as
    ``sum_c w[i, c] * A[c, 0]`` over the coherent basis ``A`` and leaves every other
    incoherent mode alone. Each quantity reported here is therefore a quadratic form in
    the weight row against the Hermitian Gram matrix ``G[c, d] = sum_pixels A[c, 0] *
    conj(A[d, 0])``, and no per-position probe is ever built: cost scales as
    ``num_coherent_modes**2`` in both the pixel count and the position count, where
    materializing the ensemble would scale in the pixel count per position.

    Only the real part of the Gram matrix contributes. The weights are real, so the
    product ``w[i, c] * w[i, d]`` is symmetric in its two indices while the Gram matrix's
    anti-Hermitian part is antisymmetric, and that contraction vanishes exactly. The Gram
    matrix is accumulated in double precision whatever the probe's own dtype, since a
    single-precision probe would otherwise sum one term per pixel in single precision.

    An ensemble with no OPR weights names a single probe position whose composed mode is
    the basis's first mode, which is the weight row this reports for it.

    Args:
        probes: Probe ensemble to measure, with or without an OPR basis.
        variance_fraction_threshold: Share of the across-scan variance that
            :attr:`OPRModeSeries.effective_mode_count` must reach. Lowering it reports
            fewer modes as sufficient; raising it toward one reports more.

    Raises:
        ValueError: If ``variance_fraction_threshold`` is outside ``(0, 1]``.
    """
    if not 0.0 < variance_fraction_threshold <= 1.0:
        raise ValueError(
            f'Variance fraction threshold must be in (0, 1]; got {variance_fraction_threshold}!'
        )

    array = probes.get_array()
    num_coherent_modes = probes.num_coherent_modes
    weights = probes.get_opr_weights_or_none()

    if weights is None:
        # With no weights the composed mode is the basis's first mode unchanged, which
        # is what a single row of unit weight on that mode reproduces.
        opr_weight = numpy.eye(1, num_coherent_modes)
    else:
        opr_weight = numpy.asarray(weights, dtype=numpy.float64)

    basis = array[:, 0, :, :].reshape(num_coherent_modes, -1).astype(numpy.complex128)
    gram: RealArrayType = (basis @ basis.conj().T).real

    mean_weight = (
        opr_weight.mean(axis=0) if opr_weight.size > 0 else numpy.zeros(num_coherent_modes)
    )
    primary_mode_photon_count = _evaluate_weight_quadratic_form(opr_weight, gram)
    deviation_photon_count = _evaluate_weight_quadratic_form(opr_weight - mean_weight, gram)

    secondary_mode_photon_count = float(
        numpy.sum(numpy.square(numpy.absolute(array[0, 1:, :, :])), dtype=numpy.float64)
    )

    weight_deviation = (
        opr_weight.std(axis=0) if opr_weight.size > 0 else numpy.zeros(num_coherent_modes)
    )
    mode_contribution = numpy.square(weight_deviation) * numpy.diagonal(gram)
    total_contribution = mode_contribution.sum()

    if total_contribution > 0.0:
        variance_fraction = mode_contribution / total_contribution
        # Count the largest contributors first: the question the count answers is how
        # many modes are worth keeping, not where they sit in the basis.
        ranked = numpy.sort(variance_fraction)[::-1]
        cumulative = numpy.cumsum(ranked)
        reached = numpy.flatnonzero(cumulative >= variance_fraction_threshold)
        effective_mode_count = int(reached[0]) + 1 if reached.size > 0 else int(num_coherent_modes)
    else:
        variance_fraction = numpy.zeros(num_coherent_modes)
        effective_mode_count = 0

    return OPRModeSeries(
        opr_weight=opr_weight,
        primary_mode_photon_count=primary_mode_photon_count,
        deviation_photon_count=deviation_photon_count,
        secondary_mode_photon_count=secondary_mode_photon_count,
        mode_statistics=tuple(
            OPRModeStatistics(
                mean_weight=float(mean_weight[mode]),
                weight_deviation=float(weight_deviation[mode]),
                variance_fraction=float(variance_fraction[mode]),
            )
            for mode in range(num_coherent_modes)
        ),
        effective_mode_count=effective_mode_count,
    )


def _centered_grid_indexes(
    source_pixel_m: float, source_px: int, target_pixel_m: float, target_px: int
) -> RealArrayType:
    """Fractional source indexes sampled by each target pixel of a grid sharing its axis.

    A probe grid's beam axis sits at index ``N // 2``, so the two grids share an axis and
    differ only in pitch and extent.
    """
    offsets_px = numpy.arange(target_px) - target_px // 2
    return offsets_px * (target_pixel_m / source_pixel_m) + source_px // 2


def resample_probe_ensemble(
    probes: ProbeEnsemble,
    target_geometry: ProbeGeometry,
    *,
    rel_tol: float = 1.0e-9,
    interpolation_order: int = 3,
) -> ProbeEnsemble:
    """Re-express ``probes`` on ``target_geometry``, preserving the integrated power.

    A probe saved by a previous run samples the illumination at that run's pixel size,
    which the photon energy and the detector distance fix. Reusing it against a different
    geometry without resampling starts the reconstruction from an illumination of the
    wrong physical size. This compares the two pitches and, when they disagree,
    interpolates every coherent and incoherent mode onto the target grid.

    A probe carries no world center, so both grids are centered on their own arrays and
    the resampling separates into one pass per axis
    (:func:`ptychodus.api.interpolate.resample_complex_on_grid`). The interpolant is a
    B-spline on the real and imaginary parts, linear in the field, so every mode is
    resampled consistently with its OPR weights and the result does not depend on the
    probe's arbitrary global phase. Content beyond the
    source is zero: outside the frame there is no illumination, which is the answer, not
    a filler. That is what distinguishes this from an object, where the same fill would
    assert an opaque border.

    Amplitudes scale by ``sqrt(target pixel area / source pixel area)`` so that
    ``sum(abs(P)**2)`` -- the photon count the probe carries -- comes through unchanged
    while the field it represents stays the same physical illumination.

    Returns ``probes`` itself when there is nothing to do: no pixel geometry to compare
    against, an axis too short to interpolate along, or pitches agreeing within
    ``rel_tol``. Returning the input itself keeps this a true no-op for callers that
    rebuild on every settings notification, which the interpolator by itself is not.

    Args:
        probes: Probe ensemble to re-express, typically an initial guess read from a file.
        target_geometry: Grid implied by the run's detector and illumination geometry.
        rel_tol: Largest relative pitch difference that still names the same sampling.
        interpolation_order: Spline order of the resampling. Lowering it is faster and
            blurs the probe's fringes.
    """
    try:
        pixel_geometry = probes.get_pixel_geometry()
    except ValueError:
        logger.debug('Probe records no pixel size; taking it to be at the run sampling.')
        return probes

    width_agrees = math.isclose(
        pixel_geometry.width_m, target_geometry.pixel_width_m, rel_tol=rel_tol
    )
    height_agrees = math.isclose(
        pixel_geometry.height_m, target_geometry.pixel_height_m, rel_tol=rel_tol
    )

    if width_agrees and height_agrees:
        return probes

    if probes.width_px < 2 or probes.height_px < 2:
        logger.warning(
            f'Probe is {probes.width_px} x {probes.height_px} px and cannot be resampled to '
            'the run sampling; leaving it at its own pixel size.'
        )
        return probes

    logger.info(
        'Probe pixel size is %s x %s and the run samples at %s x %s; resampling from '
        '%d x %d to %d x %d px.',
        format_length(pixel_geometry.width_m),
        format_length(pixel_geometry.height_m),
        format_length(target_geometry.pixel_width_m),
        format_length(target_geometry.pixel_height_m),
        probes.width_px,
        probes.height_px,
        target_geometry.width_px,
        target_geometry.height_px,
    )

    columns = _centered_grid_indexes(
        pixel_geometry.width_m,
        probes.width_px,
        target_geometry.pixel_width_m,
        target_geometry.width_px,
    )
    rows = _centered_grid_indexes(
        pixel_geometry.height_m,
        probes.height_px,
        target_geometry.pixel_height_m,
        target_geometry.height_px,
    )

    resampled = resample_complex_on_grid(
        probes.get_array(), rows, columns, order=interpolation_order
    )

    source_area_m2 = pixel_geometry.width_m * pixel_geometry.height_m
    target_area_m2 = target_geometry.pixel_width_m * target_geometry.pixel_height_m

    return ProbeEnsemble(
        array=resampled * numpy.sqrt(target_area_m2 / source_area_m2),
        opr_weights=probes.get_opr_weights_or_none(),
        pixel_geometry=target_geometry.get_pixel_geometry(),
    )


def _center_crop_or_pad(array: ComplexArrayType, height_px: int, width_px: int) -> ComplexArrayType:
    """Cut or zero-pad the trailing two axes of *array* to ``(height_px, width_px)`` about its beam axis.

    The beam axis is pixel ``N // 2`` of each axis, so it lands on pixel ``N // 2`` of
    the result whatever the parity of either size.
    """
    source_height_px, source_width_px = array.shape[-2:]
    kept_height_px = min(source_height_px, height_px)
    kept_width_px = min(source_width_px, width_px)
    source_row = source_height_px // 2 - kept_height_px // 2
    source_column = source_width_px // 2 - kept_width_px // 2
    target_row = height_px // 2 - kept_height_px // 2
    target_column = width_px // 2 - kept_width_px // 2
    result = numpy.zeros((*array.shape[:-2], height_px, width_px), dtype=array.dtype)
    result[
        ...,
        target_row : target_row + kept_height_px,
        target_column : target_column + kept_width_px,
    ] = array[
        ...,
        source_row : source_row + kept_height_px,
        source_column : source_column + kept_width_px,
    ]
    return result


def fit_probe_ensemble(probes: ProbeEnsemble, target_geometry: ProbeGeometry) -> ProbeEnsemble:
    """Re-express ``probes`` on ``target_geometry``, pitch and extent both.

    :func:`resample_probe_ensemble` matches the pitch; a frame of another size at that
    pitch is then cropped or zero-padded about its beam axis, with zeros where no light
    fell. Cropping drops whatever illumination lay outside the target frame; padding
    preserves the photon count exactly.

    Returns ``probes`` itself when both already agree.
    """
    resampled = resample_probe_ensemble(probes, target_geometry)

    if (resampled.height_px, resampled.width_px) == (
        target_geometry.height_px,
        target_geometry.width_px,
    ):
        return resampled

    return ProbeEnsemble(
        _center_crop_or_pad(
            resampled.get_array(), target_geometry.height_px, target_geometry.width_px
        ),
        resampled.get_opr_weights_or_none(),
        target_geometry.get_pixel_geometry(),
    )


class OPRWeightPolicy(Enum):
    """How a loaded probe's OPR weights are reconciled with the current probe positions."""

    KEEP = auto()
    """Use the weights unchanged, and reject a probe sized for a different scan."""

    AVERAGE = auto()
    """Give every probe position the mean of the loaded weight rows.

    The coherent-mode basis survives and every position starts from the ensemble average
    of the scan that solved it, so the reconstruction refines per-position variation from
    a neutral start rather than from another scan's.
    """

    REINITIALIZE = auto()
    """Start the weights over: unit weight on the primary mode, noise on the rest.

    This is the state a fresh OPR run begins from. The loaded coherent modes are kept as
    a basis while the weights carry nothing from the scan that solved them.
    """

    COLLAPSE = auto()
    """Combine the coherent modes under the mean weight row into a single coherent mode.

    The result is the ensemble-average illumination the reconstruction solved for,
    expressed without an OPR basis.
    """

    DISCARD = auto()
    """Keep coherent mode 0 and drop the remaining modes along with the weights."""


def _pixel_geometry_or_none(probes: ProbeEnsemble) -> PixelGeometry | None:
    """Pixel geometry of ``probes``, or ``None`` when it records none."""
    try:
        return probes.get_pixel_geometry()
    except ValueError:
        return None


def conform_opr_weights(
    rng: numpy.random.Generator,
    probes: ProbeEnsemble,
    num_positions: int,
    policy: OPRWeightPolicy,
    *,
    small_value: float = 1.0e-6,
) -> ProbeEnsemble:
    """Re-express ``probes`` so its OPR weights describe ``num_positions`` probe positions.

    OPR weights carry one row per probe position, so a probe solved on one scan cannot
    be the initial guess for a reconstruction of another without a decision about what those rows mean
    there. ``policy`` names that decision; see :class:`OPRWeightPolicy`.

    The transform is unconditional: a probe whose weights already have ``num_positions``
    rows is still averaged, reinitialized or collapsed when asked. A caller that only
    wants to resolve a disagreement compares the row count itself and skips the call.

    A probe with no OPR weights and a single coherent mode names no basis to act on and
    is returned unchanged under every policy. With no weights but several coherent modes,
    :attr:`OPRWeightPolicy.COLLAPSE` has no mean row to weight by and reduces to
    :attr:`OPRWeightPolicy.DISCARD`, while :attr:`OPRWeightPolicy.REINITIALIZE` builds the
    weights the modes lack.

    :attr:`OPRWeightPolicy.COLLAPSE` applies the mean row across every incoherent mode,
    where :meth:`ProbeEnsemble.get_probe` only ever rewrites incoherent mode 0 from the
    coherent basis.

    Args:
        rng: Random generator for :attr:`OPRWeightPolicy.REINITIALIZE`; unused otherwise.
        probes: Probe ensemble to re-express, typically an initial guess read from a file.
        num_positions: Number of probe positions the result must describe.
        policy: How the loaded weights carry over.
        small_value: Scale of the Gaussian noise :attr:`OPRWeightPolicy.REINITIALIZE` puts
            on the non-primary modes. Larger values let the reconstruction move off the
            primary mode sooner, at the cost of starting further from the probe the modes
            were solved for.

    Raises:
        ValueError: If ``num_positions`` is not positive, or if ``policy`` is
            :attr:`OPRWeightPolicy.KEEP` and the weights describe a different number of
            probe positions.
    """
    if num_positions < 1:
        raise ValueError(f'Number of probe positions must be positive; got {num_positions}!')

    array = probes.get_array()
    weights = probes.get_opr_weights_or_none()
    num_cmodes = probes.num_coherent_modes
    pixel_geometry = _pixel_geometry_or_none(probes)

    if weights is None and num_cmodes < 2:
        # Nothing here names an OPR basis, so there is nothing to reconcile.
        return probes

    match policy:
        case OPRWeightPolicy.KEEP:
            if weights is not None and weights.shape[0] != num_positions:
                raise ValueError(
                    'OPR weights describe a different scan!'
                    f' weight rows={weights.shape[0]}'
                    f' probe positions={num_positions}'
                )

            return probes
        case OPRWeightPolicy.AVERAGE if weights is not None:
            mean_row = weights.mean(axis=0)
            return ProbeEnsemble(
                array=array,
                opr_weights=numpy.broadcast_to(mean_row, (num_positions, num_cmodes)).copy(),
                pixel_geometry=pixel_geometry,
            )
        case OPRWeightPolicy.AVERAGE:
            # Several coherent modes, but no weight rows to average over.
            return probes
        case OPRWeightPolicy.REINITIALIZE:
            reinitialized = small_value * rng.normal(size=(num_positions, num_cmodes))
            reinitialized[:, 0] = 1.0
            return ProbeEnsemble(
                array=array,
                opr_weights=reinitialized,
                pixel_geometry=pixel_geometry,
            )
        case OPRWeightPolicy.COLLAPSE if weights is not None:
            mean_row = weights.mean(axis=0)
            return ProbeEnsemble(
                array=numpy.tensordot(mean_row, array, axes=1).astype(array.dtype),
                opr_weights=None,
                pixel_geometry=pixel_geometry,
            )
        case _:
            # DISCARD, and COLLAPSE with no mean row to weight by. Copying rather than
            # slicing keeps the discarded modes from staying resident behind a view of
            # the original buffer.
            return ProbeEnsemble(
                array=array[:1].copy(),
                opr_weights=None,
                pixel_geometry=pixel_geometry,
            )


def pair_opr_weights(
    probes: ProbeEnsemble,
    position_indexes: IntegerArrayType,
    target_indexes: IntegerArrayType,
    *,
    keep: BooleanArrayType | None = None,
) -> ProbeEnsemble:
    """Re-express ``probes`` so its OPR weight rows pair with ``target_indexes``.

    OPR weights carry one row per probe position, keyed by ``position_indexes``. The rows
    are paired as positions are: rows sharing an index average into one anchor, a target
    between anchors takes the linearly interpolated row, and a target outside the range
    of the anchors is left out. The result holds one row per target in range, in target
    order. With ``keep``, only the positions it marks take part, as when an index filter
    has removed the rest. A probe with no OPR weights is returned unchanged.

    Raises:
        ValueError: If the OPR weights do not have one row per probe position.
    """
    weights = probes.get_opr_weights_or_none()

    if weights is None:
        return probes

    if weights.shape[0] != position_indexes.size:
        raise ValueError(
            f'OPR weights have {weights.shape[0]} rows but the product has'
            f' {position_indexes.size} probe positions; each row belongs to one probe position.'
            ' Choose an OPR weight policy (Average or Reinitialize) to conform them.'
        )

    if keep is not None:
        position_indexes = position_indexes[keep]
        weights = weights[keep]

    _, paired = interpolate_at_indexes(position_indexes, weights, target_indexes)
    return ProbeEnsemble(
        array=probes.get_array(),
        opr_weights=paired.astype(weights.dtype),
        pixel_geometry=_pixel_geometry_or_none(probes),
    )


def compute_probe_power_by_index(
    probes: ProbeEnsemble, positions: Sequence[ProbePosition]
) -> dict[int, float]:
    """The power ``sum_k ||P_jk||^2`` of each position's probe, keyed by scan index.

    The power is what the probe carries onto the sample at each position, so dividing a
    detector sum by it corrects for the incident intensity the probe models. Without OPR
    weights one probe describes every position and the power is the same everywhere, so
    the mapping is empty. Positions sharing a scan index average into one value, as
    :meth:`~ptychodus.api.probe_positions.ProbePositionSequence.get_i0_by_index` averages
    I0.

    Raises:
        ValueError: If the OPR weights do not have one row per position.
    """
    weights = probes.get_opr_weights_or_none()

    if weights is None:
        return {}

    if weights.shape[0] != len(positions):
        raise ValueError(
            f'OPR weights have {weights.shape[0]} rows but there are {len(positions)}'
            ' probe positions; each row belongs to one probe position.'
        )

    array = probes.get_array()
    basis = array[:, 0, :, :].reshape(array.shape[0], -1)
    # The weights are real, so the mixed mode's power is the quadratic form w^T Re(U^H U) w.
    gram = numpy.real(basis.conj() @ basis.T)
    mixed_power = numpy.einsum('jr,rs,js->j', weights, gram, weights)
    stable_power = float(numpy.sum(numpy.square(numpy.abs(array[0, 1:, :, :]))))
    indexes = numpy.fromiter((position.index for position in positions), dtype=numpy.intp)
    unique_indexes = numpy.unique(indexes)
    _, power = interpolate_at_indexes(indexes, mixed_power + stable_power, unique_indexes)
    return {int(index): float(value) for index, value in zip(unique_indexes, power, strict=True)}


def normalize_by_probe_power(
    moments: DiffractionMoments, probes: ProbeEnsemble, positions: Sequence[ProbePosition]
) -> DiffractionMoments:
    """Divide each detector sum by the power the probe carries at its position.

    The detector sum is the sample's transmission times the incident intensity, and the
    incident intensity is the probe's: with OPR weights it varies from position to
    position, and each sum is scaled by ``mean(p) / p_j`` over the power ``p_j`` of
    :func:`compute_probe_power_by_index`, paired with the patterns
    by index as positions are. A pattern outside the range of the position indexes keeps
    unit scale. Without OPR weights the probe is the same everywhere and the moments are
    returned unchanged.
    """
    power_by_index = compute_probe_power_by_index(probes, positions)

    if not power_by_index:
        return moments

    in_range, power = interpolate_at_indexes(
        numpy.fromiter(power_by_index.keys(), dtype=numpy.intp),
        numpy.fromiter(power_by_index.values(), dtype=numpy.float64),
        moments.indexes,
    )
    usable = numpy.isfinite(power) & (power > 0.0)
    scale = numpy.ones(moments.indexes.shape)

    if usable.any():
        rows = numpy.flatnonzero(in_range)[usable]
        scale[rows] = numpy.mean(power[usable]) / power[usable]
        logger.info('Scaling the detector sums by the probe power at each position.')

    return moments.scale_detector_sums(scale)


class ProbeFileReader(FileReader[ProbeEnsemble]):
    """Plugin interface for reading probe sequences."""


class ProbeFileWriter(FileWriter[ProbeEnsemble]):
    """Plugin interface for writing probe sequences."""
