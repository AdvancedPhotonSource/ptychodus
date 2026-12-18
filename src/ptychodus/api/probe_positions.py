"""Probe position data structures and file I/O plugin interfaces."""

from __future__ import annotations
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import cast, overload, Final, TypeVar
import logging
import math

import numpy

from .files import FileReader, FileWriter
from .interpolate import interpolate_at_indexes, match_at_indexes
from .typing import BooleanArrayType, IntegerArrayType, RealArrayType


logger = logging.getLogger(__name__)

# Stride for line-major scan indexes: a point on scan line `line`, at column `column`
# within that line, is numbered `line * RASTER_LINE_INDEX_STRIDE + column`.
#
# Flattening a raster by running count instead ties the numbering to how many points
# each side of the pairing happens to hold. A fly scan drives the positioner over more
# points per line than the detector records, so a running count numbers the same physical
# point differently in the two files and the association slides by the surplus, one line's
# worth at a time, without ever failing to find a match. Line-major numbering names the
# point rather than counting arrivals, so the two agree by construction: surplus commanded
# points simply go unclaimed, a short line claims fewer, and a detector line past the end
# of the positioner record falls outside the position range.
#
# The stride bounds the points per line, and a scan line of a million points is not
# reachable at any dwell time an instrument runs. Readers that adopt this numbering must
# share this value and reject a line that reaches it, since a longer line would run into
# the next line's numbers.
RASTER_LINE_INDEX_STRIDE: Final = 1_000_000

_ArrayT = TypeVar('_ArrayT', bound=numpy.ndarray)


def _read_only(array: _ArrayT) -> _ArrayT:
    """Return a non-writeable view, so a bulk accessor cannot become a back door to mutation."""
    view = array.view()
    view.flags.writeable = False
    return cast(_ArrayT, view)


@dataclass(frozen=True)
class ProbePosition:
    """Probe position with its scan index and (x, y) physical coordinates in meters.

    `i0` is the I0 reading recorded for the exposure -- an upstream ion
    chamber, diode or scaler -- in the units the instrument records it, photons only once
    calibrated by :attr:`ptychodus.api.product.ProductMetadata.i0_photons_per_count`.
    """

    index: int
    x_m: float
    y_m: float
    i0: float | None = None


@dataclass(frozen=True)
class ProbePositionsGeometry:
    """Bounding box and total path length of a set of probe positions."""

    minimum_x_m: float = +numpy.inf
    maximum_x_m: float = -numpy.inf
    minimum_y_m: float = +numpy.inf
    maximum_y_m: float = -numpy.inf
    length_m: float = 0.0

    @property
    def width_m(self) -> float:
        return self.maximum_x_m - self.minimum_x_m

    @property
    def height_m(self) -> float:
        return self.maximum_y_m - self.minimum_y_m

    @property
    def center_x_m(self) -> float:
        return self.minimum_x_m + self.width_m / 2.0

    @property
    def center_y_m(self) -> float:
        return self.minimum_y_m + self.height_m / 2.0


class ProbePositionSequence(Sequence[ProbePosition]):
    """Memory-efficient sequence of ProbePosition objects backed by numpy arrays."""

    def __init__(self, point_seq: Sequence[ProbePosition] | None = None) -> None:
        indexes: list[int] = []
        coordinates_m: list[float] = []
        i0_values: list[float] = []

        if point_seq is not None:
            for point in point_seq:
                indexes.append(point.index)
                coordinates_m.append(point.y_m)
                coordinates_m.append(point.x_m)
                if point.i0 is not None:
                    i0_values.append(point.i0)

        self._indexes = numpy.array(indexes, dtype=numpy.intp)
        self._coordinates_m = numpy.reshape(coordinates_m, (-1, 2))
        # All-or-nothing invariant: either every input point supplies i0
        # or none of them do. A mix indicates a reader bug; refuse the input so it surfaces
        # immediately rather than silently degrading downstream weighting. Invalid readings
        # are bad data rather than a bad reader, so they discard the I0 instead.
        num_points = len(indexes)
        if len(i0_values) == 0:
            self._i0: RealArrayType | None = None
        elif len(i0_values) == num_points:
            counts_array = numpy.asarray(i0_values, dtype=numpy.float64)
            bad = ~numpy.isfinite(counts_array) | (counts_array < 0.0)
            if bad.any():
                first = int(numpy.argmax(bad))
                logger.warning(
                    f'{numpy.count_nonzero(bad)} of {num_points} I0 readings are not finite and'
                    f' non-negative, the first {counts_array[first]!r} at scan index'
                    f' {indexes[first]}; I0 is discarded, so beam decay goes uncorrected.'
                )
                self._i0 = None
            else:
                self._i0 = counts_array
        else:
            raise ValueError(
                'ProbePositionSequence requires i0 on every point or none; '
                f'got {len(i0_values)} populated out of {num_points}.'
            )

    def copy(self) -> ProbePositionSequence:
        seq = ProbePositionSequence()
        seq._indexes = self._indexes.copy()
        seq._coordinates_m = self._coordinates_m.copy()
        seq._i0 = None if self._i0 is None else self._i0.copy()
        return seq

    def without_i0(self) -> ProbePositionSequence:
        """Return these probe positions without their I0 readings.

        The backing arrays are shared, which is safe because this class exposes no mutators.
        """
        seq = ProbePositionSequence()
        seq._indexes = self._indexes
        seq._coordinates_m = self._coordinates_m
        seq._i0 = None
        return seq

    @overload
    def __getitem__(self, index: int) -> ProbePosition: ...

    @overload
    def __getitem__(self, index: slice) -> ProbePositionSequence: ...

    def __getitem__(self, index: int | slice) -> ProbePosition | ProbePositionSequence:
        if isinstance(index, slice):
            # Slice the backing arrays directly rather than materializing a
            # ProbePosition per element. Basic numpy slicing returns views; that
            # is safe because this class exposes no mutators.
            seq = ProbePositionSequence()
            seq._indexes = self._indexes[index]
            seq._coordinates_m = self._coordinates_m[index, :]
            seq._i0 = None if self._i0 is None else self._i0[index]
            return seq

        i0: float | None = None
        if self._i0 is not None:
            i0 = float(self._i0[index])

        return ProbePosition(
            index=self._indexes[index],
            x_m=self._coordinates_m[index, -1],
            y_m=self._coordinates_m[index, -2],
            i0=i0,
        )

    def __len__(self) -> int:
        return self._indexes.size

    def get_indexes(self) -> IntegerArrayType:
        """Return the scan-index array, read-only and row-aligned with the coordinates.

        Scan indexes are what patterns and positions are paired by; they are not row
        numbers. Readers may supply values that are non-monotonic, non-contiguous or
        duplicated -- a fly scan repeats a trigger number across its bursts -- so
        select on the values rather than assuming ``arange(len(self))``.
        """
        return _read_only(self._indexes)

    def get_coordinates_x_m(self) -> RealArrayType:
        """Return the x coordinates in meters, read-only and row-aligned with the indexes."""
        return _read_only(self._coordinates_m[:, -1])

    def get_coordinates_y_m(self) -> RealArrayType:
        """Return the y coordinates in meters, read-only and row-aligned with the indexes."""
        return _read_only(self._coordinates_m[:, -2])

    def get_i0(self) -> RealArrayType | None:
        """Return the per-position I0 readings, or ``None`` when none were recorded or valid.

        The all-or-nothing invariant guaranteed at construction means the returned array,
        when non-None, is fully populated and 1:1 aligned with the index / coordinate arrays.
        See :class:`ProbePosition` for their units.
        """
        return self._i0

    def get_i0_by_index(self) -> dict[int, float]:
        """Return the I0 readings keyed by scan index, empty when the reader recorded none.

        Positions sharing a scan index average into one reading, so the mapping pairs with
        diffraction patterns by index as the positions themselves do.
        """
        counts = self._i0

        if counts is None or counts.size == 0:
            return {}

        unique_indexes = numpy.unique(self._indexes)
        _, unique_counts = interpolate_at_indexes(self._indexes, counts, unique_indexes)
        return {
            int(index): float(count)
            for index, count in zip(unique_indexes, unique_counts, strict=True)
        }

    def interpolate_at_indexes(
        self, indexes: IntegerArrayType
    ) -> tuple[BooleanArrayType, ProbePositionSequence]:
        """The positions at other scan indexes, and which of those indexes have one.

        Positions sharing an index average into one anchor, an index between anchors
        takes the linearly interpolated position, and an index outside the range of the
        anchors is left out rather than extrapolated. Returns the mask over *indexes*
        marking those in range, and their positions in the order of *indexes*; photon
        counts are not carried.
        """
        in_range, yx_m = interpolate_at_indexes(self._indexes, self._coordinates_m, indexes)
        seq = ProbePositionSequence()
        seq._indexes = numpy.asarray(indexes, dtype=numpy.intp)[in_range]
        seq._coordinates_m = numpy.reshape(yx_m, (-1, 2))
        return in_range, seq

    def match_indexes(
        self, other: ProbePositionSequence
    ) -> tuple[IntegerArrayType, RealArrayType, RealArrayType]:
        """Pair these positions with *other*'s at the scan indexes both sequences have.

        Positions sharing an index average into one per side, and an index present on
        only one side is left out: nothing is interpolated, so every pair is two recorded
        positions. Returns the shared indexes in ascending order and the ``(N, 2)``
        packed ``(x, y)`` coordinates in meters of this sequence and of *other*.
        """
        shared = numpy.intersect1d(self._indexes, other._indexes)
        _, self_yx_m = match_at_indexes(self._indexes, self._coordinates_m, shared)
        _, other_yx_m = match_at_indexes(other._indexes, other._coordinates_m, shared)
        return (
            shared,
            numpy.ascontiguousarray(numpy.reshape(self_yx_m, (-1, 2))[:, ::-1]),
            numpy.ascontiguousarray(numpy.reshape(other_yx_m, (-1, 2))[:, ::-1]),
        )

    @property
    def nbytes(self) -> int:
        total = self._indexes.nbytes + self._coordinates_m.nbytes
        if self._i0 is not None:
            total += self._i0.nbytes
        return total

    def __repr__(self) -> str:
        return f'{self._coordinates_m.dtype}{self._coordinates_m.shape}'


class ProbePositionParseError(Exception):
    """Raised when a probe position file cannot be parsed."""

    pass


class ProbePositionFileReader(FileReader[ProbePositionSequence]):
    """Plugin interface for reading probe position files."""


class ProbePositionFileWriter(FileWriter[ProbePositionSequence]):
    """Plugin interface for writing probe position files."""


def select_central_positions(
    positions: ProbePositionSequence, max_positions: int
) -> IntegerArrayType:
    """The rows of *positions* inside a box centred on the scan holding about *max_positions*.

    The box has the scan's aspect ratio and the fraction ``max_positions / len(positions)``
    of its bounding area, so a uniformly sampled scan keeps its spacing; a strided subset
    would widen it. Every row is kept when *max_positions* reaches the number of positions.
    """
    num_positions = len(positions)

    if max_positions >= num_positions:
        return numpy.arange(num_positions)

    xy = numpy.column_stack((positions.get_coordinates_x_m(), positions.get_coordinates_y_m()))
    centre = 0.5 * (xy.min(axis=0) + xy.max(axis=0))
    half = 0.5 * (xy.max(axis=0) - xy.min(axis=0)) * math.sqrt(max_positions / num_positions)
    return numpy.flatnonzero(numpy.all(numpy.abs(xy - centre) <= half, axis=1))


def calculate_probe_positions_geometry(
    positions: Iterable[ProbePosition],
) -> ProbePositionsGeometry | None:
    """Compute the bounding box and total path length of a set of probe positions; returns None if empty.

    ``positions`` is iterated twice (once for the bounding box, once for the
    path length), so it must be a re-iterable sequence. Passing a one-shot
    generator will silently report ``length_m=0``.
    """
    minimum_x_m = +numpy.inf
    maximum_x_m = -numpy.inf
    minimum_y_m = +numpy.inf
    maximum_y_m = -numpy.inf
    length_m = 0.0

    for point in positions:
        if point.x_m < minimum_x_m:
            minimum_x_m = point.x_m

        if maximum_x_m < point.x_m:
            maximum_x_m = point.x_m

        if point.y_m < minimum_y_m:
            minimum_y_m = point.y_m

        if maximum_y_m < point.y_m:
            maximum_y_m = point.y_m

    is_empty_x = maximum_x_m < minimum_x_m
    is_empty_y = maximum_y_m < minimum_y_m

    if is_empty_x or is_empty_y:
        return None

    for point_l, point_r in pairwise(positions):
        dx = point_r.x_m - point_l.x_m
        dy = point_r.y_m - point_l.y_m
        length_m += numpy.hypot(dx, dy)

    return ProbePositionsGeometry(
        minimum_x_m=minimum_x_m,
        maximum_x_m=maximum_x_m,
        minimum_y_m=minimum_y_m,
        maximum_y_m=maximum_y_m,
        length_m=length_m,
    )


def pair_positions_with_indexes(
    indexes: IntegerArrayType, probe_positions: Iterable[ProbePosition], *, what: str
) -> tuple[BooleanArrayType, ProbePositionSequence]:
    """The *indexes* a position pairs with, and those positions, in index order.

    Rows pair with positions by index: duplicate positions average, a row between
    positions takes an interpolated one, and a row outside the range of position
    indexes is left out. *what* names the rows in messages.

    Raises:
        ValueError: when no position pairs with any index.
    """
    paired, paired_positions = ProbePositionSequence(list(probe_positions)).interpolate_at_indexes(
        indexes
    )
    num_skipped = int(numpy.count_nonzero(~paired))

    if num_skipped > 0:
        logger.debug(f'Skipping {num_skipped} {what}s outside the position indexes.')

    if not paired.any():
        raise ValueError(f'No probe position pairs with any {what} index!')

    return paired, paired_positions
