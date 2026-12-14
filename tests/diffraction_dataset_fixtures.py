"""Hand-built diffraction arrays and datasets shared by the assemble-layer tests.

``test_assemble`` and ``test_diffraction_summary`` both drive the pure assembly
layer over synthetic arrays, so the fakes live here rather than being forked
per module. The two differ only in pattern shape, which is a parameter below.

Every fake implements :class:`DiffractionArray` on its real signature,
``read_region`` keyword included, so a crop path reaches them as it reaches a real
array.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
import logging
import threading

import numpy

from ptychodus.api.diffraction import (
    BadPixels,
    CropRegion,
    DiffractionArray,
    DiffractionDatasetLayoutNode,
    DiffractionIndexes,
    DiffractionMetadata,
    DiffractionPatterns,
    SimpleDiffractionArray,
    SimpleDiffractionDataset,
)
from ptychodus.api.geometry import ImageExtent, PixelGeometry

GEOMETRY = PixelGeometry(width_m=75e-6, height_m=75e-6)

# Long enough that a correctly released gate never reaches it, short enough that a
# test which forgets to release still ends. It is a deadlock guard, not a
# synchronization mechanism -- see BlockingArray.timed_out.
GATE_TIMEOUT_SEC = 10.0


def make_array(
    label: str, first_index: int, num_patterns: int, fill: int, *, pattern_shape: tuple[int, int]
) -> SimpleDiffractionArray:
    """A constant-valued array whose indexes run from `first_index`."""
    height, width = pattern_shape
    patterns = numpy.full((num_patterns, height, width), fill, dtype=numpy.int32)
    indexes = numpy.arange(first_index, first_index + num_patterns, dtype=numpy.intp)
    return SimpleDiffractionArray(label, indexes, patterns)


def _resolve_pattern_dtype(
    arrays: Sequence[DiffractionArray], pattern_dtype: numpy.typing.DTypeLike | None
) -> numpy.dtype:
    if pattern_dtype is not None:
        return numpy.dtype(pattern_dtype)

    return arrays[0].get_patterns().dtype if arrays else numpy.dtype(numpy.uint16)


def make_dataset(
    arrays: Sequence[DiffractionArray],
    pattern_shape: tuple[int, int],
    bad_pixels: BadPixels | None = None,
    num_patterns_per_array: Sequence[int] | None = None,
    pixel_geometry: PixelGeometry | None = GEOMETRY,
    exposure_time_s: float | None = None,
    pattern_dtype: numpy.typing.DTypeLike | None = None,
) -> SimpleDiffractionDataset:
    """Build a dataset over `arrays`, with `pattern_shape` as the detector extent.

    `pattern_dtype` is read off `arrays[0]` when it is not given. Pass it
    explicitly whenever `arrays[0]` is a :class:`BlockingArray`, so that building
    the metadata does not trip the gate before the test has armed it.
    """
    height, width = pattern_shape
    metadata = DiffractionMetadata(
        num_patterns_per_array=(
            [a.get_num_patterns() for a in arrays]
            if num_patterns_per_array is None
            else list(num_patterns_per_array)
        ),
        pattern_dtype=_resolve_pattern_dtype(arrays, pattern_dtype),
        detector_extent=ImageExtent(width_px=width, height_px=height),
        detector_pixel_geometry=pixel_geometry,
        exposure_time_s=exposure_time_s,
    )
    return SimpleDiffractionDataset(
        metadata, DiffractionDatasetLayoutNode.create_root(), arrays, bad_pixels
    )


class FailingArray(DiffractionArray):
    """An array whose read raises, to exercise the error and skip paths."""

    def __init__(self, label: str, error: BaseException, num_patterns: int = 2) -> None:
        self._label = label
        self._error = error
        self._num_patterns = num_patterns

    def get_label(self) -> str:
        return self._label

    def get_indexes(self) -> DiffractionIndexes:
        return numpy.arange(self._num_patterns, dtype=numpy.intp)

    def get_patterns(self, *, read_region: CropRegion | None = None) -> DiffractionPatterns:
        raise self._error

    def get_num_patterns(self) -> int:
        return self._num_patterns


class BlockingArray(DiffractionArray):
    """Parks `inner`'s read on `gate`, to hold a worker at a known point in the fan-out.

    `entered` is set once the read is parked, so a test can wait until a worker is
    definitely inside this array before acting on that fact. `release`, when given,
    then holds the worker after the gate opens until whoever opened it has finished,
    so this worker cannot move on to the next array first.
    """

    def __init__(
        self,
        inner: DiffractionArray,
        gate: threading.Event,
        *,
        release: threading.Event | None = None,
    ) -> None:
        self._inner = inner
        self._gate = gate
        self._release = release
        self.entered = threading.Event()
        self.timed_out = False

    def get_label(self) -> str:
        return self._inner.get_label()

    def get_indexes(self) -> DiffractionIndexes:
        return self._inner.get_indexes()

    def get_patterns(self, *, read_region: CropRegion | None = None) -> DiffractionPatterns:
        self.entered.set()

        # A test whose gate never opens should fail on `timed_out` rather than hang.
        if not self._gate.wait(timeout=GATE_TIMEOUT_SEC):
            self.timed_out = True

        if self._release is not None and not self._release.wait(timeout=GATE_TIMEOUT_SEC):
            self.timed_out = True

        return self._inner.get_patterns(read_region=read_region)

    def get_num_patterns(self) -> int:
        return self._inner.get_num_patterns()


class _RecordEvent(logging.Handler):
    """Sets `event` when a record whose message starts with `prefix` is emitted."""

    def __init__(self, prefix: str, event: threading.Event) -> None:
        super().__init__(logging.DEBUG)
        self._prefix = prefix
        self._event = event

    def emit(self, record: logging.LogRecord) -> None:
        if record.getMessage().startswith(self._prefix):
            self._event.set()


@contextmanager
def event_on_log(logger_name: str, prefix: str) -> Iterator[threading.Event]:
    """An event set when `logger_name` logs a message starting with `prefix`.

    The logger is opened to every level for the duration, so the record is emitted
    whatever level the test session configured.
    """
    event = threading.Event()
    handler = _RecordEvent(prefix, event)
    logger = logging.getLogger(logger_name)
    level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)

    try:
        yield event
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
