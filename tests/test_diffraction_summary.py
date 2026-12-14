"""Unit tests for the bad-pixel inpainters and summarize_dataset."""

import threading

import numpy
import pytest

from ptychodus.api.assemble import DiffractionSummary, summarize_dataset
from ptychodus.api.preprocess.diffraction import inpaint_bad_pixels
from ptychodus.api.diffraction import (
    BadPixels,
    DiffractionArray,
    DiffractionPatterns,
    SimpleDiffractionArray,
)

from diffraction_dataset_fixtures import (
    BlockingArray,
    FailingArray,
    event_on_log,
    make_array,
    make_dataset,
)


PATTERN_SHAPE = (4, 5)  # deliberately non-square: catches height/width transposition


def _array(label: str, first_index: int, num_patterns: int, fill: int) -> SimpleDiffractionArray:
    return make_array(label, first_index, num_patterns, fill, pattern_shape=PATTERN_SHAPE)


# ------------------------------ inpaint_bad_pixels ------------------------------


def test_inpaint_pattern_returns_input_unchanged_when_mask_is_none() -> None:
    """A None mask short-circuits: the input is returned as-is."""
    pattern = numpy.arange(20, dtype=numpy.float64).reshape(4, 5)
    result = inpaint_bad_pixels(pattern, None)
    assert result is pattern


def test_inpaint_pattern_returns_input_unchanged_when_mask_all_false() -> None:
    """An all-good mask short-circuits: the input is returned as-is."""
    pattern = numpy.arange(20, dtype=numpy.float64).reshape(4, 5)
    bad = numpy.zeros((4, 5), dtype=numpy.bool_)
    result = inpaint_bad_pixels(pattern, bad)
    assert result is pattern


def test_inpaint_pattern_replaces_bad_positions_and_preserves_good() -> None:
    """Bad-pixel positions are filled by biharmonic; good positions are unchanged."""
    pattern = numpy.ones((8, 8), dtype=numpy.float64) * 5.0
    pattern[3, 3] = 1.0e9
    pattern[4, 4] = -1.0e9
    bad = numpy.zeros((8, 8), dtype=numpy.bool_)
    bad[3, 3] = True
    bad[4, 4] = True

    result = inpaint_bad_pixels(pattern, bad)

    good_mask = numpy.logical_not(bad)
    numpy.testing.assert_array_equal(result[good_mask], pattern[good_mask])
    # Filled values are pulled toward the surrounding constant field of 5.0,
    # not left as the extreme sentinels.
    assert result[3, 3] != pytest.approx(1.0e9)
    assert result[4, 4] != pytest.approx(-1.0e9)
    assert result[3, 3] == pytest.approx(5.0)
    assert result[4, 4] == pytest.approx(5.0)


def test_inpaint_zeroes_a_bad_region_that_touches_the_border() -> None:
    """A border region is zeroed rather than extrapolated, as padding is."""
    pattern = numpy.full((8, 8), 5.0)
    bad = numpy.zeros((8, 8), dtype=numpy.bool_)
    bad[0, :] = True  # a padded row along the top edge
    bad[:, -2:] = True  # and a two-column strip down the right edge

    result = inpaint_bad_pixels(pattern, bad)

    numpy.testing.assert_array_equal(result[bad], 0.0)
    numpy.testing.assert_array_equal(result[~bad], 5.0)


def test_inpaint_fills_an_interior_hole_beside_a_zeroed_border() -> None:
    """Interior holes are still inpainted when the mask also has a border region."""
    patterns = numpy.full((2, 10, 10), 7.0)
    bad = numpy.zeros((10, 10), dtype=numpy.bool_)
    bad[:, 0] = True  # touches the border
    bad[5, 5] = True  # interior

    result = inpaint_bad_pixels(patterns, bad)

    numpy.testing.assert_array_equal(result[:, :, 0], 0.0)
    numpy.testing.assert_allclose(result[:, 5, 5], 7.0, atol=1.0e-6)


def _pattern_stack(dtype: numpy.typing.DTypeLike) -> DiffractionPatterns:
    rng = numpy.random.default_rng(0)
    return rng.integers(0, 1000, size=(6, 16, 16)).astype(dtype)


def _square_mask(height: int = 16, width: int = 16) -> BadPixels:
    bad = numpy.zeros((height, width), dtype=numpy.bool_)
    bad[5:8, 5:8] = True
    return bad


def test_inpaint_patterns_returns_input_unchanged_when_mask_is_none() -> None:
    """A None mask short-circuits: the input is returned as-is."""
    patterns = _pattern_stack(numpy.uint16)
    assert inpaint_bad_pixels(patterns, None) is patterns


def test_inpaint_patterns_returns_input_unchanged_when_mask_all_false() -> None:
    """An all-good mask short-circuits: the input is returned as-is."""
    patterns = _pattern_stack(numpy.uint16)
    bad = numpy.zeros(patterns.shape[1:], dtype=numpy.bool_)
    assert inpaint_bad_pixels(patterns, bad) is patterns


def test_inpaint_patterns_equals_the_per_pattern_loop() -> None:
    """Solving the shared mask once matches inpainting each pattern separately.

    The stack solves one biharmonic system for all patterns rather than one per
    pattern; that optimization is only valid if it changes nothing.
    """
    patterns = _pattern_stack(numpy.float64)
    bad = _square_mask()

    result = inpaint_bad_pixels(patterns, bad)
    expected = numpy.stack([inpaint_bad_pixels(pattern, bad) for pattern in patterns])

    numpy.testing.assert_allclose(result, expected)


def test_inpaint_patterns_replaces_bad_positions_and_preserves_good() -> None:
    """Bad-pixel positions are filled; good positions are untouched."""
    patterns = numpy.full((4, 8, 8), 5.0)
    patterns[:, 3, 3] = 1.0e9
    bad = numpy.zeros((8, 8), dtype=numpy.bool_)
    bad[3, 3] = True

    result = inpaint_bad_pixels(patterns, bad)

    good = numpy.logical_not(bad)
    numpy.testing.assert_array_equal(result[:, good], patterns[:, good])
    # Inpainting reproduces a constant field exactly.
    assert result[:, 3, 3] == pytest.approx(5.0)


@pytest.mark.parametrize('dtype', [numpy.uint16, numpy.int32, numpy.float32, numpy.float64])
def test_inpaint_patterns_preserves_dtype(dtype: numpy.typing.DTypeLike) -> None:
    """The detector dtype survives, unlike the float64 pattern-level helper."""
    patterns = _pattern_stack(dtype)
    result = inpaint_bad_pixels(patterns, _square_mask())
    assert result.dtype == numpy.dtype(dtype)


def test_inpaint_patterns_rounds_rather_than_truncates() -> None:
    """Integer fills are rounded; truncating would bias every filled pixel low."""
    patterns = numpy.full((1, 8, 8), 10, dtype=numpy.uint16)
    patterns[0, :4, :] = 11
    bad = numpy.zeros((8, 8), dtype=numpy.bool_)
    bad[3:5, 3:5] = True

    exact = inpaint_bad_pixels(patterns[0].astype(numpy.float64), bad)[bad]
    result = inpaint_bad_pixels(patterns, bad)[0][bad]

    numpy.testing.assert_array_equal(result, numpy.rint(exact).astype(numpy.uint16))
    assert numpy.any(exact % 1.0 != 0.0), 'fixture must exercise a fractional fill'


def test_inpaint_patterns_fills_stay_within_each_pattern_good_pixel_range() -> None:
    """Fills never leave the range of their own pattern's measured pixels.

    This is what makes the integer cast safe: a fill outside the dtype range
    would wrap, and an unsigned wrap turns a dim pixel into the brightest one in
    the pattern. The bound is per pattern, so a stack whose patterns differ in scale
    cannot borrow another pattern's headroom.
    """
    patterns = numpy.zeros((2, 16, 16), dtype=numpy.uint16)
    patterns[0, 4:8, :] = 60000
    patterns[1, 4:8, :] = 100
    bad = numpy.zeros((16, 16), dtype=numpy.bool_)
    bad[9:12, 4:12] = True

    result = inpaint_bad_pixels(patterns, bad)

    good = numpy.logical_not(bad)
    for pattern, filled in zip(patterns, result):
        assert filled[bad].min() >= pattern[good].min()
        assert filled[bad].max() <= pattern[good].max()


def test_inpaint_pattern_matches_a_one_pattern_stack() -> None:
    """The two arities are one operation: same mask, same answer.

    This is the contract the merge creates -- a pattern and a stack of one take
    different code paths (a plain call vs the shared-mask channel_axis solve)
    and must still agree.
    """
    rng = numpy.random.default_rng(2)
    pattern = rng.integers(0, 1000, size=(16, 16)).astype(numpy.uint16)
    bad = _square_mask()

    from_pattern = inpaint_bad_pixels(pattern, bad)
    from_stack = inpaint_bad_pixels(pattern[numpy.newaxis], bad)[0]

    numpy.testing.assert_array_equal(from_pattern, from_stack)


def test_inpaint_pattern_preserves_integer_dtype() -> None:
    """A pattern keeps its dtype, as a stack does and as zero_bad_pixels does.

    The pattern path used to return float64 unconditionally, so every other pattern
    test here uses float64 input and would not notice a regression to it.
    """
    rng = numpy.random.default_rng(4)
    pattern = rng.integers(0, 1000, size=(16, 16)).astype(numpy.uint16)

    result = inpaint_bad_pixels(pattern, _square_mask())

    assert result.dtype == numpy.uint16


@pytest.mark.parametrize('shape', [(16,), (2, 3, 16, 16)])
def test_inpaint_rejects_other_ranks(shape: tuple[int, ...]) -> None:
    """Anything but a pattern or a stack is refused rather than mis-dispatched."""
    data = numpy.zeros(shape, dtype=numpy.uint16)
    bad = numpy.ones((16, 16), dtype=numpy.bool_)

    with pytest.raises(ValueError):
        # Wrong rank on purpose; the rejection is what is under test.
        inpaint_bad_pixels(data, bad)  # type: ignore[arg-type]


# ------------------------------ summarize_dataset ------------------------------


def test_summary_single_array_no_bad_pixels() -> None:
    """Pattern stats match direct numpy reductions when no bad pixels are present."""
    rng = numpy.random.default_rng(0)
    patterns = rng.integers(0, 100, size=(5, 4, 6), dtype=numpy.uint16)
    indexes = numpy.arange(5, dtype=numpy.intp)
    array = SimpleDiffractionArray('a', indexes, patterns)
    dataset = make_dataset([array], (4, 6))

    summary = summarize_dataset(dataset)

    assert isinstance(summary, DiffractionSummary)
    numpy.testing.assert_array_equal(summary.minimum_pattern, patterns.min(axis=0))
    numpy.testing.assert_array_equal(summary.maximum_pattern, patterns.max(axis=0))
    numpy.testing.assert_allclose(summary.mean_pattern, patterns.mean(axis=0))
    numpy.testing.assert_array_equal(summary.indexes, indexes)
    numpy.testing.assert_array_equal(summary.detector_sums, patterns.sum(axis=(-2, -1)))


def test_summary_concatenates_indexes_and_detector_sums_across_arrays() -> None:
    """indexes and detector_sums are laid out in array order with the right total length."""
    patterns_a = numpy.ones((3, 4, 5), dtype=numpy.uint16)
    patterns_b = numpy.full((2, 4, 5), 7, dtype=numpy.uint16)
    indexes_a = numpy.array([10, 11, 12], dtype=numpy.intp)
    indexes_b = numpy.array([20, 21], dtype=numpy.intp)
    array_a = SimpleDiffractionArray('a', indexes_a, patterns_a)
    array_b = SimpleDiffractionArray('b', indexes_b, patterns_b)
    dataset = make_dataset([array_a, array_b], (4, 5))

    summary = summarize_dataset(dataset)

    assert summary.indexes.shape == (5,)
    numpy.testing.assert_array_equal(summary.indexes, [10, 11, 12, 20, 21])
    numpy.testing.assert_array_equal(summary.detector_sums, [20, 20, 20, 140, 140])


def test_summary_detector_sums_excludes_bad_pixels() -> None:
    """Per-detector sums sum over good pixels only."""
    patterns = numpy.ones((3, 4, 5), dtype=numpy.uint16)
    patterns[:, 0, 0] = 999  # will be masked
    patterns[:, 3, 4] = 555  # will be masked
    indexes = numpy.arange(3, dtype=numpy.intp)
    array = SimpleDiffractionArray('a', indexes, patterns)
    bad = numpy.zeros((4, 5), dtype=numpy.bool_)
    bad[0, 0] = True
    bad[3, 4] = True
    dataset = make_dataset([array], (4, 5), bad_pixels=bad)

    summary = summarize_dataset(dataset)

    good = numpy.logical_not(bad)
    expected = patterns[:, good].sum(axis=-1)
    numpy.testing.assert_array_equal(summary.detector_sums, expected)


def test_summary_inpaints_pattern_arrays_at_bad_pixel_positions() -> None:
    """Pattern min/mean/max at bad positions come from inpainting, not the raw reduction."""
    patterns = numpy.full((3, 8, 8), 10, dtype=numpy.int32)
    patterns[:, 3, 3] = 10_000_000  # would dominate max
    patterns[:, 4, 4] = -10_000_000  # would dominate min
    indexes = numpy.arange(3, dtype=numpy.intp)
    array = SimpleDiffractionArray('a', indexes, patterns)
    bad = numpy.zeros((8, 8), dtype=numpy.bool_)
    bad[3, 3] = True
    bad[4, 4] = True
    dataset = make_dataset([array], (8, 8), bad_pixels=bad)

    summary = summarize_dataset(dataset)

    # Good positions are unaffected by inpainting: exact per-pixel reduction.
    good = numpy.logical_not(bad)
    numpy.testing.assert_array_equal(summary.minimum_pattern[good], patterns.min(axis=0)[good])
    numpy.testing.assert_array_equal(summary.maximum_pattern[good], patterns.max(axis=0)[good])
    numpy.testing.assert_allclose(summary.mean_pattern[good], patterns.mean(axis=0)[good])

    # Bad positions do NOT keep the raw extreme values.
    assert summary.minimum_pattern[4, 4] != -10_000_000
    assert summary.maximum_pattern[3, 3] != 10_000_000
    # And are pulled toward the surrounding constant field of 10.
    assert summary.minimum_pattern[3, 3] == pytest.approx(10.0, abs=1.0)
    assert summary.maximum_pattern[3, 3] == pytest.approx(10.0, abs=1.0)
    assert summary.mean_pattern[3, 3] == pytest.approx(10.0, abs=1.0)


def test_summary_treats_non_finite_values_as_bad_pixels(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """NaN and Inf are zeroed and masked, so detector sums and patterns stay finite."""
    patterns = numpy.full((3, 4, 4), 2.0, dtype=numpy.float32)
    patterns[0, 1, 1] = numpy.nan
    patterns[2, 2, 2] = numpy.inf
    array = SimpleDiffractionArray('float', numpy.arange(3, dtype=numpy.intp), patterns)
    dataset = make_dataset([array], (4, 4))

    with caplog.at_level('WARNING', logger='ptychodus.api.assemble'):
        summary = summarize_dataset(dataset, max_workers=1)

    assert numpy.isfinite(summary.detector_sums).all()
    # Both pixels are excluded from every pattern's total, not only the pattern holding them.
    numpy.testing.assert_array_equal(summary.detector_sums, [2.0 * 14] * 3)
    assert numpy.isfinite(summary.mean_pattern).all()
    assert numpy.isfinite(summary.maximum_pattern).all()
    assert 'NaN or infinite' in caplog.text


def test_summary_empty_dataset_returns_zero_patterns_and_empty_arrays() -> None:
    """An empty dataset yields a well-formed summary at the detector extent."""
    dataset = make_dataset([], (4, 6))

    summary = summarize_dataset(dataset)

    assert summary.minimum_pattern.shape == (4, 6)
    assert summary.mean_pattern.shape == (4, 6)
    assert summary.maximum_pattern.shape == (4, 6)
    assert numpy.all(summary.minimum_pattern == 0)
    assert numpy.all(summary.mean_pattern == 0)
    assert numpy.all(summary.maximum_pattern == 0)
    assert summary.indexes.shape == (0,)
    assert summary.detector_sums.shape == (0,)


# ------------------------------ summarize_dataset: alignment surface ------------------------------


def test_summary_bad_pixels_override_wins_over_the_dataset_mask() -> None:
    """An explicit mask replaces the dataset's own, exactly as in assemble_dataset."""
    patterns = numpy.ones((3, 4, 5), dtype=numpy.int32)
    patterns[:, 0, 0] = 999
    patterns[:, 1, 1] = 555
    array = SimpleDiffractionArray('a', numpy.arange(3, dtype=numpy.intp), patterns)
    dataset_mask = numpy.zeros((4, 5), dtype=numpy.bool_)
    dataset_mask[0, 0] = True
    override = numpy.zeros((4, 5), dtype=numpy.bool_)
    override[1, 1] = True
    dataset = make_dataset([array], (4, 5), bad_pixels=dataset_mask)

    summary = summarize_dataset(dataset, bad_pixels=override)

    # 999 at [0,0] is counted (not masked by the override); 555 at [1,1] is not.
    expected = patterns[:, numpy.logical_not(override)].sum(axis=-1)
    numpy.testing.assert_array_equal(summary.detector_sums, expected)


def test_summary_rejects_a_bad_pixels_override_of_the_wrong_shape() -> None:
    """The detector-extent check in _resolve_bad_pixels applies here too."""
    dataset = make_dataset([_array('a', 0, 2, 1)], (4, 5))

    with pytest.raises(ValueError):
        summarize_dataset(dataset, bad_pixels=numpy.zeros((3, 3), dtype=numpy.bool_))


def test_summary_skips_a_missing_array_and_summarizes_the_rest() -> None:
    """FileNotFoundError is logged and skipped rather than aborting the run."""
    dataset = make_dataset(
        [
            _array('a', 0, 2, 1),
            FailingArray('b', FileNotFoundError('gone')),
            _array('c', 10, 2, 3),
        ],
        (4, 5),
    )

    summary = summarize_dataset(dataset)

    # 'b' reserves slots 2-3; they keep their sentinel and are elided.
    numpy.testing.assert_array_equal(summary.indexes, [0, 1, 10, 11])
    numpy.testing.assert_array_equal(summary.detector_sums, [20, 20, 60, 60])
    numpy.testing.assert_array_equal(summary.mean_pattern, numpy.full((4, 5), 2.0))


def test_summary_reports_an_array_error_without_aborting() -> None:
    """A non-FileNotFoundError failure goes to on_array_error; the others still summarize."""
    dataset = make_dataset(
        [_array('a', 0, 2, 1), FailingArray('b', RuntimeError('bad read'))], (4, 5)
    )
    errors: list[tuple[int, str]] = list()

    summary = summarize_dataset(
        dataset, on_array_error=lambda index, label, ex: errors.append((index, label))
    )

    assert errors == [(1, 'b')]
    numpy.testing.assert_array_equal(summary.indexes, [0, 1])


def test_summary_reports_progress_from_zero_to_the_array_count() -> None:
    """on_progress fires once up front and once per completed array."""
    arrays = [_array(f'a{n}', 10 * n, 2, n + 1) for n in range(4)]
    dataset = make_dataset(arrays, (4, 5))
    progress: list[tuple[int, int]] = list()

    summarize_dataset(dataset, on_progress=lambda done, total: progress.append((done, total)))

    assert progress[0] == (0, 4)
    assert progress[-1] == (4, 4)
    assert len(progress) == 5


def test_summary_should_stop_returns_a_partial_summary() -> None:
    """Cancellation yields a summary of whatever was read, not an exception."""
    # Cancellation can only take effect on arrays the pool has not started, so the
    # gated array holds the lone worker while the stop is requested: arrays 2..5 are
    # then guaranteed to be PENDING when _map_arrays sweeps future.cancel() over
    # them. should_stop has to release the gate as it answers -- the release cannot
    # wait for a later callback, because a cancelled future only wakes as_completed
    # once a worker dequeues it, and this worker is the only one there is. The worker
    # then stays inside the gated read until the sweep logs that it has cancelled the
    # pending arrays, so exactly the first two arrays are read.
    gate = threading.Event()

    with event_on_log('ptychodus.api.assemble', 'Stop requested') as swept:
        gated = BlockingArray(_array('a1', 10, 2, 2), gate, release=swept)
        arrays: list[DiffractionArray] = [_array(f'a{n}', 10 * n, 2, n + 1) for n in range(6)]
        arrays[1] = gated

        def stop_once_the_worker_is_parked() -> bool:
            gated.entered.wait(timeout=10.0)
            gate.set()
            return True

        summary = summarize_dataset(
            make_dataset(arrays, (4, 5)),
            should_stop=stop_once_the_worker_is_parked,
            max_workers=1,
        )

    assert swept.is_set()
    assert not gated.timed_out
    # The array read before the stop and the one in flight landed; the rest were cancelled.
    numpy.testing.assert_array_equal(summary.indexes, [0, 1, 10, 11])
    assert summary.indexes.size == summary.detector_sums.size


def test_summary_is_deterministic_regardless_of_worker_count() -> None:
    """Slot placement keeps results in array order however the futures complete."""
    arrays = [_array(f'a{n}', 100 * n, 3, n + 1) for n in range(5)]
    serial = summarize_dataset(make_dataset(arrays, (4, 5)), max_workers=1)
    parallel = summarize_dataset(make_dataset(arrays, (4, 5)), max_workers=4)

    numpy.testing.assert_array_equal(serial.indexes, parallel.indexes)
    numpy.testing.assert_array_equal(serial.detector_sums, parallel.detector_sums)
    numpy.testing.assert_array_equal(serial.minimum_pattern, parallel.minimum_pattern)
    numpy.testing.assert_array_equal(serial.maximum_pattern, parallel.maximum_pattern)
    numpy.testing.assert_allclose(serial.mean_pattern, parallel.mean_pattern)


def test_summary_rejects_more_arrays_than_metadata_accounts_for() -> None:
    """Same up-front validation assemble_dataset performs."""
    arrays = [_array('a', 0, 2, 1), _array('b', 10, 2, 3)]
    dataset = make_dataset(arrays, (4, 5), num_patterns_per_array=[2])

    with pytest.raises(ValueError):
        summarize_dataset(dataset)
