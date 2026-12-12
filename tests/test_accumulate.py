"""Unit tests for online accumulation: PatternStatistics, DiffractionMomentAccumulator and friends.

Behaviors verified:
  - PatternStatistics matches numpy's min, mean and max for any chunking, merges exactly,
    and keeps its running mean at single-pattern scale over a long uint32 stream
  - the accumulator gives the same rows and patterns for any chunking, order, thread
    interleaving or merge, including a merge from a pickled snapshot
  - snapshots are unaffected by later additions, and an empty accumulator gives None
  - the inpainted mean equals the mean of the inpainted patterns
  - select, sort_by_index, normalize_by_i0 and estimate_incident_photon_count on snapshots
  - an accumulator from assembled data applies its mask and carried maps
  - moments accumulated during assemble_dataset equal one pass over what it assembled,
    also after a filter drops patterns; a non-finite pixel in one array, or a failure
    to accumulate, falls back to that pass, and no patterns gives None
  - compute_diffraction_moments applies carried detector corrections first, and is the last
    snapshot of iterate_diffraction_moments, whose earlier snapshots are of the prefixes
  - estimate_incident_beam: calibrated I0, uncalibrated I0 and no I0, each judged as
    documented, with an implausible calibration reported but kept
  - binned patterns are the prep pipeline's BinningStep, with a bin touching any bad pixel
    NaN, carried through every chunking, merge, selection and normalization
"""

from concurrent.futures import ThreadPoolExecutor
import logging
import pickle
import threading

import numpy
import numpy.testing
import pytest

from diffraction_dataset_fixtures import make_dataset
from ptychodus.api.accumulate import (
    AssemblyMomentAccumulator,
    DiffractionMomentAccumulator,
    DiffractionMoments,
    compute_diffraction_moments,
    compute_i0_scale,
    estimate_incident_beam,
    iterate_diffraction_moments,
)
from ptychodus.api.assemble import (
    AssembledDiffractionData,
    DetectorCorrections,
    assemble_dataset,
    estimate_incident_photon_count,
)
from ptychodus.api.diffraction import (
    BadPixels,
    DiffractionDatasetLayoutNode,
    SimpleDiffractionArray,
    SimpleDiffractionDataset,
)
from ptychodus.api.geometry import PixelGeometry
from ptychodus.api.moments import PatternStatistics, compute_intensity_moments
from ptychodus.api.preprocess.diffraction import BinningStep, inpaint_bad_pixels

_SHAPE = (24, 32)
# 32 columns leave a partial bin of 2, which binning leaves out.
_BINNING = BinningStep(bin_size_x=3, bin_size_y=2)


def _patterns(num_patterns: int, *, seed: int = 0) -> numpy.ndarray:
    rng = numpy.random.default_rng(seed)
    y = numpy.arange(_SHAPE[0]).reshape(-1, 1) - 11.0
    x = numpy.arange(_SHAPE[1]).reshape(1, -1) - 16.0
    shifts = rng.normal(0.0, 1.5, size=(num_patterns, 2))
    expected = numpy.stack(
        [1000.0 * numpy.exp(-((x - sx) ** 2 + (y - sy) ** 2) / 20.0) + 3.0 for sx, sy in shifts]
    )
    return rng.poisson(expected).astype(numpy.uint32)


def _bad_pixels() -> BadPixels:
    bad_pixels: BadPixels = numpy.zeros(_SHAPE, dtype=bool)
    bad_pixels[10, 15] = True
    bad_pixels[5:7, 20:22] = True
    return bad_pixels


def _accumulate(
    indexes: numpy.ndarray, patterns: numpy.ndarray, *, chunk_size: int, step: int
) -> DiffractionMoments:
    accumulator = DiffractionMomentAccumulator(
        *_SHAPE, bad_pixels=_bad_pixels(), chunk_size=chunk_size, binning=_BINNING
    )

    for start in range(0, len(indexes), step):
        accumulator.add(indexes[start : start + step], patterns[start : start + step])

    moments = accumulator.get_moments()
    assert moments is not None
    return moments


def _sorted_rows(moments: DiffractionMoments) -> tuple[numpy.ndarray, ...]:
    order = numpy.argsort(moments.indexes)
    return (
        moments.indexes[order],
        moments.detector_sums[order],
        moments.center_of_mass_x_px[order],
        moments.center_of_mass_y_px[order],
        numpy.empty(0) if moments.binned_patterns is None else moments.binned_patterns[order],
    )


def _assert_same_moments(actual: DiffractionMoments, expected: DiffractionMoments) -> None:
    assert actual.num_patterns == expected.num_patterns
    numpy.testing.assert_array_equal(actual.minimum_pattern, expected.minimum_pattern)
    numpy.testing.assert_array_equal(actual.maximum_pattern, expected.maximum_pattern)
    numpy.testing.assert_allclose(actual.mean_pattern, expected.mean_pattern, rtol=1e-12)
    assert actual.binning == expected.binning

    for got, want in zip(_sorted_rows(actual), _sorted_rows(expected)):
        numpy.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# PatternStatistics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('step', [1, 7, 40])
def test_pattern_statistics_match_numpy_for_any_chunking(step: int) -> None:
    patterns = _patterns(40)
    statistics = PatternStatistics(*_SHAPE)

    for start in range(0, 40, step):
        statistics.add(patterns[start : start + step])

    extrema = statistics.get_statistics()
    assert extrema is not None
    minimum_pattern, mean_pattern, maximum_pattern = extrema

    numpy.testing.assert_array_equal(minimum_pattern, patterns.min(axis=0))
    numpy.testing.assert_array_equal(maximum_pattern, patterns.max(axis=0))
    numpy.testing.assert_allclose(mean_pattern, patterns.mean(axis=0, dtype=numpy.float64))
    assert minimum_pattern.dtype == patterns.dtype
    assert mean_pattern.dtype == numpy.float64


def test_pattern_statistics_merge_equals_one_pass() -> None:
    patterns = _patterns(30)
    left, right, whole = (PatternStatistics(*_SHAPE) for _ in range(3))
    left.add(patterns[:11])
    right.add(patterns[11:])
    whole.add(patterns)

    left.merge(right)

    for merged, single in zip(left.get_statistics() or (), whole.get_statistics() or ()):
        numpy.testing.assert_allclose(merged, single, rtol=1e-12)

    assert left.num_patterns == 30


def test_running_mean_stays_at_pattern_scale_over_a_long_stream() -> None:
    rng = numpy.random.default_rng(4)
    statistics = PatternStatistics(4, 4)
    chunks = [
        rng.integers(4_000_000_000, 4_294_967_295, size=(1000, 4, 4), dtype=numpy.uint32)
        for _ in range(50)
    ]

    for chunk in chunks:
        statistics.add(chunk)

    extrema = statistics.get_statistics()
    assert extrema is not None
    expected = numpy.mean(numpy.concatenate(chunks), axis=0, dtype=numpy.float64)
    numpy.testing.assert_allclose(extrema[1], expected, rtol=1e-14)
    assert extrema[1].max() < 4_294_967_295


def test_empty_pattern_statistics_have_no_patterns() -> None:
    statistics = PatternStatistics(*_SHAPE)
    statistics.add(numpy.zeros((0, *_SHAPE)))

    assert statistics.get_statistics() is None
    assert PatternStatistics.from_patterns(0, *(numpy.zeros(_SHAPE),) * 3).get_statistics() is None


# ---------------------------------------------------------------------------
# DiffractionMomentAccumulator
# ---------------------------------------------------------------------------


def test_rows_are_the_inpainted_detector_sums_and_centroids() -> None:
    patterns = _patterns(9)
    indexes = numpy.arange(100, 109)

    moments = _accumulate(indexes, patterns, chunk_size=4, step=3)

    repaired = inpaint_bad_pixels(patterns.astype(numpy.float64), _bad_pixels())
    expected = compute_intensity_moments(repaired)
    numpy.testing.assert_array_equal(moments.indexes, indexes)
    numpy.testing.assert_allclose(moments.detector_sums, expected.total, rtol=1e-12)
    numpy.testing.assert_allclose(moments.center_of_mass_x_px, expected.centroid_x_px)
    numpy.testing.assert_allclose(moments.center_of_mass_y_px, expected.centroid_y_px)


@pytest.mark.parametrize(('chunk_size', 'step'), [(1, 1), (5, 3), (64, 17), (256, 64)])
def test_chunking_does_not_change_the_result(chunk_size: int, step: int) -> None:
    patterns = _patterns(64)
    indexes = numpy.arange(64)

    expected = _accumulate(indexes, patterns, chunk_size=64, step=64)
    actual = _accumulate(indexes, patterns, chunk_size=chunk_size, step=step)

    _assert_same_moments(actual, expected)


def test_a_large_addition_is_reduced_a_chunk_at_a_time(monkeypatch: pytest.MonkeyPatch) -> None:
    sizes: list[int] = []
    reduce = DiffractionMomentAccumulator._reduce

    def spy(
        self: DiffractionMomentAccumulator, indexes: numpy.ndarray, patterns: numpy.ndarray
    ) -> None:
        sizes.append(patterns.shape[0])
        reduce(self, indexes, patterns)

    monkeypatch.setattr(DiffractionMomentAccumulator, '_reduce', spy)
    accumulator = DiffractionMomentAccumulator(*_SHAPE, bad_pixels=_bad_pixels(), chunk_size=4)

    accumulator.add(numpy.arange(3), _patterns(3))
    accumulator.add(numpy.arange(3, 3), _patterns(1)[:0])
    accumulator.add(numpy.arange(3, 13), _patterns(10, seed=1))
    assert sizes == [4, 4, 4]

    moments = accumulator.get_moments()
    assert sizes == [4, 4, 4, 1]
    assert moments is not None
    numpy.testing.assert_array_equal(numpy.sort(moments.indexes), numpy.arange(13))


def test_order_and_threads_do_not_change_the_result() -> None:
    patterns = _patterns(60)
    indexes = numpy.arange(60)
    expected = _accumulate(indexes, patterns, chunk_size=8, step=60)
    permutation = numpy.random.default_rng(5).permutation(60)
    accumulator = DiffractionMomentAccumulator(
        *_SHAPE, bad_pixels=_bad_pixels(), chunk_size=8, binning=_BINNING
    )

    with ThreadPoolExecutor(max_workers=4) as executor:
        for start in range(0, 60, 3):
            rows = permutation[start : start + 3]
            executor.submit(accumulator.add, indexes[rows], patterns[rows])

    moments = accumulator.get_moments()
    assert moments is not None
    _assert_same_moments(moments, expected)


def test_merging_workers_equals_one_pass_also_through_a_pickled_snapshot() -> None:
    patterns = _patterns(50)
    indexes = numpy.arange(50)
    expected = _accumulate(indexes, patterns, chunk_size=16, step=50)
    first = DiffractionMomentAccumulator(
        *_SHAPE, bad_pixels=_bad_pixels(), chunk_size=16, binning=_BINNING
    )
    second = DiffractionMomentAccumulator(
        *_SHAPE, bad_pixels=_bad_pixels(), chunk_size=16, binning=_BINNING
    )
    first.add(indexes[:21], patterns[:21])
    second.add(indexes[21:], patterns[21:])

    snapshot = pickle.loads(pickle.dumps(second.get_moments()))
    first.merge(snapshot)

    moments = first.get_moments()
    assert moments is not None
    _assert_same_moments(moments, expected)


def test_merging_requires_the_same_bad_pixels() -> None:
    first = DiffractionMomentAccumulator(*_SHAPE, bad_pixels=_bad_pixels())
    second = DiffractionMomentAccumulator(*_SHAPE)
    second.add(numpy.arange(3), _patterns(3))

    with pytest.raises(ValueError, match='same bad pixels'):
        first.merge(second)


def test_merging_requires_the_same_binning() -> None:
    first = DiffractionMomentAccumulator(*_SHAPE, binning=BinningStep(bin_size_x=2, bin_size_y=2))
    second = DiffractionMomentAccumulator(*_SHAPE, binning=BinningStep(bin_size_x=2, bin_size_y=4))
    second.add(numpy.arange(3), _patterns(3))

    with pytest.raises(ValueError, match='same binning'):
        first.merge(second)

    with pytest.raises(ValueError, match='same binning'):
        DiffractionMomentAccumulator(*_SHAPE).merge(second)


def test_a_snapshot_does_not_change_with_later_additions() -> None:
    patterns = _patterns(20)
    accumulator = DiffractionMomentAccumulator(*_SHAPE, chunk_size=6)
    accumulator.add(numpy.arange(10), patterns[:10])

    snapshot = accumulator.get_moments()
    accumulator.add(numpy.arange(10, 20), patterns[10:])
    later = accumulator.get_moments()

    assert snapshot is not None and later is not None
    assert snapshot.num_patterns == 10 and snapshot.indexes.size == 10
    assert later.num_patterns == 20 and later.indexes.size == 20


def test_snapshots_taken_during_accumulation_are_consistent() -> None:
    """A snapshot's mean pattern covers exactly the patterns its rows list, mid-stream too."""
    patterns = _patterns(600)
    accumulator = DiffractionMomentAccumulator(*_SHAPE, bad_pixels=_bad_pixels(), chunk_size=4)
    snapshots: list[DiffractionMoments] = []
    done = threading.Event()

    def snapshot_until_done() -> None:
        while not done.is_set():
            moments = accumulator.get_moments()

            if moments is not None:
                snapshots.append(moments)

    readers = [threading.Thread(target=snapshot_until_done) for _ in range(2)]

    for reader in readers:
        reader.start()

    with ThreadPoolExecutor(max_workers=3) as executor:
        for start in range(0, len(patterns), 4):
            executor.submit(
                accumulator.add, numpy.arange(start, start + 4), patterns[start : start + 4]
            )

    done.set()

    for reader in readers:
        reader.join()

    assert snapshots

    for moments in snapshots:
        assert moments.num_patterns == moments.indexes.size == moments.detector_sums.size
        numpy.testing.assert_allclose(
            moments.mean_pattern, patterns[moments.indexes].mean(axis=0), rtol=1e-12
        )


def test_corrections_are_applied_as_patterns_are_reduced() -> None:
    patterns = _patterns(30).astype(numpy.float64)
    background = numpy.full(_SHAPE, 3.0)
    flat_field = numpy.full(_SHAPE, 2.0)
    flat_field[0, 0] = 0.0
    corrections = DetectorCorrections(
        background=background,
        flat_field=flat_field,
        subtract_background=True,
        divide_flat_field=True,
    )
    raw = patterns * flat_field + background
    accumulator = DiffractionMomentAccumulator(
        *_SHAPE, bad_pixels=_bad_pixels(), corrections=corrections, chunk_size=7, binning=_BINNING
    )

    for start in range(0, 30, 4):
        accumulator.add(numpy.arange(start, min(start + 4, 30)), raw[start : start + 4])

    expected_accumulator = DiffractionMomentAccumulator(
        *_SHAPE,
        bad_pixels=corrections.apply_to_bad_pixels(_bad_pixels()),
        chunk_size=7,
        binning=_BINNING,
    )
    expected_accumulator.add(numpy.arange(30), corrections.apply(raw))
    moments = accumulator.get_moments()
    expected = expected_accumulator.get_moments()

    assert moments is not None and expected is not None
    assert moments.bad_pixels[0, 0]
    numpy.testing.assert_array_equal(moments.bad_pixels, expected.bad_pixels)
    _assert_same_moments(moments, expected)


def test_an_empty_accumulator_has_no_moments() -> None:
    assert DiffractionMomentAccumulator(*_SHAPE).get_moments() is None


def test_mismatched_shapes_are_rejected() -> None:
    accumulator = DiffractionMomentAccumulator(*_SHAPE)

    with pytest.raises(ValueError, match='do not match'):
        accumulator.add(numpy.arange(2), numpy.zeros((2, 8, 8)))

    with pytest.raises(ValueError, match='one index per pattern'):
        accumulator.add(numpy.arange(3), numpy.zeros((2, *_SHAPE)))


# ---------------------------------------------------------------------------
# DiffractionMoments
# ---------------------------------------------------------------------------


def test_inpainting_the_mean_is_the_mean_of_the_inpainted_patterns() -> None:
    """Inpainting is linear for a fixed mask, so a summary inpaints its mean once rather
    than every pattern."""
    patterns = _patterns(12)
    moments = _accumulate(numpy.arange(12), patterns, chunk_size=5, step=4)

    expected = numpy.mean(inpaint_bad_pixels(patterns.astype(numpy.float64), _bad_pixels()), axis=0)
    numpy.testing.assert_allclose(
        inpaint_bad_pixels(moments.mean_pattern, moments.bad_pixels), expected, rtol=1e-10
    )


def test_select_keeps_the_rows_and_the_patterns() -> None:
    moments = _accumulate(numpy.arange(10), _patterns(10), chunk_size=4, step=4)

    selected = moments.select([7, 2, 99])

    numpy.testing.assert_array_equal(selected.indexes, [2, 7])
    numpy.testing.assert_array_equal(selected.detector_sums, moments.detector_sums[[2, 7]])
    assert selected.num_patterns == moments.num_patterns
    numpy.testing.assert_array_equal(selected.mean_pattern, moments.mean_pattern)


def test_sorting_by_index_moves_every_row_and_keeps_the_patterns() -> None:
    indexes = numpy.array([5, 2, 9, 2, 0])
    moments = _accumulate(indexes, _patterns(5), chunk_size=2, step=5)

    ordered = moments.sort_by_index()

    order = [4, 1, 3, 0, 2]  # stable: the first 2 stays ahead of the second
    numpy.testing.assert_array_equal(ordered.indexes, [0, 2, 2, 5, 9])
    numpy.testing.assert_array_equal(ordered.detector_sums, moments.detector_sums[order])
    numpy.testing.assert_array_equal(
        ordered.center_of_mass_x_px, moments.center_of_mass_x_px[order]
    )
    numpy.testing.assert_array_equal(
        ordered.center_of_mass_y_px, moments.center_of_mass_y_px[order]
    )
    assert ordered.binned_patterns is not None and moments.binned_patterns is not None
    numpy.testing.assert_array_equal(ordered.binned_patterns, moments.binned_patterns[order])
    numpy.testing.assert_array_equal(ordered.mean_pattern, moments.mean_pattern)


def test_i0_removes_a_beam_decay(caplog: pytest.LogCaptureFixture) -> None:
    patterns = _patterns(10)
    decay = numpy.linspace(1.0, 0.5, 10)
    decayed = numpy.rint(patterns * decay[:, numpy.newaxis, numpy.newaxis]).astype(numpy.uint32)
    indexes = numpy.arange(10)
    reference = _accumulate(indexes, patterns, chunk_size=4, step=10)
    moments = _accumulate(indexes, decayed, chunk_size=4, step=10)

    normalized = moments.normalize_by_i0(indexes[::-1], 1000.0 * decay[::-1])

    ratio = normalized.detector_sums / reference.detector_sums
    # Rounding the decayed counts to integers leaves 9e-4; twice that.
    numpy.testing.assert_allclose(ratio / ratio.mean(), 1.0, rtol=2e-3)

    counts = 1000.0 * decay
    counts[3] = 0.0

    with caplog.at_level(logging.WARNING, logger='ptychodus.api.accumulate'):
        partial = moments.normalize_by_i0(indexes[:-1], counts[:-1])

    assert partial.detector_sums[3] == moments.detector_sums[3]
    assert partial.detector_sums[9] == moments.detector_sums[9]
    assert any('2 I0 readings' in record.message for record in caplog.records)


def test_the_i0_scale_is_the_factor_the_detector_sums_take() -> None:
    moments = _accumulate(numpy.arange(6), _patterns(6), chunk_size=4, step=6)
    # Index 2 reads zero, index 4 is not finite and index 5 has no reading at all.
    i0_indexes = numpy.array([4, 3, 2, 1, 0])
    i0_counts = numpy.array([numpy.nan, 4.0, 0.0, 2.0, 1.0])

    scale = compute_i0_scale(moments.indexes, i0_indexes, i0_counts)

    numpy.testing.assert_allclose(
        moments.normalize_by_i0(i0_indexes, i0_counts).detector_sums,
        moments.detector_sums * scale,
    )
    expected = {0: 7.0 / 3.0, 1: 7.0 / 6.0, 2: 1.0, 3: 7.0 / 12.0, 4: 1.0, 5: 1.0}
    numpy.testing.assert_allclose(scale, [expected[int(index)] for index in moments.indexes])


def test_i0_indexes_must_be_unique() -> None:
    moments = _accumulate(numpy.arange(4), _patterns(4), chunk_size=4, step=4)

    with pytest.raises(ValueError, match='unique'):
        moments.normalize_by_i0(numpy.array([0, 0, 1, 2]), numpy.ones(4))


def test_incident_photon_count_is_a_high_quantile_of_the_detector_sums() -> None:
    detector_sums = numpy.concatenate([numpy.full(99, 100.0), [1.0e6]])

    assert estimate_incident_photon_count(detector_sums, quantile=0.99) == pytest.approx(
        numpy.quantile(detector_sums, 0.99)
    )
    assert estimate_incident_photon_count(detector_sums, quantile=0.95) == pytest.approx(100.0)
    assert estimate_incident_photon_count(detector_sums, quantile=1.0) == 1.0e6
    assert estimate_incident_photon_count(numpy.array([numpy.nan, 5.0]), quantile=1.0) == 5.0
    assert estimate_incident_photon_count(numpy.array([numpy.nan])) == 0.0

    with pytest.raises(ValueError):
        estimate_incident_photon_count(detector_sums, quantile=1.5)


# ---------------------------------------------------------------------------
# compute_diffraction_moments
# ---------------------------------------------------------------------------


def test_carried_corrections_are_applied_first() -> None:
    patterns = _patterns(8).astype(numpy.float64)
    background = numpy.full(_SHAPE, 3.0)
    flat_field = numpy.full(_SHAPE, 2.0)
    flat_field[0, 0] = numpy.nan
    raw = patterns * flat_field + background
    raw[:, 0, 0] = 1.0e9

    moments = compute_diffraction_moments(
        numpy.arange(8),
        raw,
        bad_pixels=_bad_pixels(),
        background=background,
        flat_field=flat_field,
        chunk_size=3,
    )
    expected = compute_diffraction_moments(
        numpy.arange(8), patterns, bad_pixels=_bad_pixels() | numpy.isnan(flat_field)
    )

    assert moments is not None and expected is not None
    assert moments.bad_pixels[0, 0]
    numpy.testing.assert_allclose(moments.detector_sums, expected.detector_sums, rtol=1e-9)
    numpy.testing.assert_allclose(
        moments.center_of_mass_x_px, expected.center_of_mass_x_px, atol=1e-9
    )


def test_an_accumulator_from_assembled_data_applies_its_mask_and_maps() -> None:
    patterns = _patterns(6).astype(numpy.float64)
    background = numpy.full(_SHAPE, 3.0)
    flat_field = numpy.full(_SHAPE, 2.0)
    raw = patterns * flat_field + background
    data = AssembledDiffractionData(
        numpy.arange(6),
        raw,
        PixelGeometry(width_m=1e-6, height_m=1e-6),
        _bad_pixels(),
        background=background,
        flat_field=flat_field,
    )

    accumulator = DiffractionMomentAccumulator.from_assembled_data(data, chunk_size=4)
    accumulator.add(data.get_indexes(), data.get_patterns())
    moments = accumulator.get_moments()
    expected = compute_diffraction_moments(
        numpy.arange(6), raw, bad_pixels=_bad_pixels(), background=background, flat_field=flat_field
    )

    assert moments is not None and expected is not None
    _assert_same_moments(moments, expected)


def _assembly_dataset(*, nan_at: int | None = None) -> SimpleDiffractionDataset:
    """Nine patterns in three arrays, listed out of index order, with both maps carried."""
    patterns = _patterns(9).astype(numpy.float32)

    if nan_at is not None:
        patterns[nan_at, 3, 4] = numpy.nan

    arrays = [
        SimpleDiffractionArray(
            label, numpy.arange(first, first + count), patterns[first : first + count]
        )
        for label, first, count in (('c', 6, 3), ('a', 0, 4), ('b', 4, 2))
    ]
    return SimpleDiffractionDataset(
        make_dataset(arrays, _SHAPE).get_metadata(),
        DiffractionDatasetLayoutNode.create_root(),
        arrays,
        _bad_pixels(),
        background=numpy.full(_SHAPE, 1.0),
        flat_field=numpy.full(_SHAPE, 2.0),
    )


def _assemble_with(
    dataset: SimpleDiffractionDataset, assembly_moments: AssemblyMomentAccumulator
) -> AssembledDiffractionData:
    return assemble_dataset(
        dataset, on_array_assembled=assembly_moments.add_assembled, max_workers=3
    )


def _one_pass(
    data: AssembledDiffractionData, *, binning: BinningStep | None = None
) -> DiffractionMoments:
    moments = compute_diffraction_moments(
        data.get_indexes(),
        data.get_patterns(),
        bad_pixels=data.get_bad_pixels(),
        background=data.get_background(),
        flat_field=data.get_flat_field(),
        binning=binning,
    )
    assert moments is not None
    return moments.sort_by_index()


def test_moments_accumulated_during_assembly_equal_one_pass(
    caplog: pytest.LogCaptureFixture,
) -> None:
    assembly_moments = AssemblyMomentAccumulator(chunk_size=4)
    data = _assemble_with(_assembly_dataset(), assembly_moments)

    with caplog.at_level(logging.INFO):
        moments = assembly_moments.get_moments(data)

    assert moments is not None
    assert 'accumulated during assembly' in caplog.text
    numpy.testing.assert_array_equal(moments.indexes, numpy.arange(9))
    _assert_same_moments(moments, _one_pass(data))


@pytest.mark.parametrize('nan_at', [None, 7], ids=['accumulated', 'one-pass-fallback'])
def test_binned_moments_from_assembly_equal_one_binned_pass(nan_at: int | None) -> None:
    """Binned as they land, or in the one pass a widened mask falls back to."""
    binning = BinningStep(bin_size_x=2, bin_size_y=2)
    assembly_moments = AssemblyMomentAccumulator(chunk_size=4, binning=binning)
    data = _assemble_with(_assembly_dataset(nan_at=nan_at), assembly_moments)

    moments = assembly_moments.get_moments(data)

    assert moments is not None and moments.binned_patterns is not None
    expected = _one_pass(data, binning=binning)
    _assert_same_moments(moments, expected)
    _assert_same_moments(moments.select([1, 2, 5, 7]), expected.select([1, 2, 5, 7]))


def test_dropping_the_binned_patterns_keeps_every_other_moment() -> None:
    moments = _accumulate(numpy.arange(6), _patterns(6), chunk_size=4, step=6)
    assert moments.binned_patterns is not None

    dropped = moments.without_binned_patterns()

    assert dropped.binning is None and dropped.binned_patterns is None
    numpy.testing.assert_array_equal(dropped.mean_pattern, moments.mean_pattern)
    numpy.testing.assert_array_equal(dropped.detector_sums, moments.detector_sums)


def test_accumulated_moments_serve_a_selection_of_the_assembled_patterns() -> None:
    assembly_moments = AssemblyMomentAccumulator()
    data = _assemble_with(_assembly_dataset(), assembly_moments)
    keep = numpy.isin(data.get_indexes(), [1, 2, 5, 7])
    selected = AssembledDiffractionData(
        data.get_indexes()[keep],
        data.get_patterns()[keep],
        data.get_pixel_geometry(),
        data.get_bad_pixels(),
        background=data.get_background(),
        flat_field=data.get_flat_field(),
    )

    moments = assembly_moments.get_moments(selected)

    expected = _one_pass(selected)
    assert moments is not None
    assert moments.num_patterns == 9  # the patterns are of every pattern assembled
    numpy.testing.assert_array_equal(moments.indexes, [1, 2, 5, 7])
    numpy.testing.assert_allclose(moments.detector_sums, expected.detector_sums, rtol=1e-12)
    numpy.testing.assert_allclose(
        moments.center_of_mass_y_px, expected.center_of_mass_y_px, atol=1e-12
    )


def test_a_non_finite_pixel_in_one_array_falls_back_to_one_pass(
    caplog: pytest.LogCaptureFixture,
) -> None:
    assembly_moments = AssemblyMomentAccumulator()
    data = _assemble_with(_assembly_dataset(nan_at=7), assembly_moments)

    with caplog.at_level(logging.INFO):
        moments = assembly_moments.get_moments(data)

    assert moments is not None and moments.bad_pixels[3, 4]
    assert 'accumulated during assembly' not in caplog.text
    _assert_same_moments(moments, _one_pass(data))


def test_a_failure_to_accumulate_falls_back_to_one_pass(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def fail(*args: object) -> None:
        raise RuntimeError('accumulation failed')

    monkeypatch.setattr(DiffractionMomentAccumulator, 'add', fail)
    assembly_moments = AssemblyMomentAccumulator()

    with caplog.at_level(logging.INFO):
        data = _assemble_with(_assembly_dataset(), assembly_moments)
        monkeypatch.undo()
        moments = assembly_moments.get_moments(data)

    assert moments is not None
    assert 'Failed to accumulate the diffraction moments of' in caplog.text
    assert 'accumulated during assembly' not in caplog.text
    _assert_same_moments(moments, _one_pass(data))


def test_without_accumulation_the_moments_take_one_pass_and_none_for_no_patterns() -> None:
    data = assemble_dataset(_assembly_dataset())
    empty = AssembledDiffractionData(
        numpy.full(2, -1, dtype=numpy.intp),
        numpy.zeros((2, *_SHAPE)),
        PixelGeometry(width_m=1e-6, height_m=1e-6),
        _bad_pixels(),
    )

    moments = AssemblyMomentAccumulator().get_moments(data)

    assert moments is not None
    _assert_same_moments(moments, _one_pass(data))
    assert AssemblyMomentAccumulator().get_moments(empty) is None


def test_an_empty_stack_has_no_moments() -> None:
    assert (
        compute_diffraction_moments(
            numpy.arange(0), numpy.zeros((0, *_SHAPE)), bad_pixels=_bad_pixels()
        )
        is None
    )


# ---------------------------------------------------------------------------
# Binned patterns
# ---------------------------------------------------------------------------


def test_binned_patterns_are_the_pipelines_binning_with_flagged_bins_nan() -> None:
    patterns = _patterns(5)
    bad_pixels = _bad_pixels()
    accumulator = DiffractionMomentAccumulator(*_SHAPE, bad_pixels=bad_pixels, binning=_BINNING)
    accumulator.add(numpy.arange(5), patterns)
    moments = accumulator.get_moments()
    assert moments is not None and moments.binned_patterns is not None

    binned = moments.binned_patterns
    expected = _BINNING.apply(numpy.where(bad_pixels, 0, patterns)).astype(numpy.float64)
    flagged = _BINNING.apply(bad_pixels)
    expected[:, flagged] = numpy.nan

    assert binned.shape == (5, 12, 10)
    assert binned.dtype == numpy.float32
    numpy.testing.assert_allclose(binned, expected, rtol=1e-6)
    # Bin (5, 5) holds the bad pixel (10, 15) among five good ones, and is flagged whole.
    assert flagged[5, 5]
    assert numpy.isnan(binned[:, 5, 5]).all()
    assert numpy.count_nonzero(flagged) == 1 + 4


def test_an_unbinned_accumulator_keeps_no_binned_patterns() -> None:
    accumulator = DiffractionMomentAccumulator(*_SHAPE)
    accumulator.add(numpy.arange(3), _patterns(3))
    moments = accumulator.get_moments()

    assert moments is not None
    assert moments.binning is None
    assert moments.binned_patterns is None


def test_a_binning_must_leave_a_whole_bin() -> None:
    with pytest.raises(ValueError, match='no whole bin'):
        DiffractionMomentAccumulator(*_SHAPE, binning=BinningStep(bin_size_x=33, bin_size_y=1))


def test_select_and_i0_carry_the_binned_patterns() -> None:
    patterns = _patterns(10)
    indexes = numpy.arange(10)
    moments = _accumulate(indexes, patterns, chunk_size=4, step=10)
    assert moments.binned_patterns is not None

    selected = moments.select([7, 2])
    assert selected.binned_patterns is not None
    numpy.testing.assert_array_equal(selected.binned_patterns, moments.binned_patterns[[2, 7]])

    i0 = numpy.linspace(1.0, 2.0, 10)
    normalized = moments.normalize_by_i0(indexes, i0)
    assert normalized.binned_patterns is not None
    scale = normalized.detector_sums / moments.detector_sums
    numpy.testing.assert_allclose(scale, i0.mean() / i0, rtol=1e-12)
    numpy.testing.assert_allclose(
        normalized.binned_patterns,
        moments.binned_patterns * scale[:, numpy.newaxis, numpy.newaxis],
        rtol=1e-6,
    )


def test_compute_diffraction_moments_bins_too() -> None:
    patterns = _patterns(30)
    indexes = numpy.arange(30)
    expected = _accumulate(indexes, patterns, chunk_size=30, step=30)

    moments = compute_diffraction_moments(
        indexes, patterns, bad_pixels=_bad_pixels(), chunk_size=7, binning=_BINNING
    )

    assert moments is not None
    _assert_same_moments(moments, expected)


def test_the_last_snapshot_is_the_whole_accumulation() -> None:
    patterns = _patterns(30)
    indexes = numpy.arange(30)
    expected = compute_diffraction_moments(
        indexes, patterns, bad_pixels=_bad_pixels(), chunk_size=7, binning=_BINNING
    )
    snapshots = list(
        iterate_diffraction_moments(
            indexes,
            patterns,
            bad_pixels=_bad_pixels(),
            chunk_size=7,
            binning=_BINNING,
            num_snapshots=4,
        )
    )

    assert expected is not None
    assert [num_seen for num_seen, _ in snapshots] == [8, 15, 22, 30]
    _assert_same_moments(snapshots[-1][1], expected)


def test_each_snapshot_is_the_accumulation_of_its_prefix() -> None:
    patterns = _patterns(20)
    indexes = numpy.arange(20)

    for num_seen, moments in iterate_diffraction_moments(
        indexes, patterns, bad_pixels=_bad_pixels(), chunk_size=3, num_snapshots=3
    ):
        expected = compute_diffraction_moments(
            indexes[:num_seen], patterns[:num_seen], bad_pixels=_bad_pixels(), chunk_size=3
        )
        assert expected is not None
        assert moments.num_patterns == num_seen
        numpy.testing.assert_array_equal(moments.indexes, expected.indexes)
        numpy.testing.assert_allclose(moments.detector_sums, expected.detector_sums)
        numpy.testing.assert_allclose(moments.mean_pattern, expected.mean_pattern)


def test_snapshots_never_repeat_and_need_at_least_one() -> None:
    patterns = _patterns(3)
    indexes = numpy.arange(3)
    stops = [
        num_seen
        for num_seen, _ in iterate_diffraction_moments(
            indexes, patterns, bad_pixels=_bad_pixels(), num_snapshots=10
        )
    ]

    assert stops == [1, 2, 3]
    assert not list(
        iterate_diffraction_moments(indexes[:0], patterns[:0], bad_pixels=_bad_pixels())
    )

    with pytest.raises(ValueError, match='snapshot'):
        next(
            iterate_diffraction_moments(
                indexes, patterns, bad_pixels=_bad_pixels(), num_snapshots=0
            )
        )


def _with_detector_sums(detector_sums: list[float]) -> DiffractionMoments:
    """Moments whose detector_sums are exactly `detector_sums`, at scan indexes 0, 1, ..."""
    num_patterns = len(detector_sums)
    pattern = numpy.zeros(_SHAPE)
    rows = numpy.zeros(num_patterns)
    return DiffractionMoments(
        num_patterns=num_patterns,
        minimum_pattern=pattern,
        mean_pattern=pattern,
        maximum_pattern=pattern,
        bad_pixels=numpy.zeros(_SHAPE, dtype=bool),
        indexes=numpy.arange(num_patterns),
        detector_sums=numpy.asarray(detector_sums, dtype=numpy.float64),
        center_of_mass_x_px=rows,
        center_of_mass_y_px=rows.copy(),
    )


def test_an_unattenuated_scan_is_transparent() -> None:
    estimate = estimate_incident_beam(_with_detector_sums([64, 64, 64]))

    assert estimate.incident_photon_count == pytest.approx(64.0)
    assert estimate.mean_amplitude_transmission == pytest.approx(1.0)
    assert not estimate.decay_corrected


def test_without_i0_the_brightest_patterns_stand_in_for_the_empty_beam() -> None:
    detector_sums = [64.0, 32.0, 32.0, 32.0]
    estimate = estimate_incident_beam(_with_detector_sums(detector_sums))
    incident = numpy.quantile(detector_sums, 0.99)

    assert estimate.incident_photon_count == pytest.approx(incident)
    assert estimate.mean_amplitude_transmission == pytest.approx(numpy.sqrt(40.0 / incident))
    assert estimate_incident_beam(
        _with_detector_sums(detector_sums), quantile=1.0
    ).mean_amplitude_transmission == pytest.approx(numpy.sqrt(40.0 / 64.0))


def test_one_anomalous_pattern_does_not_set_the_incident_beam() -> None:
    detector_sums = [32.0] * 150 + [64.0] * 49 + [640.0]
    estimate = estimate_incident_beam(_with_detector_sums(detector_sums))

    assert estimate.incident_photon_count == pytest.approx(64.0)
    assert estimate.mean_amplitude_transmission == pytest.approx(
        numpy.sqrt(numpy.mean(detector_sums) / 64)
    )


def test_uncalibrated_i0_corrects_the_decay_before_the_quantile() -> None:
    """The beam halves for the second pattern, so its half-height total is no absorption."""
    estimate = estimate_incident_beam(_with_detector_sums([64.0, 32.0]), {0: 2.0, 1: 1.0})

    assert estimate.decay_corrected
    numpy.testing.assert_allclose(estimate.moments.detector_sums, [48.0, 48.0])
    assert estimate.incident_photon_count == pytest.approx(48.0)
    assert estimate.mean_amplitude_transmission == pytest.approx(1.0)


def test_calibrated_i0_gives_the_incident_photons_and_a_per_position_transmission() -> None:
    estimate = estimate_incident_beam(
        _with_detector_sums([64.0, 32.0]), {0: 32.0, 1: 32.0}, i0_photons_per_count=2.0
    )

    assert estimate.decay_corrected
    assert estimate.incident_photon_count == pytest.approx(64.0)
    # Per-position intensity transmissions are 1.0 and 0.5; their mean is 0.75.
    assert estimate.mean_amplitude_transmission == pytest.approx(numpy.sqrt(0.75))


def test_a_calibration_without_i0_is_unused() -> None:
    plain = estimate_incident_beam(_with_detector_sums([64.0, 32.0]))
    calibrated = estimate_incident_beam(_with_detector_sums([64.0, 32.0]), i0_photons_per_count=5.0)

    assert calibrated.incident_photon_count == pytest.approx(plain.incident_photon_count)
    assert calibrated.mean_amplitude_transmission == pytest.approx(
        plain.mean_amplitude_transmission
    )
    assert not calibrated.decay_corrected


def test_a_non_positive_calibration_leaves_i0_uncalibrated() -> None:
    uncalibrated = estimate_incident_beam(_with_detector_sums([64.0, 32.0]), {0: 2.0, 1: 1.0})
    zero = estimate_incident_beam(
        _with_detector_sums([64.0, 32.0]), {0: 2.0, 1: 1.0}, i0_photons_per_count=0.0
    )

    assert zero.incident_photon_count == pytest.approx(uncalibrated.incident_photon_count)


def test_positions_without_usable_i0_drop_out_of_a_calibrated_estimate() -> None:
    estimate = estimate_incident_beam(
        _with_detector_sums([64.0, 32.0]), {0: 0.0, 1: 64.0}, i0_photons_per_count=1.0
    )

    assert estimate.incident_photon_count == pytest.approx(64.0)
    assert estimate.mean_amplitude_transmission == pytest.approx(numpy.sqrt(0.5))


def test_an_implausible_calibration_is_reported_but_kept(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger='ptychodus.api.accumulate'):
        estimate = estimate_incident_beam(
            _with_detector_sums([64.0, 64.0]), {0: 32.0, 1: 32.0}, i0_photons_per_count=1.0
        )

    assert estimate.incident_photon_count == pytest.approx(32.0)
    assert estimate.mean_amplitude_transmission == pytest.approx(1.0)
    assert any('I0 calibration' in record.message for record in caplog.records)


def test_a_scan_that_recorded_nothing_is_transparent() -> None:
    estimate = estimate_incident_beam(_with_detector_sums([0.0, 0.0]))

    assert estimate.incident_photon_count == 0.0
    assert estimate.mean_amplitude_transmission == 1.0


def test_transmission_bounds_must_be_ordered() -> None:
    with pytest.raises(ValueError, match='minimum'):
        estimate_incident_beam(
            _with_detector_sums([1.0]),
            min_intensity_transmission=2.0,
            max_intensity_transmission=1.0,
        )
