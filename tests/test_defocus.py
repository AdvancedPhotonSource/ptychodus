"""The defocus the sampling implies, and the chain that chooses an initial probe's defocus.

The scans are the far-field disk-probe simulations of ``parallax_scan_fixtures``: a 64-pixel
window of 50 nm pixels, so 3.2 um, scanned on a jittered 200 nm raster.

Behaviors verified:
  - the window prior's probe fills half its window, and a window twice as wide doubles it
  - the coverage floor is measured over the positions that pair with the patterns, is zero
    where the waist spans the step, is absent without a step, and is capped, with a warning,
    at the window
  - a resolved parallax defocus is applied, raised to the floor, keeping its sign, where its
    probe would leave gaps
  - an unresolved or absent estimate takes the window prior, signed by the parallax
    estimate where one was made, and nothing estimable leaves the focus at zero
  - autofocus runs only given the patterns, and its answer counts only where it moved
"""

from __future__ import annotations

from dataclasses import replace
import logging
import math
from typing import Any

import numpy
import pytest

from parallax_scan_fixtures import (
    METADATA,
    OBJECT_GEOMETRY,
    PROBE_GEOMETRY,
    WAVELENGTH_M,
    accumulate_scan,
    make_positions,
    make_probe,
    simulate_scan,
)
from ptychodus.api.constants import PI
from ptychodus.api.defocus import (
    AutofocusEstimate,
    DefocusEstimate,
    DefocusMethod,
    ParallaxEstimate,
    SamplingDefocusEstimate,
    estimate_defocus,
    estimate_defocus_from_sampling,
)
from ptychodus.api.probe_positions import ProbePosition, ProbePositionSequence

_WINDOW_M = PROBE_GEOMETRY.width_px * PROBE_GEOMETRY.pixel_width_m


def _sampling(
    positions: list[ProbePosition] | None = None, **kwargs: Any
) -> SamplingDefocusEstimate:
    return estimate_defocus_from_sampling(
        accumulate_scan(2.0e-3),
        ProbePositionSequence(make_positions() if positions is None else positions),
        PROBE_GEOMETRY,
        photon_wavelength_m=WAVELENGTH_M,
        **kwargs,
    )


def _participation_diameter_m(defocus_m: float) -> float:
    intensity = numpy.abs(make_probe(defocus_m).get_array()) ** 2
    area_px = intensity.sum() ** 2 / (intensity**2).sum()
    return 2.0 * math.sqrt(area_px / PI) * PROBE_GEOMETRY.pixel_width_m


def test_the_window_prior_probe_fills_half_its_window() -> None:
    sampling = _sampling()

    assert sampling.window_m == pytest.approx(_WINDOW_M)
    # The defocused disk's participation diameter lands 2.4% short of half the window here.
    assert _participation_diameter_m(sampling.window_defocus_magnitude_m) == pytest.approx(
        0.5 * _WINDOW_M, rel=0.05
    )


def test_a_window_twice_as_wide_doubles_the_window_prior() -> None:
    wider = replace(PROBE_GEOMETRY, width_px=128, height_px=128)

    narrow, wide = _sampling(), _sampling(window_geometry=wider)

    assert wide.window_m == pytest.approx(2.0 * narrow.window_m)
    # Far beyond the waist the beam width grows linearly with the defocus.
    assert wide.window_defocus_magnitude_m == pytest.approx(
        2.0 * narrow.window_defocus_magnitude_m, rel=0.01
    )


def test_the_floor_is_the_step_of_the_positions_that_pair_with_patterns() -> None:
    positions = make_positions()
    # A second reading at every index averages into the first; positions past the last
    # pattern pair with none.
    doubled = positions + [replace(p, x_m=p.x_m + 1.0e-9) for p in positions]
    stray = [
        ProbePosition(index=len(positions) + k, x_m=5.0e-6 + k * 1.0e-6, y_m=0.0) for k in range(5)
    ]

    expected = _sampling().coverage_step_m
    # Only a sanity anchor: the estimate reads the 0.2 um grid 1.8 % long.
    assert expected == pytest.approx(2.0e-7, rel=0.05)
    assert _sampling(doubled).coverage_step_m == pytest.approx(expected)
    assert _sampling(positions + stray).coverage_step_m == pytest.approx(expected)


def test_without_a_step_there_is_no_floor() -> None:
    line = [ProbePosition(index=p.index, x_m=p.x_m, y_m=0.0) for p in make_positions()]

    sampling = _sampling(line)

    assert sampling.coverage_step_m is None
    assert sampling.floor_defocus_magnitude_m == 0.0
    assert sampling.window_defocus_magnitude_m > 0.0


def test_a_step_wider_than_the_window_caps_the_floor_with_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Positions in micrometers read as meters put the step far past the window."""
    in_wrong_units = [replace(p, x_m=p.x_m * 1.0e3, y_m=p.y_m * 1.0e3) for p in make_positions()]

    with caplog.at_level(logging.WARNING, logger='ptychodus.api.defocus'):
        sampling = _sampling(in_wrong_units)

    assert sampling.is_floor_capped
    assert 'wrong units' in caplog.text
    # The floor is a probe as wide as the window, beyond the half-window prior.
    assert sampling.floor_defocus_magnitude_m == pytest.approx(
        2.0 * _sampling().window_defocus_magnitude_m, rel=0.01
    )
    assert sampling.window_defocus_magnitude_m == sampling.floor_defocus_magnitude_m


# ---------------------------------------------------------------------------
# The chain
# ---------------------------------------------------------------------------


def _estimate(
    true_defocus_m: float = 0.0, *, positions: list[ProbePosition] | None = None, **kwargs: Any
) -> DefocusEstimate:
    moments = kwargs.pop('moments', accumulate_scan(true_defocus_m))
    return estimate_defocus(
        moments,
        ProbePositionSequence(make_positions() if positions is None else positions),
        OBJECT_GEOMETRY,
        PROBE_GEOMETRY,
        photon_wavelength_m=WAVELENGTH_M,
        detector_distance_m=METADATA.detector_distance_m,
        **kwargs,
    )


def _parallax_answers(monkeypatch: pytest.MonkeyPatch, answer: ParallaxEstimate | None) -> None:
    monkeypatch.setattr(
        'ptychodus.api.defocus.estimate_defocus_from_parallax', lambda *a, **k: answer
    )


@pytest.mark.parametrize('defocus_m', [2.0e-3, -2.0e-3])
def test_a_resolved_parallax_defocus_is_applied(defocus_m: float) -> None:
    estimate = _estimate(defocus_m)

    assert estimate.method is DefocusMethod.PARALLAX and not estimate.is_floored
    assert estimate.parallax is not None
    assert estimate.defocus_distance_m == estimate.parallax.defocus_distance_m
    # The parallax fit to the fixture's sampled bright field is about 3% off.
    assert estimate.defocus_distance_m == pytest.approx(defocus_m, rel=0.06)


def test_a_resolved_defocus_that_leaves_gaps_is_raised_to_the_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resolved, but far short of spanning a 600 nm step, which the 255 nm waist does not."""
    _parallax_answers(
        monkeypatch,
        ParallaxEstimate(
            defocus_distance_m=-1.0e-5,
            standard_error_m=1.0e-7,
            depth_of_focus_m=1.0e-6,
            num_bins=9,
        ),
    )
    coarse = [replace(p, x_m=3.0 * p.x_m, y_m=3.0 * p.y_m) for p in make_positions()]

    estimate = _estimate(2.0e-3, positions=coarse)

    assert estimate.method is DefocusMethod.PARALLAX and estimate.is_floored
    assert estimate.sampling is not None
    assert estimate.sampling.floor_defocus_magnitude_m > 1.0e-5
    assert estimate.defocus_distance_m == pytest.approx(
        -estimate.sampling.floor_defocus_magnitude_m
    )


def test_a_waist_that_spans_the_step_needs_no_floor() -> None:
    """The fixture's 255 nm waist already spans its 200 nm step."""
    sampling = _sampling()

    assert sampling.coverage_step_m is not None
    assert sampling.floor_defocus_magnitude_m == 0.0


def test_an_unresolved_defocus_at_focus_takes_the_window_prior() -> None:
    """A probe at focus gives an insignificant parallax, which is no evidence of focus."""
    estimate = _estimate(0.0)

    assert estimate.parallax is not None and not estimate.parallax.is_resolved()
    assert estimate.method is DefocusMethod.WINDOW
    assert estimate.sampling is not None
    assert abs(estimate.defocus_distance_m) == estimate.sampling.window_defocus_magnitude_m
    assert math.copysign(1.0, estimate.defocus_distance_m) == math.copysign(
        1.0, estimate.parallax.defocus_distance_m
    )


@pytest.mark.parametrize(
    ('answer', 'sign'),
    [
        (
            ParallaxEstimate(
                defocus_distance_m=-1.0e-6,
                standard_error_m=1.0e-3,
                depth_of_focus_m=1.0e-3,
                num_bins=9,
            ),
            -1.0,
        ),
        (None, 1.0),
    ],
    ids=['insignificant', 'none'],
)
def test_the_window_prior_takes_the_sign_of_any_parallax_estimate(
    monkeypatch: pytest.MonkeyPatch, answer: ParallaxEstimate | None, sign: float
) -> None:
    _parallax_answers(monkeypatch, answer)

    estimate = _estimate()

    assert estimate.method is DefocusMethod.WINDOW
    assert math.copysign(1.0, estimate.defocus_distance_m) == sign


def test_unbinned_moments_take_the_window_prior_without_a_parallax(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError('The parallax needs binned patterns.')

    monkeypatch.setattr('ptychodus.api.defocus.estimate_defocus_from_parallax', fail)

    estimate = _estimate(moments=accumulate_scan(2.0e-3, bin_size_px=None))

    assert estimate.parallax is None
    assert estimate.method is DefocusMethod.WINDOW


def test_nothing_estimable_leaves_the_focus_at_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise ValueError('no signal above the noise floor')

    _parallax_answers(monkeypatch, None)
    monkeypatch.setattr('ptychodus.api.defocus.estimate_defocus_from_sampling', refuse)

    estimate = _estimate()

    assert estimate.method is DefocusMethod.NONE
    assert estimate.defocus_distance_m == 0.0


_REFINED = AutofocusEstimate(
    defocus_distance_m=2.6e-3,
    candidates_m=(),
    residuals=(),
    num_patterns=1,
    kept_initial=False,
    on_edge=False,
)


def _autofocus_answers(monkeypatch: pytest.MonkeyPatch, answer: AutofocusEstimate) -> list[object]:
    calls: list[object] = []

    def record(*args: object, **kwargs: object) -> AutofocusEstimate:
        calls.append(args)
        return answer

    monkeypatch.setattr('ptychodus.api.defocus.estimate_defocus_by_autofocus', record)
    return calls


def test_autofocus_runs_only_given_the_patterns(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _autofocus_answers(monkeypatch, _REFINED)

    assert _estimate(2.0e-3).method is DefocusMethod.PARALLAX
    assert calls == []

    refined = _estimate(2.0e-3, assembled_data=simulate_scan(2.0e-3))

    assert len(calls) == 1
    assert refined.method is DefocusMethod.AUTOFOCUS
    assert refined.defocus_distance_m == pytest.approx(2.6e-3)


def test_autofocus_that_keeps_the_parallax_value_is_no_autofocus_estimate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _autofocus_answers(monkeypatch, replace(_REFINED, kept_initial=True))

    estimate = _estimate(2.0e-3, assembled_data=simulate_scan(2.0e-3))

    assert estimate.method is DefocusMethod.PARALLAX
    assert estimate.autofocus is not None
    assert estimate.parallax is not None
    assert estimate.defocus_distance_m == estimate.parallax.defocus_distance_m
