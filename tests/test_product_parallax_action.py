"""The product API's defocus action, run inline on the parallax fixtures.

Behaviors verified:
  - a resolved parallax sets the product's focus position to the negated defocus
  - a resolved defocus whose probe would leave gaps is raised to the coverage floor
  - an unresolved one, at focus, sets the window prior where the product states no focus,
    and leaves a stated focus alone
  - near-field data is refused without making an estimate
  - replacing a stated focus reports a disagreement in sign or beyond ParallaxRtol
  - the settings-driven estimate runs on insert only where EstimateDefocusFromParallax
    is set, as it is by default, and the product states no focus of its own
  - it runs on newly created products only, never on a copied, loaded or reconstructed one
  - inserting a product reaches the settings-driven estimate at all
  - autofocus, off by default, refines a resolved defocus only
"""

from __future__ import annotations

import logging
from dataclasses import replace
from unittest.mock import MagicMock, patch

import pytest

from ptychodus.api.defocus import (
    AutofocusEstimate,
    DefocusEstimate,
    DefocusMethod,
    SamplingDefocusEstimate,
)
from ptychodus.api.probe_positions import ProbePositionSequence
from ptychodus.api.product import ProductMetadata
from ptychodus.api.propagate import ExitWavePropagation
from ptychodus.model.settings import SettingsRegistry
from ptychodus.model.product import ProductAPI
from ptychodus.model.product.settings import ProductSettings
from ptychodus.model.task_manager import BackgroundTask, ForegroundTask, TaskManager

from parallax_scan_fixtures import (
    METADATA,
    OBJECT_GEOMETRY,
    PROBE_GEOMETRY,
    make_positions,
    simulate_scan,
)

_NEAR_FIELD_METADATA = replace(METADATA, exit_wave_propagation=ExitWavePropagation.ANGULAR_SPECTRUM)


class _InlineTaskManager(TaskManager):
    """Runs a background task and the foreground task it returns before returning."""

    def put_background_task(self, task: BackgroundTask) -> None:
        foreground_task = task()

        if foreground_task is not None:
            foreground_task()

    def put_foreground_task(self, task: ForegroundTask) -> None:
        task()


def _api(
    defocus_m: float,
    metadata: ProductMetadata = METADATA,
    *,
    settings: ProductSettings | None = None,
) -> tuple[ProductAPI, MagicMock]:
    """A ProductAPI over one stub product holding a simulated scan at *defocus_m*."""
    item = MagicMock()
    item.get_dataset.return_value.get_assembled_data.return_value = simulate_scan(defocus_m)
    item.get_metadata_item.return_value.get_metadata.return_value = metadata
    item.get_probe_positions_item.return_value.get_probe_positions.return_value = (
        ProbePositionSequence(make_positions())
    )
    item.get_geometry.return_value.get_object_geometry.return_value = OBJECT_GEOMETRY
    item.get_geometry.return_value.get_probe_geometry.return_value = PROBE_GEOMETRY
    repository = MagicMock()
    repository.__getitem__.return_value = item
    api = ProductAPI(
        _settings() if settings is None else settings,
        repository,
        MagicMock(),
        MagicMock(),
        MagicMock(),
        _InlineTaskManager(),
        MagicMock(),
    )
    return api, item


def _settings() -> ProductSettings:
    """Product settings with the bin size the fixture needs.

    Bins of two pixels: the fixture's bright field is only eight pixels in radius. Autofocus
    is off, so these tests measure the parallax alone; it has tests of its own below.
    """
    settings = ProductSettings(SettingsRegistry())
    settings.parallax_bin_size_px.set_value(2)
    settings.refine_defocus_by_autofocus.set_value(False)
    return settings


def _estimate(
    defocus_m: float, metadata: ProductMetadata = METADATA
) -> tuple[MagicMock, list[tuple[DefocusEstimate | None, bool]]]:
    api, item = _api(defocus_m, metadata)
    results: list[tuple[DefocusEstimate | None, bool]] = []

    api.estimate_defocus(
        0, on_finished=lambda estimate, applied: results.append((estimate, applied))
    )
    return item, results


@pytest.mark.parametrize('defocus_m', [2.0e-3, -2.0e-3])
def test_a_resolved_parallax_sets_the_focus_position(defocus_m: float) -> None:
    item, results = _estimate(defocus_m)

    [(estimate, applied)] = results
    assert applied
    assert estimate is not None
    assert estimate.method is DefocusMethod.PARALLAX and not estimate.is_floored
    # The parallax fit to the fixture's sampled bright field is about 3% off.
    assert estimate.defocus_distance_m == pytest.approx(defocus_m, rel=0.06)
    focus = item.get_metadata_item.return_value.focus_object_distance_m
    focus.set_value.assert_called_once_with(-estimate.defocus_distance_m)


def test_a_resolved_defocus_that_leaves_gaps_is_raised_to_the_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A floor of 5 mm stands in for a coarse scan; the 2 mm defocus keeps its sign."""
    floor = SamplingDefocusEstimate(
        window_defocus_magnitude_m=6.0e-3,
        floor_defocus_magnitude_m=5.0e-3,
        window_m=3.2e-6,
        coverage_step_m=2.0e-6,
        is_floor_capped=False,
    )
    monkeypatch.setattr(
        'ptychodus.api.defocus.estimate_defocus_from_sampling', lambda *a, **k: floor
    )
    item, [(estimate, applied)] = _estimate(-2.0e-3)

    assert applied and estimate is not None
    assert estimate.method is DefocusMethod.PARALLAX and estimate.is_floored
    assert estimate.defocus_distance_m == pytest.approx(-5.0e-3)
    item.get_metadata_item.return_value.focus_object_distance_m.set_value.assert_called_once_with(
        pytest.approx(5.0e-3)
    )


def test_an_unresolved_parallax_sets_the_window_prior_on_an_unstated_focus() -> None:
    item, [(estimate, applied)] = _estimate(0.0)

    assert applied and estimate is not None
    assert estimate.method is DefocusMethod.WINDOW
    assert estimate.sampling is not None
    assert abs(estimate.defocus_distance_m) == pytest.approx(
        estimate.sampling.window_defocus_magnitude_m
    )
    item.get_metadata_item.return_value.focus_object_distance_m.set_value.assert_called_once_with(
        -estimate.defocus_distance_m
    )


def test_an_unresolved_parallax_leaves_a_stated_focus_alone() -> None:
    """The window prior measures nothing, so it never replaces a stated focus."""
    item, [(estimate, applied)] = _estimate(0.0, replace(METADATA, focus_object_distance_m=-1e-3))

    assert estimate is not None and estimate.method is DefocusMethod.WINDOW
    assert not applied
    item.get_metadata_item.return_value.focus_object_distance_m.set_value.assert_not_called()


def test_near_field_data_is_refused() -> None:
    item, results = _estimate(2.0e-3, _NEAR_FIELD_METADATA)

    assert results == [(None, False)]
    item.get_metadata_item.return_value.focus_object_distance_m.set_value.assert_not_called()


# ---------------------------------------------------------------------------
# Replacing a stated focus
# ---------------------------------------------------------------------------


def _stated(defocus_m: float) -> ProductMetadata:
    """Metadata stating a focus, in the opposite frame from the defocus."""
    return replace(METADATA, focus_object_distance_m=-defocus_m)


def test_a_stated_focus_is_replaced_without_comment_when_it_agrees(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger='ptychodus.model.product.api'):
        item, [(estimate, applied)] = _estimate(2.0e-3, _stated(2.0e-3))

    assert applied and estimate is not None
    item.get_metadata_item.return_value.focus_object_distance_m.set_value.assert_called_once_with(
        -estimate.defocus_distance_m
    )
    assert caplog.records == []


@pytest.mark.parametrize(
    ('stated_m', 'reason'), [(-2.0e-3, 'the opposite sign'), (0.2e-3, 'ten times too small')]
)
def test_a_stated_focus_that_disagrees_is_replaced_with_a_warning(
    caplog: pytest.LogCaptureFixture, stated_m: float, reason: str
) -> None:
    with caplog.at_level(logging.WARNING, logger='ptychodus.model.product.api'):
        item, [(estimate, applied)] = _estimate(2.0e-3, _stated(stated_m))

    assert applied and estimate is not None, reason
    item.get_metadata_item.return_value.focus_object_distance_m.set_value.assert_called_once_with(
        -estimate.defocus_distance_m
    )
    assert any('against the' in record.getMessage() for record in caplog.records)


# ---------------------------------------------------------------------------
# The settings-driven estimate
# ---------------------------------------------------------------------------


def _maybe_estimate(
    *,
    enabled: bool,
    metadata: ProductMetadata = METADATA,
    has_dataset: bool = True,
) -> MagicMock:
    """Run _maybe_estimate_defocus and report whether it reached the measurement."""
    settings = _settings()
    settings.estimate_defocus_from_parallax.set_value(enabled)
    api, item = _api(2.0e-3, metadata, settings=settings)

    if not has_dataset:
        item.get_dataset.return_value = None

    with patch.object(ProductAPI, 'estimate_defocus') as estimate:
        api._maybe_estimate_defocus(0, block=True)

    return estimate


def test_the_setting_measures_a_product_that_states_no_focus() -> None:
    estimate = _maybe_estimate(enabled=True)

    estimate.assert_called_once_with(0, block=True)


def test_the_setting_measures_a_fresnel_transform_product_as_fraunhofer() -> None:
    """The Fresnel transform shares the far-field sampling the parallax is measured on."""
    metadata = replace(METADATA, exit_wave_propagation=ExitWavePropagation.FRESNEL_TRANSFORM)
    estimate = _maybe_estimate(enabled=True, metadata=metadata)

    estimate.assert_called_once_with(0, block=True)


@pytest.mark.parametrize(
    ('kwargs', 'reason'),
    [
        ({'enabled': False}, 'the setting is off'),
        ({'enabled': True, 'metadata': _stated(5.0e-3)}, 'the product states a focus'),
        ({'enabled': True, 'metadata': _NEAR_FIELD_METADATA}, 'near field'),
        ({'enabled': True, 'has_dataset': False}, 'no data is bound'),
    ],
)
def test_the_setting_measures_nothing_where_it_should_not(kwargs: dict, reason: str) -> None:
    assert not _maybe_estimate(**kwargs).called, reason


def test_inserting_a_product_reaches_the_settings_driven_estimate() -> None:
    """Guards the wiring rather than the decision: without this call the setting is inert."""
    api, _item = _api(2.0e-3)

    with patch.object(ProductAPI, '_maybe_estimate_defocus') as maybe:
        index = api.insert_new_product('test')

    maybe.assert_called_once_with(index, block=True)


def test_the_settings_driven_estimate_is_on_by_default() -> None:
    """The defocus is a guess no instrument knows in advance, so it is measured unasked."""
    assert ProductSettings(SettingsRegistry()).estimate_defocus_from_parallax.get_value()


def test_a_copied_loaded_or_reconstructed_product_keeps_its_focus() -> None:
    """Only a newly created product is measured; insert_product carries one as it is."""
    api, _item = _api(2.0e-3)

    with patch.object(ProductAPI, '_maybe_estimate_defocus') as maybe:
        api.insert_product(MagicMock())

    maybe.assert_not_called()


def test_a_product_from_settings_is_measured() -> None:
    api, _item = _api(2.0e-3)

    with patch.object(ProductAPI, '_maybe_estimate_defocus') as maybe:
        index = api.insert_product_from_settings()

    maybe.assert_called_once_with(index, block=True)


# ---------------------------------------------------------------------------
# Autofocus
# ---------------------------------------------------------------------------


def _autofocus(
    monkeypatch: pytest.MonkeyPatch,
    refined: AutofocusEstimate | Exception,
    defocus_m: float = 2.0e-3,
) -> tuple[MagicMock, list[tuple[DefocusEstimate | None, AutofocusEstimate | None, bool]]]:
    """Estimate with autofocus on, *refined* standing in for its answer."""

    def fake(*args: object, **kwargs: object) -> AutofocusEstimate:
        if isinstance(refined, Exception):
            raise refined

        return refined

    monkeypatch.setattr('ptychodus.api.defocus.estimate_defocus_by_autofocus', fake)
    settings = _settings()
    settings.refine_defocus_by_autofocus.set_value(True)
    api, item = _api(defocus_m, settings=settings)
    results: list[tuple[DefocusEstimate | None, AutofocusEstimate | None, bool]] = []
    api.estimate_defocus(
        0,
        on_finished=lambda estimate, applied: results.append(
            (estimate, None if estimate is None else estimate.autofocus, applied)
        ),
    )
    return item, results


_REFINED = AutofocusEstimate(
    defocus_distance_m=2.6e-3,
    candidates_m=(1.0e-3, 2.6e-3, 6.0e-3),
    residuals=(0.3, 0.1, 0.3),
    num_patterns=361,
    kept_initial=False,
    on_edge=False,
)


def test_autofocus_sets_the_focus_position_it_refines(monkeypatch: pytest.MonkeyPatch) -> None:
    item, [(estimate, refined, applied)] = _autofocus(monkeypatch, _REFINED)

    assert applied and estimate is not None
    assert refined is _REFINED
    item.get_metadata_item.return_value.focus_object_distance_m.set_value.assert_called_once_with(
        -2.6e-3
    )


def test_autofocus_that_keeps_the_parallax_defocus_applies_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    item, [(estimate, refined, applied)] = _autofocus(
        monkeypatch, replace(_REFINED, kept_initial=True)
    )

    assert applied and estimate is not None and refined is not None
    assert estimate.method is DefocusMethod.PARALLAX
    item.get_metadata_item.return_value.focus_object_distance_m.set_value.assert_called_once_with(
        -estimate.defocus_distance_m
    )


def test_a_failed_autofocus_applies_the_parallax_defocus(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger='ptychodus.api.defocus'):
        item, [(estimate, refined, applied)] = _autofocus(monkeypatch, ValueError('no pairs'))

    assert applied and estimate is not None and refined is None
    item.get_metadata_item.return_value.focus_object_distance_m.set_value.assert_called_once_with(
        -estimate.defocus_distance_m
    )
    assert 'Autofocus failed' in caplog.text


def test_an_unresolved_parallax_is_not_autofocused(monkeypatch: pytest.MonkeyPatch) -> None:
    item, [(estimate, refined, applied)] = _autofocus(
        monkeypatch, AssertionError('autofocus refines a resolved defocus only'), defocus_m=0.0
    )

    assert estimate is not None and refined is None
    assert estimate.method is DefocusMethod.WINDOW


def test_autofocus_is_off_by_default() -> None:
    """It costs a minute or more, and the reconstruction refines the probe regardless."""
    assert not ProductSettings(SettingsRegistry()).refine_defocus_by_autofocus.get_value()
