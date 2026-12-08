"""A product's probe positions are stored without their I0 while DiscardI0 is set."""

import numpy

from ptychodus.api.probe_positions import ProbePosition, ProbePositionSequence
from ptychodus.model.observer import Observable, Observer
from ptychodus.model.product.probe_positions.builder import FromMemoryProbePositionsBuilder
from ptychodus.model.product.probe_positions.item import ProbePositionsRepositoryItem
from ptychodus.model.product.probe_positions.settings import ProbePositionsSettings
from ptychodus.model.settings import SettingsRegistry


class _CountingObserver(Observer):
    def __init__(self) -> None:
        self.num_updates = 0

    def _update(self, observable: Observable) -> None:
        self.num_updates += 1


def _positions_with_i0() -> ProbePositionSequence:
    return ProbePositionSequence(
        [ProbePosition(index, 1e-7 * index, 0.0, i0=100.0 + index) for index in range(5)]
    )


def _make_item(
    settings: ProbePositionsSettings,
) -> ProbePositionsRepositoryItem:
    rng = numpy.random.default_rng(0)
    builder = FromMemoryProbePositionsBuilder(rng, settings, _positions_with_i0())
    return ProbePositionsRepositoryItem(rng, settings, builder)


def test_i0_is_kept_by_default() -> None:
    item = _make_item(ProbePositionsSettings(SettingsRegistry()))

    i0 = item.get_probe_positions().get_i0()

    assert i0 is not None
    numpy.testing.assert_array_equal(i0, 100.0 + numpy.arange(5))


def test_setting_discard_i0_stores_the_positions_without_it() -> None:
    item = _make_item(ProbePositionsSettings(SettingsRegistry()))
    observer = _CountingObserver()
    item.add_observer(observer)

    item.discard_i0.set_value(True)

    positions = item.get_probe_positions()
    assert positions.get_i0() is None
    numpy.testing.assert_array_equal(positions.get_indexes(), numpy.arange(5))
    assert observer.num_updates > 0

    item.discard_i0.set_value(False)

    assert item.get_probe_positions().get_i0() is not None


def test_a_saved_setting_discards_the_i0_of_assigned_positions() -> None:
    settings = ProbePositionsSettings(SettingsRegistry())
    settings.discard_i0.set_value(True)
    item = _make_item(settings)

    assert item.get_probe_positions().get_i0() is None

    item.assign(_positions_with_i0())

    assert item.get_probe_positions().get_i0() is None
