"""The spectral reconstructor's declaration must persist as the settings layout it names.

Needs no PyTorch: the declaration is ptychodus's own, read through `model/declared.py`.
"""

from __future__ import annotations

from ptychodus.model.declared import ParameterDescription, declare_in, describe, restore
from ptychodus.model.processing.core import _BRANCHES_BY_LIBRARY
from ptychodus.model.settings import SettingsRegistry
from ptychodus.api.simulate.object import SpectralModulus
from ptychodus.plugins.ptychodus_torch.options import SpectralCompile, SpectralRefinementOptions

_BRANCHES = _BRANCHES_BY_LIBRARY['ptychodus-torch']


def _described() -> list[ParameterDescription]:
    (branch,) = _BRANCHES
    return list(describe(SpectralRefinementOptions(), prefix=branch.prefix))


def test_one_flat_group_covers_every_field() -> None:
    (branch,) = _BRANCHES
    assert branch.root_path == ''
    assert {description.name for description in _described()} == set(
        SpectralRefinementOptions.model_fields
    )


def test_every_key_carries_display_text() -> None:
    assert not [description.key for description in _described() if not description.label]


def test_an_edit_and_a_choice_restore_from_the_settings_group() -> None:
    (branch,) = _BRANCHES
    registry = SettingsRegistry()
    described = _described()
    parameters = declare_in(registry.create_group(branch.group_name), described)
    keys = {description.name: description.key for description in described}
    parameters[keys['num_iterations']].set_value(5)
    parameters[keys['modulus']].set_value('reference')
    parameters[keys['compile']].set_value('dynamic')

    restored = restore(SpectralRefinementOptions(), described, parameters)

    assert restored.num_iterations == 5
    assert restored.modulus is SpectralModulus.REFERENCE
    assert restored.compile is SpectralCompile.DYNAMIC


def test_the_iteration_bound_clamps_a_value_loaded_from_file() -> None:
    (branch,) = _BRANCHES
    registry = SettingsRegistry()
    described = _described()
    parameters = declare_in(registry.create_group(branch.group_name), described)
    key = next(d.key for d in described if d.name == 'num_iterations')
    parameters[key].set_value_from_string('50')
    assert parameters[key].get_value() == 10
