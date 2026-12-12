"""Consistency checks between ptychodus pty-chi settings and pty-chi Options.

pty-chi's ``Options`` classes are Pydantic dataclasses that enforce every
``ge``/``gt``/``le`` constraint at construction time. These tests build the full
per-reconstructor task-options object from the live settings and let pty-chi's
validators run, so a default or a bound that pty-chi would reject surfaces
here rather than as a reconstruction-time crash. No GPU or real dataset is required — per-field validation runs at
construction; the task-level ``.check()`` and ``check_task_data()`` cross
validation only runs inside ``PtychographyTask``.

Task data no longer travels in the options at all: pty-chi takes it as
``PtychographyTask`` keyword arguments and deprecates the option fields, so
these tests also pin down that separation.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import argparse
from collections.abc import Callable
from functools import partial
import math
import operator

import numpy
import pytest
import yaml

pytest.importorskip('ptychi')

from ptychodus.api.constants import energy_eV_to_wavelength_m
from ptychodus.api.geometry import ImageExtent, PixelGeometry
from ptychodus.api.object import Object, ObjectCenter
from ptychodus.api.probe import ProbeEnsemble
from ptychodus.api.probe_positions import ProbePosition, ProbePositionSequence
from ptychodus.api.product import Product, ProductMetadata
from ptychodus.api.propagate import ExitWavePropagation, compute_object_plane_pixel_geometry
from ptychodus.api.reconstruct import ReconstructInput
from ptychodus.model.parameters import IntegerParameter, RealParameter
from ptychodus.model.settings import SettingsRegistry
from ptychi.api import (
    RECONSTRUCTOR_OPTIONS_MAP,
    LSQMLOptions,
    LSQMLReconstructorOptions,
    NearFieldPropagators,
    ObjectPosOriginCoordsMethods,
    ObjProbeJointStepSizeMethods,
    Reconstructors,
)
from ptychi.api.options.data import PtychographyDataOptions
from ptychi.api.options.task import PtychographyTaskOptions
import torch

from ptychodus.model.processing import ProcessingParameterStore
from ptychodus.model.processing._ptychi_sections import sections_for
from ptychodus.plugins.ptychi.task import _recover_layer_spacing_m

# Deliberately imported at module scope: this file already does
# ``pytest.importorskip('ptychi')`` above.
from ptychodus.plugins.ptychi.algorithms import (  # noqa: E402
    _ALGORITHM_CLASSES,
    build_reconstructors,
)
from ptychodus.plugins.ptychi.options import PtyChiOptions, apply_to_task  # noqa: E402

# The name pty-chi registers itself under, which is how the parameter store files it.
_LIBRARY = 'pty-chi'
from ptychodus.api.plugins import PluginRegistry  # noqa: E402
from ptychodus.cli._reconstruct_common import (  # noqa: E402
    add_print_options_argument,
    default_reconstruction,
    parse_reconstruction,
)
from ptychodus.plugins.ptychi.options import _DATA_DERIVED_TASK_FIELDS  # noqa: E402
from ptychodus.plugins.ptychi.algorithms import task_options_classes  # noqa: E402
from ptychodus.plugins.ptychi.task import (  # noqa: E402
    _initial_opr_mode_weights,
    align_task_options_with_product,
    dump_task_options,
    dump_task_options_yaml,
    load_task_options,
    load_task_options_from_mapping,
    reconstruct_with_ptychi,
    verify_exit_wave_propagation,
)

PIXEL_M = 1.0e-9
# Every expected value below is a distinct witness: none coincides with a
# pty-chi default (1.0 m, 1e-9 m, inf, 0.0), so a test cannot pass by accident
# if the helper drops the field it is checking.
DETECTOR_DISTANCE_M = 2.5
PHOTON_ENERGY_EV = 10_000.0
PROBE_PHOTON_COUNT = 1.25e6
OBJ_HEIGHT_PX = 32
OBJ_WIDTH_PX = 40
PROBE_HEIGHT_PX = 8
PROBE_WIDTH_PX = 8
NUM_PATTERNS = 3


def _make_reconstruct_input() -> ReconstructInput:
    rng = numpy.random.default_rng(0)
    obj = Object(
        array=(
            rng.standard_normal((1, OBJ_HEIGHT_PX, OBJ_WIDTH_PX))
            + 1j * rng.standard_normal((1, OBJ_HEIGHT_PX, OBJ_WIDTH_PX))
        ).astype(numpy.complex128),
        pixel_geometry=PixelGeometry(width_m=PIXEL_M, height_m=PIXEL_M),
        center=ObjectCenter(x_m=0.0, y_m=0.0),
        layer_spacing_m=[],
    )
    probes = ProbeEnsemble(
        array=(
            rng.standard_normal((1, 1, PROBE_HEIGHT_PX, PROBE_WIDTH_PX))
            + 1j * rng.standard_normal((1, 1, PROBE_HEIGHT_PX, PROBE_WIDTH_PX))
        ).astype(numpy.complex128),
        opr_weights=None,
        pixel_geometry=PixelGeometry(width_m=PIXEL_M, height_m=PIXEL_M),
    )
    positions = ProbePositionSequence(
        [ProbePosition(index=i, x_m=i * PIXEL_M, y_m=-i * PIXEL_M) for i in range(NUM_PATTERNS)]
    )
    product = Product(
        metadata=ProductMetadata(
            name='test',
            comments='',
            detector_distance_m=DETECTOR_DISTANCE_M,
            photon_energy_eV=PHOTON_ENERGY_EV,
            probe_photon_count=PROBE_PHOTON_COUNT,
            exposure_time_s=1.0,
            mass_attenuation_m2_per_kg=0.0,
            tomography_angle_deg=0.0,
        ),
        probe_positions=positions,
        probes=probes,
        object_=obj,
        losses=[],
    )
    patterns = rng.random((NUM_PATTERNS, PROBE_HEIGHT_PX, PROBE_WIDTH_PX)).astype(numpy.float32)
    bad_pixels = numpy.zeros((PROBE_HEIGHT_PX, PROBE_WIDTH_PX), dtype=numpy.bool_)
    return ReconstructInput(
        diffraction_patterns=patterns,
        bad_pixels=bad_pixels,
        product=product,
    )


class _Harness:
    """Every pty-chi algorithm, with the live settings generated behind it.

    The same arrangement a run uses: each reconstructor's declaration is
    registered with a parameter store, and options are read back out of it.
    Exercising that path is the point -- a test that built options straight
    from the declaration would skip the flattening and the restoration that
    stand between a settings file and pty-chi.

    DM is first, because two assertions below take the first algorithm.
    """

    def __init__(self) -> None:
        self.registry = SettingsRegistry()
        self.store = ProcessingParameterStore(self.registry)
        self._names: list[str] = []
        self._group_names: dict[str, set[str]] = {}

        for reconstructor in build_reconstructors():
            sections = sections_for(reconstructor.name, reconstructor.get_default_options())
            self.store.register(_LIBRARY, reconstructor, sections)
            self._names.append(reconstructor.name)
            self._group_names[reconstructor.name] = {section.group_name for section in sections}

    @property
    def names(self) -> list[str]:
        return list(self._names)

    def parameter(self, group: str, key: str):
        return self.registry[group].parameters()[key]

    def declared_task_options(self, name: str):
        """What the settings alone produce, before the product has a say."""
        return apply_to_task(self.store.get_options(_LIBRARY, name))

    def task_options(self, name: str, product: Product):
        # Building each task-options tree runs pty-chi's Pydantic validators
        # over every sub-option object.
        return align_task_options_with_product(self.declared_task_options(name), product)

    def all_task_options(self, product: Product) -> list:
        return [self.task_options(name, product) for name in self._names]

    def task_options_reading(self, group_name: str, product: Product) -> list:
        """The task options of every algorithm whose settings include *group_name*."""
        return [
            self.task_options(name, product)
            for name in self._names
            if group_name in self._group_names[name]
        ]

    def numeric_parameters(self):
        for group_name in sorted(self.registry):
            if not group_name.startswith('PtyChi'):
                continue

            for key, parameter in self.registry[group_name].parameters().items():
                if isinstance(parameter, (RealParameter, IntegerParameter)):
                    yield group_name, key, parameter


def test_default_settings_build_valid_options() -> None:
    """Every reconstructor's default options must satisfy pty-chi's validators.

    Building them is what runs the validators; the type check proves each algorithm built
    its own task options rather than a shared default.
    """
    harness = _Harness()
    options = harness.all_task_options(_make_reconstruct_input().product)

    classes = task_options_classes()
    assert [type(task) for task in options] == [classes[name] for name in harness.names]


def test_lsqml_settings_default_to_real_least_squares_step_sizes() -> None:
    """ptychodus takes the joint step-size method pty-chi announces for 2.7.0, and leaves
    the first-epoch probe rescale at pty-chi's own default, which matches a probe to its
    data."""
    options = _Harness().task_options('LSQML', _make_reconstruct_input().product)

    reconstructor_options = options.reconstructor_options
    assert isinstance(reconstructor_options, LSQMLReconstructorOptions)
    assert reconstructor_options.obj_prb_joint_step_size_method is (
        ObjProbeJointStepSizeMethods.REAL_LSQ
    )
    assert (
        reconstructor_options.rescale_probe_intensity_in_first_epoch
        == LSQMLReconstructorOptions().rescale_probe_intensity_in_first_epoch
    )


def test_boundary_values_build_valid_options() -> None:
    """Setting each numeric parameter to its declared min/max must stay valid.

    This catches ptychodus bounds that are looser than pty-chi's enforced
    constraints (e.g. an inclusive minimum of 0 where pty-chi requires ``gt=0``).

    Each bound is checked against every algorithm that reads its group: a shared group
    feeds each algorithm's own options classes, whose constraints may differ. The
    seconds this takes go to reading the options back through the store, as a run does.
    """
    harness = _Harness()
    product = _make_reconstruct_input().product

    for group_name, key, parameter in harness.numeric_parameters():
        original = parameter.get_value()
        for bound in (parameter.get_minimum(), parameter.get_maximum()):
            if bound is None:
                continue
            parameter.set_value(bound)
            try:
                harness.task_options_reading(group_name, product)
            except Exception as exc:  # noqa: BLE001 - surface the offending parameter
                pytest.fail(
                    f'{group_name}.{key} = {bound!r} produced invalid pty-chi options: {exc}'
                )
        parameter.set_value(original)


def test_hard_limits_are_serialized_as_lists() -> None:
    """Enabled magnitude/phase hard limits must be plain lists (pty-chi rejects ndarrays)."""
    harness = _Harness()

    for key in (
        'ConstrainHardLimits',
        'ConstrainHardLimitsEnableAbs',
        'ConstrainHardLimitsEnablePhase',
    ):
        harness.parameter('PtyChiObject', key).set_value(True)

    options = harness.task_options('DM', _make_reconstruct_input().product)
    hard_limits = options.object_options.hard_limits_magnitude_phase
    assert isinstance(hard_limits.abs_lim, list)
    assert isinstance(hard_limits.phase_lim, list)
    # Other serializable-array object fields must also be plain lists/tuples.
    assert isinstance(options.object_options.position_origin_coords, (list, tuple))
    # The test probe is even on both axes, so its axis lies half a pixel past its midpoint.
    assert list(options.object_options.position_origin_coords) == [0.5, 0.5]
    assert (
        options.object_options.determine_position_origin_coords_by
        is ObjectPosOriginCoordsMethods.SPECIFIED
    )
    assert options.object_options.slice_spacings_m is None or isinstance(
        options.object_options.slice_spacings_m, (list, tuple)
    )


def test_compact_mode_clustering_stride_is_at_least_one() -> None:
    """Disabled compact-mode clustering must still yield a stride >= 1 for pty-chi."""
    # Default (disabled) value is 0; pty-chi's stride field is now ge=1.
    options = _Harness().task_options('DM', _make_reconstruct_input().product)
    assert options.reconstructor_options.compact_mode_update_clustering_stride >= 1
    assert options.reconstructor_options.compact_mode_update_clustering is False


def test_built_options_carry_no_task_data() -> None:
    """Options must be settings-only; pty-chi deprecates carrying task data in them.

    pty-chi still honours the option fields, but warns per field and documents
    them as temporarily supported. Those warnings fire child-side and never
    reach the parent, so these ``is None`` assertions are the guard that keeps
    ptychodus off the deprecated path.
    """
    parameters = _make_reconstruct_input()

    for options in _Harness().all_task_options(parameters.product):
        assert options.data_options.data is None
        assert options.data_options.valid_pixel_mask is None
        assert options.object_options.initial_guess is None
        assert options.probe_options.initial_guess is None
        assert options.probe_position_options.position_x_px is None
        assert options.probe_position_options.position_y_px is None
        assert options.opr_mode_weight_options.initial_weights is None


def _make_probes(num_coherent_modes: int, opr_weights: numpy.ndarray | None) -> ProbeEnsemble:
    rng = numpy.random.default_rng(1)
    shape = (num_coherent_modes, 1, PROBE_HEIGHT_PX, PROBE_WIDTH_PX)
    return ProbeEnsemble(
        array=(rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(
            numpy.complex128
        ),
        opr_weights=opr_weights,
        pixel_geometry=PixelGeometry(width_m=PIXEL_M, height_m=PIXEL_M),
    )


def test_initial_opr_mode_weights_falls_back_to_primary_mode() -> None:
    """A multi-mode probe with no OPR weights must yield all weight on the primary mode.

    ``reconstruct_with_ptychi`` runs only inside the GPU subprocess, so this
    fallback is otherwise reachable only from a real reconstruction. Importing
    the module parent-side is safe: it imports ``ptychi.api.options.task`` at
    module scope and defers ``PtychographyTask`` into the function body.
    """
    probes = _make_probes(3, opr_weights=None)

    with pytest.raises(ValueError):
        probes.get_opr_weights()

    weights = _initial_opr_mode_weights(probes)
    assert weights is not None
    assert weights.shape == (probes.num_coherent_modes,)
    assert weights == pytest.approx([1.0, 0.0, 0.0])


def test_initial_opr_mode_weights_defers_single_mode_to_ptychi() -> None:
    """A single-mode probe with no OPR weights must leave pty-chi its default of ones."""
    assert _initial_opr_mode_weights(_make_probes(1, opr_weights=None)) is None


@pytest.mark.parametrize('num_coherent_modes', [1, 2])
def test_initial_opr_mode_weights_passes_through_existing_weights(
    num_coherent_modes: int,
) -> None:
    """A probe that carries OPR weights must have them used as-is, not replaced."""
    opr_weights = numpy.random.default_rng(2).random((NUM_PATTERNS, num_coherent_modes))
    probes = _make_probes(num_coherent_modes, opr_weights=opr_weights)

    assert _initial_opr_mode_weights(probes) is probes.get_opr_weights()


def test_no_setting_selects_the_propagation_mode() -> None:
    """The regime is a property of the experiment, so the reconstructor settings must
    not carry a second switch for it.

    ``data_options`` leaves ``free_space_propagation_distance_m`` at pty-chi's own
    default; the product supplies the value during alignment. See
    ``test_near_field_distance_comes_from_the_product``.
    """
    harness = _Harness()

    parameters = harness.registry['PtyChi'].parameters()
    assert 'UseFarFieldPropagation' not in parameters
    assert not any('NearFieldPropagator' in key for key in parameters)
    assert (
        harness.declared_task_options('DM').data_options.free_space_propagation_distance_m
        == PtychographyDataOptions().free_space_propagation_distance_m
    )


def test_near_field_distance_comes_from_the_product() -> None:
    """A product declaring near field supplies the distance; far field stays infinite."""
    harness = _Harness()
    parameters = _make_reconstruct_input()

    near_field = _with_propagation(parameters.product, ExitWavePropagation.ANGULAR_SPECTRUM)
    options = harness.task_options('DM', near_field)
    assert options.data_options.free_space_propagation_distance_m == pytest.approx(
        near_field.metadata.detector_distance_m
    )

    options = harness.task_options('DM', parameters.product)
    assert options.data_options.free_space_propagation_distance_m == numpy.inf


def test_options_round_trip_through_the_wire_format() -> None:
    """Serializing and reloading must preserve the algorithm-specific subclass.

    ``load_from_dict`` resolves nested options through declared field
    annotations, so loading into a plain ``PtychographyTaskOptions`` would
    downcast ``reconstructor_options`` to its base class and silently drop
    every algorithm-specific field. The subclass check below is what catches
    that.
    """
    for task_options in _Harness().all_task_options(_make_reconstruct_input().product):
        loaded = load_task_options(dump_task_options(task_options))

        assert type(loaded) is type(task_options)
        # Compare the parsed wire content rather than get_dict() directly:
        # pydantic coerces int defaults to float on load and JSON has no
        # tuples, so a raw dict comparison would test those artifacts.
        assert json.loads(dump_task_options(loaded)) == json.loads(dump_task_options(task_options))


def test_lsqml_algorithm_specific_field_survives_round_trip() -> None:
    """A field that exists only on the subclass must come back with its value."""
    harness = _Harness()
    harness.parameter('PtyChiLSQML', 'MomentumAccelerationGain').set_value(0.75)

    task_options = harness.task_options('LSQML', _make_reconstruct_input().product)

    loaded = load_task_options(dump_task_options(task_options))

    # Narrowed, not cast: the round trip must preserve the LSQML subclass, and only
    # that subclass carries the field.
    assert isinstance(loaded.reconstructor_options, LSQMLReconstructorOptions)
    assert loaded.reconstructor_options.momentum_acceleration_gain == pytest.approx(0.75)


def test_algorithm_task_options_class_matches_built_options() -> None:
    """Each algorithm must build the ``task_options_cls`` its spec names.

    Fails when a subclass sets ``spec.task_options_cls`` to a class whose
    ``get_reconstructor_type()`` disagrees with the expected reconstructor, and
    when two subclasses map to the same reconstructor type.
    """
    harness = _Harness()
    parameters = _make_reconstruct_input()

    expected_by_name = {
        'DM': Reconstructors.DM,
        'RAAR': Reconstructors.RAAR,
        'PIE': Reconstructors.PIE,
        'ePIE': Reconstructors.EPIE,
        'rPIE': Reconstructors.RPIE,
        'LSQML': Reconstructors.LSQML,
        'Autodiff': Reconstructors.AD_PTYCHO,
        'BH': Reconstructors.BH,
    }
    specs = {cls.spec.display_name: cls.spec for cls in _ALGORITHM_CLASSES}
    assert set(expected_by_name) == set(specs)

    reconstructors_seen: set[Reconstructors] = set()

    for name, expected_reconstructor in expected_by_name.items():
        options = harness.task_options(name, parameters.product)

        assert type(options) is specs[name].task_options_cls
        assert options.reconstructor_options.get_reconstructor_type() == expected_reconstructor
        assert expected_reconstructor not in reconstructors_seen
        reconstructors_seen.add(expected_reconstructor)


def test_spec_option_classes_match_the_upstream_reconstructor_map() -> None:
    """Each ``_Spec`` must name the option classes pty-chi maps to its reconstructor.

    ``algorithms.py`` hand-writes 48 option-class references and mypy cannot
    check them -- ``ptychi.*`` is in ``ignore_missing_imports``. pty-chi 2.1.0
    exports ``RECONSTRUCTOR_OPTIONS_MAP``, so the hand-written table can now be
    checked against upstream instead of drifting silently.

    The map covers only the five nested option classes; ``task_options_cls`` and
    the display name stay ptychodus's own, which is why this guards the spec
    rather than replacing it.
    """
    for cls in _ALGORITHM_CLASSES:
        spec = cls.spec
        reconstructor = spec.reconstructor_options_cls().get_reconstructor_type()
        expected = RECONSTRUCTOR_OPTIONS_MAP[reconstructor]

        assert spec.object_options_cls is expected['object_options'], spec.display_name
        assert spec.probe_options_cls is expected['probe_options'], spec.display_name
        assert spec.probe_position_options_cls is expected['probe_position_options'], (
            spec.display_name
        )
        assert spec.opr_options_cls is expected['opr_mode_weight_options'], spec.display_name
        assert spec.reconstructor_options_cls is expected['reconstructor_options'], (
            spec.display_name
        )


def test_wire_format_carries_the_options_class_name() -> None:
    """The dumped JSON must be a bare options dict stamped with its class name.

    Locks in the wire format so a future refactor cannot silently drop the stamp
    (which would let PIE/ePIE/rPIE alias each other, since their dicts are
    otherwise identical).
    """
    task_options = _Harness().task_options('LSQML', _make_reconstruct_input().product)

    options_dict = json.loads(dump_task_options(task_options))

    assert options_dict['options_class_name'] == 'LSQMLOptions'
    assert 'reconstructor_options' in options_dict
    # The old ptychodus envelope is gone; pty-chi's own stamp replaced it.
    assert 'reconstructor' not in options_dict
    assert 'options' not in options_dict


def test_wire_format_distinguishes_pie_variants() -> None:
    """PIE, ePIE and rPIE must each carry a distinct stamp.

    Their serialized field sets are identical, so the stamp is the only thing
    keeping a dumped ePIE from reloading as PIE and running a different
    algorithm. This is what the hand-rolled envelope used to guarantee.
    """
    harness = _Harness()
    product = _make_reconstruct_input().product
    stamps = set()

    for name in ('PIE', 'ePIE', 'rPIE'):
        task_options = harness.task_options(name, product)
        loaded = load_task_options(dump_task_options(task_options))

        assert type(loaded) is type(task_options)
        stamps.add(json.loads(dump_task_options(task_options))['options_class_name'])

    assert stamps == {'PIEOptions', 'EPIEOptions', 'RPIEOptions'}


def test_yaml_round_trips_every_algorithm_to_the_same_payload_as_json() -> None:
    """The options file encoding must carry exactly what the wire format carries.

    ``get_dict`` hands back live pty-chi objects -- ``StrEnum`` members throughout,
    and a tuple of them under ``probe_position_options.affine_transform_constraint``
    -- which ``yaml.safe_dump`` refuses to represent even though ``json.dumps``
    renders both. Every algorithm is covered because a pty-chi release that adds a
    field of some further unrepresentable type would otherwise fail at the end of a
    reconstruction, after the expensive part, rather than here.
    """
    product = _make_reconstruct_input().product

    for task_options in _Harness().all_task_options(product):
        text = dump_task_options_yaml(task_options)
        loaded = load_task_options_from_mapping(yaml.safe_load(text))

        assert type(loaded) is type(task_options)
        assert json.loads(dump_task_options(loaded)) == json.loads(dump_task_options(task_options))


def test_yaml_options_preserve_pty_chi_field_order() -> None:
    """A file meant to be read keeps each options block's own field order."""
    options = LSQMLOptions()
    text = dump_task_options_yaml(options)

    assert list(yaml.safe_load(text)) == list(json.loads(dump_task_options(options)))


# --- --print-options ---------------------------------------------------------------------


def _print_options(capsys: pytest.CaptureFixture[str], *argv: str) -> str:
    parser = argparse.ArgumentParser()
    add_print_options_argument(parser, library='PtyChi')

    with pytest.raises(SystemExit) as caught:
        parser.parse_args(['--print-options', *argv])

    assert caught.value.code == 0
    return capsys.readouterr().out


def test_printed_defaults_name_the_same_data_derived_fields_as_alignment() -> None:
    """The printed warning list must be the fields alignment actually writes.

    The task's description tells a reader which values are pointless to edit. That list is
    written out by hand -- a reader of the file cannot introspect anything -- so this is
    what keeps it honest against ``_PRODUCT_DERIVED_FIELDS``, which the test above proves
    is what alignment really sets.
    """
    assert set(_DATA_DERIVED_TASK_FIELDS) == {path for path, _ in _PRODUCT_DERIVED_FIELDS}


@pytest.mark.parametrize('algorithm', list(task_options_classes()))
def test_printed_defaults_round_trip_to_that_algorithm(
    capsys: pytest.CaptureFixture[str], algorithm: str
) -> None:
    """Printing then reading must give back the algorithm that was asked for.

    This is the loop the flag exists for, and it covers the ``options_class_name``
    stamp: PIE, ePIE and rPIE serialize identical field sets, so only the stamp keeps
    them apart.
    """
    printed = _print_options(capsys, algorithm)
    resolved = parse_reconstruction(
        PluginRegistry.load_plugins().reconstructor_libraries, printed, source='printed'
    )

    assert resolved.selectors() == {'library': 'PtyChi', 'algorithm': algorithm}
    assert isinstance(resolved.options, PtyChiOptions)
    assert type(resolved.options.task) is task_options_classes()[algorithm]


def test_the_printed_header_is_only_comments(capsys: pytest.CaptureFixture[str]) -> None:
    printed = _print_options(capsys, 'LSQML')
    header = printed.split('library:', 1)[0]

    assert header and all(line.startswith('#') for line in header.splitlines())


def test_printing_defaults_needs_no_other_argument() -> None:
    """The flag has to work on its own, which is the only way anyone would reach for it.

    Every driver carrying it marks its real input required, and argparse rejects a
    missing required argument before any driver code runs. An action fires during
    parsing instead; a plain flag read in ``main()`` would fail here.
    """
    parser = argparse.ArgumentParser(exit_on_error=False)
    parser.add_argument('--diffraction-file', required=True)
    add_print_options_argument(parser, library='PtyChi')

    with pytest.raises(SystemExit) as caught:
        parser.parse_args(['--print-options'])

    assert caught.value.code == 0


def test_printing_defaults_writes_to_stdout(capsys: pytest.CaptureFixture[str]) -> None:
    """Not stderr: the flag is useless if ``cmd --print-options > file`` is empty."""
    parser = argparse.ArgumentParser()
    add_print_options_argument(parser, library='PtyChi')

    with pytest.raises(SystemExit):
        parser.parse_args(['--print-options', 'DM'])

    captured = capsys.readouterr()

    assert captured.err == ''
    assert yaml.safe_load(captured.out)['options']['task']['options_class_name'] == 'DMOptions'


def test_printing_defaults_rejects_an_unknown_algorithm(
    capsys: pytest.CaptureFixture[str],
) -> None:
    parser = argparse.ArgumentParser()
    add_print_options_argument(parser, library='PtyChi')

    with pytest.raises(SystemExit) as caught:
        parser.parse_args(['--print-options', 'NotAnAlgorithm'])

    assert caught.value.code != 0
    assert 'LSQML' in capsys.readouterr().err


def test_the_default_printed_algorithm_is_the_driver_fallback(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Printing with no argument must describe the run you get with no options file."""
    libraries = PluginRegistry.load_plugins().reconstructor_libraries
    printed = parse_reconstruction(libraries, _print_options(capsys), source='printed')

    assert (
        printed.selectors()
        == default_reconstruction(
            libraries, exit_wave_propagation=ExitWavePropagation.FRAUNHOFER
        ).selectors()
    )


def test_load_task_options_rejects_a_non_object_payload() -> None:
    with pytest.raises(ValueError):
        load_task_options('[1, 2, 3]')


@pytest.mark.parametrize(
    'options_class_name',
    [
        'NotARealOptionsClass',
        # Real ``ptychi.api`` attributes that are not task options. Resolution
        # goes through the module, so the subclass test is the only thing
        # stopping any of these from being instantiated and loaded into.
        'Reconstructors',
        'ObjectOptions',
        'PtychographyTaskOptions',
    ],
)
def test_load_task_options_rejects_a_name_that_is_not_a_task_options_class(
    options_class_name: str,
) -> None:
    with pytest.raises(ValueError):
        load_task_options(json.dumps({'options_class_name': options_class_name}))


def test_load_task_options_rejects_a_missing_options_class_name() -> None:
    with pytest.raises(ValueError):
        load_task_options(json.dumps({'reconstructor_options': {}}))


def test_load_task_options_rejects_a_mismatched_nested_options_class() -> None:
    """A payload assembled from mismatched parts must not load quietly.

    Only ``strict=True`` catches this: the top-level stamp still says
    ``LSQMLOptions``, so class selection succeeds and it is the nested check
    that has to fire.
    """
    options_dict = json.loads(dump_task_options(LSQMLOptions()))
    options_dict['reconstructor_options']['options_class_name'] = 'DMReconstructorOptions'

    with pytest.raises(ValueError):
        load_task_options(json.dumps(options_dict))


# --- align_task_options_with_product ---------------------------------------
#
# Each entry names one field the helper owns, so dropping any single write
# fails a named parametrized case rather than a generic assertion. Nothing
# outside this table may set these fields; see
# ``test_common_kwargs_carry_no_product_derived_fields``.
_PRODUCT_DERIVED_FIELDS = [
    ('object_options.pixel_size_m', PIXEL_M),
    ('object_options.pixel_size_aspect_ratio', 1.0),
    ('object_options.slice_spacings_m', None),
    (
        'object_options.determine_position_origin_coords_by',
        ObjectPosOriginCoordsMethods.SPECIFIED,
    ),
    # The axis offset of the test's even probe, (y, x): see `_to_ptychi_positions_px`.
    ('object_options.position_origin_coords', [0.5, 0.5]),
    ('data_options.wavelength_m', _make_reconstruct_input().product.metadata.photon_wavelength_m),
    ('data_options.free_space_propagation_distance_m', numpy.inf),
    # True for this far-field product; a near-field one clears it.
    ('data_options.fft_shift', True),
    # Far field takes the plain FFT, and pty-chi refuses a near-field selection there.
    (
        'reconstructor_options.forward_model_options.near_field_propagator',
        NearFieldPropagators.UNSELECTED,
    ),
    ('probe_options.power_constraint.probe_power', PROBE_PHOTON_COUNT),
    # None means "inherit the object value": the test product's probe and object
    # sampling agree, and writing None is what keeps pty-chi's no-resampling
    # fast path. See test_align_reads_a_differing_probe_pixel_geometry.
    ('probe_options.pixel_size_m', None),
    ('probe_options.pixel_size_aspect_ratio', None),
]


def _assert_field_equals(options, path: str, expected) -> None:
    actual = operator.attrgetter(path)(options)

    if isinstance(expected, (list, tuple)):
        assert list(actual) == list(expected), path
    elif isinstance(expected, float):
        assert actual == pytest.approx(expected), path
    else:
        assert actual == expected, path


@pytest.fixture(scope='module')
def built_options_by_algorithm() -> list[tuple[str, object]]:
    """Options for all eight algorithms, built once.

    Module-scoped because registering eight declarations and restoring each
    one dominates this file's runtime; the parametrized test below reads these
    options without mutating settings, so one build serves every case.
    """
    harness = _Harness()
    product = _make_reconstruct_input().product
    return [(name, harness.task_options(name, product)) for name in harness.names]


@pytest.mark.parametrize(('path', 'expected'), _PRODUCT_DERIVED_FIELDS, ids=lambda v: str(v)[:48])
def test_every_product_derived_field_is_applied(
    path: str, expected, built_options_by_algorithm
) -> None:
    """Built options must agree with the product on every field the helper owns.

    Checked across all eight algorithms: only that proves each algorithm's own
    ``*ObjectOptions`` / ``*ProbeOptions`` subclass accepts the assignment,
    which the type system does not check.
    """
    for algorithm_name, options in built_options_by_algorithm:
        try:
            _assert_field_equals(options, path, expected)
        except AssertionError as exc:
            pytest.fail(f'{algorithm_name}: {exc}')


def test_align_repairs_hand_built_options() -> None:
    """Bare options built by hand must come back fully described by the product.

    This is the shape a hand-assembled options object has. Before the helper
    existed such an object ran with pty-chi's defaults: a SUPPORT position origin
    that displaced every probe position by half the object canvas, plus a
    1e-9 m wavelength and a 1.0 m object pixel.
    """
    parameters = _make_reconstruct_input()
    options = LSQMLOptions()

    aligned = align_task_options_with_product(options, parameters.product)

    for path, expected in _PRODUCT_DERIVED_FIELDS:
        _assert_field_equals(aligned, path, expected)

    aligned.check()


def test_align_does_not_mutate_its_argument() -> None:
    """The caller keeps the original so it can diff before against after."""
    parameters = _make_reconstruct_input()
    options = LSQMLOptions()
    before = dump_task_options(options)

    aligned = align_task_options_with_product(options, parameters.product)

    assert aligned is not options
    assert aligned.object_options is not options.object_options
    assert dump_task_options(options) == before
    assert dump_task_options(aligned) != before


def test_align_is_idempotent(caplog) -> None:
    """Re-aligning against the same product changes nothing and overrides nothing.

    A child process re-aligns over options its launcher already aligned; that second
    pass must emit no override warning. The regime self-consistency warning is a
    property of the product rather than of the options diff, so it would fire on both
    passes -- this fixture is far-field consistent, so neither pass emits it.
    """
    parameters = _make_reconstruct_input()
    once = align_task_options_with_product(LSQMLOptions(), parameters.product)

    with caplog.at_level(logging.WARNING, logger='ptychodus.plugins.ptychi.task'):
        twice = align_task_options_with_product(once, parameters.product)

    assert dump_task_options(twice) == dump_task_options(once)
    assert caplog.records == []


def test_align_warns_only_when_it_overrides_a_caller_value(caplog) -> None:
    """A non-default incoming value that disagrees is a warning; a default is not."""
    parameters = _make_reconstruct_input()

    options = LSQMLOptions()
    options.object_options.pixel_size_m = 5.0e-9

    with caplog.at_level(logging.WARNING, logger='ptychodus.plugins.ptychi.task'):
        aligned = align_task_options_with_product(options, parameters.product)

    assert aligned.object_options.pixel_size_m == pytest.approx(PIXEL_M)
    warnings = [record for record in caplog.records if 'pixel_size_m' in record.getMessage()]
    assert len(warnings) == 1

    # The same field left at pty-chi's default is overwritten silently.
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger='ptychodus.plugins.ptychi.task'):
        align_task_options_with_product(LSQMLOptions(), parameters.product)

    assert caplog.records == []


def test_align_preserves_a_far_field_propagation_distance() -> None:
    """A far-field product keeps pty-chi's infinite distance."""
    parameters = _make_reconstruct_input()
    options = LSQMLOptions()
    assert options.data_options.free_space_propagation_distance_m == numpy.inf

    aligned = align_task_options_with_product(options, parameters.product)

    assert aligned.data_options.free_space_propagation_distance_m == numpy.inf


def test_align_writes_the_near_field_distance_from_the_product() -> None:
    product = _with_propagation(
        _make_reconstruct_input().product, ExitWavePropagation.ANGULAR_SPECTRUM
    )

    aligned = align_task_options_with_product(LSQMLOptions(), product)

    assert aligned.data_options.free_space_propagation_distance_m == pytest.approx(
        DETECTOR_DISTANCE_M
    )


def test_align_overwrites_a_contradicting_caller_distance_and_warns(caplog) -> None:
    """An options document that hard-codes a distance disagreeing with the product
    is corrected, loudly -- the product owns the field outright."""
    parameters = _make_reconstruct_input()
    options = LSQMLOptions()
    options.data_options.free_space_propagation_distance_m = 0.5

    with caplog.at_level(logging.WARNING, logger='ptychodus.plugins.ptychi.task'):
        aligned = align_task_options_with_product(options, parameters.product)

    assert aligned.data_options.free_space_propagation_distance_m == numpy.inf
    warnings = [
        record
        for record in caplog.records
        if 'free_space_propagation_distance_m' in record.getMessage()
    ]
    assert len(warnings) == 1


def _with_propagation(product: Product, exit_wave_propagation: ExitWavePropagation) -> Product:
    return dataclasses.replace(
        product,
        metadata=dataclasses.replace(product.metadata, exit_wave_propagation=exit_wave_propagation),
    )


def test_align_writes_the_lab_frame_distance_for_the_fresnel_transform() -> None:
    """The Fresnel transform's probe keeps the focus curvature, so pty-chi propagates the
    lab-frame distance rather than the demagnified one, onto a centered plane."""
    product = _with_propagation(
        _make_cone_beam_product(-5e-3), ExitWavePropagation.FRESNEL_TRANSFORM
    )

    aligned = align_task_options_with_product(LSQMLOptions(), product)

    assert aligned.data_options.free_space_propagation_distance_m == pytest.approx(
        DETECTOR_DISTANCE_M
    )
    assert aligned.data_options.fft_shift is False
    assert aligned.reconstructor_options.forward_model_options.pad_for_shift == 0


def _make_cone_beam_product(focus_object_distance_m: float) -> Product:
    """The shared fixture declares no focusing optic; these need one.

    Near field as well: these pin the demagnified propagation distance, which is only
    written for a product that declares near-field propagation.
    """
    product = _make_reconstruct_input().product
    return dataclasses.replace(
        product,
        metadata=dataclasses.replace(
            product.metadata,
            focus_object_distance_m=focus_object_distance_m,
            exit_wave_propagation=ExitWavePropagation.ANGULAR_SPECTRUM,
        ),
    )


def test_align_demagnifies_the_near_field_distance_for_a_cone_beam() -> None:
    """pty-chi propagates in the equivalent parallel-beam geometry, so a magnifying
    geometry contributes z_d / M rather than the raw detector distance.
    """
    focus_m = 5e-3
    product = _make_cone_beam_product(focus_m)

    aligned = align_task_options_with_product(LSQMLOptions(), product)

    magnification = (DETECTOR_DISTANCE_M - focus_m) / focus_m
    assert aligned.data_options.free_space_propagation_distance_m == pytest.approx(
        DETECTOR_DISTANCE_M / magnification
    )


def test_align_clears_fft_shift_for_near_field() -> None:
    """A near-field measurement is real-space intensity; rolling it is always wrong."""
    product = _with_propagation(
        _make_reconstruct_input().product, ExitWavePropagation.ANGULAR_SPECTRUM
    )
    options = LSQMLOptions()
    assert options.data_options.fft_shift

    aligned = align_task_options_with_product(options, product)

    assert aligned.data_options.fft_shift is False


def test_align_sets_fft_shift_for_far_field() -> None:
    """ptychodus stores patterns DC-centered, so far field must roll them to the corner
    the plain FFT compares against -- not a choice a caller gets to make differently."""
    product = _make_reconstruct_input().product

    for requested in (True, False):
        options = LSQMLOptions()
        options.data_options.fft_shift = requested

        aligned = align_task_options_with_product(options, product)

        assert aligned.data_options.fft_shift is True


def test_align_raises_pad_for_shift_from_its_default_for_near_field() -> None:
    product = _with_propagation(
        _make_reconstruct_input().product, ExitWavePropagation.ANGULAR_SPECTRUM
    )
    options = LSQMLOptions()
    assert options.reconstructor_options.forward_model_options.pad_for_shift == 0

    aligned = align_task_options_with_product(options, product)

    assert aligned.reconstructor_options.forward_model_options.pad_for_shift == 50


def test_align_keeps_a_chosen_pad_for_shift() -> None:
    """It is a tunable with no formula behind it, so a caller's value is never clobbered."""
    product = _with_propagation(
        _make_reconstruct_input().product, ExitWavePropagation.ANGULAR_SPECTRUM
    )
    options = LSQMLOptions()
    options.reconstructor_options.forward_model_options.pad_for_shift = 12

    aligned = align_task_options_with_product(options, product)

    assert aligned.reconstructor_options.forward_model_options.pad_for_shift == 12


def test_align_honors_the_near_field_pad_for_shift_keyword() -> None:
    product = _with_propagation(
        _make_reconstruct_input().product, ExitWavePropagation.ANGULAR_SPECTRUM
    )

    aligned = align_task_options_with_product(LSQMLOptions(), product, near_field_pad_for_shift=80)

    assert aligned.reconstructor_options.forward_model_options.pad_for_shift == 80


def test_align_never_touches_pad_for_shift_in_far_field() -> None:
    product = _make_reconstruct_input().product

    aligned = align_task_options_with_product(LSQMLOptions(), product)

    assert aligned.reconstructor_options.forward_model_options.pad_for_shift == 0


def test_align_distinguishes_converging_from_diverging_illumination() -> None:
    """The sign of the focus coordinate is a real geometry choice, so it must reach
    the propagation distance rather than being absorbed as a magnitude.
    """
    options = LSQMLOptions()

    converging = align_task_options_with_product(options, _make_cone_beam_product(5e-3))
    diverging = align_task_options_with_product(options, _make_cone_beam_product(-5e-3))

    assert converging.data_options.free_space_propagation_distance_m != pytest.approx(
        diverging.data_options.free_space_propagation_distance_m
    )


def test_align_without_a_focusing_optic_uses_the_raw_detector_distance() -> None:
    """The parallel-beam path must be untouched by the cone-beam support."""
    aligned = align_task_options_with_product(LSQMLOptions(), _make_cone_beam_product(0.0))

    assert aligned.data_options.free_space_propagation_distance_m == pytest.approx(
        DETECTOR_DISTANCE_M
    )


def test_align_reads_a_non_square_object_pixel_aspect_ratio() -> None:
    """The shared fixture is square, so aspect ratio needs its own witness.

    A square object gives 1.0, which is also pty-chi's default -- an assertion
    on it would pass even if the helper stopped writing the field.
    """
    parameters = _make_reconstruct_input()
    obj = parameters.product.object_
    wide = Object(
        array=obj.get_array(),
        pixel_geometry=PixelGeometry(width_m=2.0 * PIXEL_M, height_m=PIXEL_M),
        center=ObjectCenter(x_m=0.0, y_m=0.0),
        layer_spacing_m=[],
    )
    product = dataclasses.replace(parameters.product, object_=wide)

    aligned = align_task_options_with_product(LSQMLOptions(), product)

    assert aligned.object_options.pixel_size_m == pytest.approx(2.0 * PIXEL_M)
    assert aligned.object_options.pixel_size_aspect_ratio == pytest.approx(2.0)


def test_align_reads_a_differing_probe_pixel_geometry() -> None:
    """A probe sampled differently from the object must say so explicitly.

    pty-chi resamples the object onto the probe grid when the two disagree, and
    it only knows to do that if the probe fields are written. The shared fixture
    has matching geometries, so this needs its own witness.
    """
    parameters = _make_reconstruct_input()
    probes = parameters.product.probes
    resampled = ProbeEnsemble(
        array=probes.get_array(),
        opr_weights=None,
        pixel_geometry=PixelGeometry(width_m=2.0 * PIXEL_M, height_m=4.0 * PIXEL_M),
    )
    product = dataclasses.replace(parameters.product, probes=resampled)

    aligned = align_task_options_with_product(LSQMLOptions(), product)

    assert aligned.probe_options.pixel_size_m == pytest.approx(2.0 * PIXEL_M)
    assert aligned.probe_options.pixel_size_aspect_ratio == pytest.approx(0.5)
    # The object keeps its own sampling; only the probe fields move.
    assert aligned.object_options.pixel_size_m == pytest.approx(PIXEL_M)
    assert aligned.object_options.pixel_size_aspect_ratio == pytest.approx(1.0)


def test_align_inherits_probe_pixel_width_when_only_the_aspect_ratio_differs() -> None:
    """pty-chi inherits each omitted probe field independently, so we write them so."""
    parameters = _make_reconstruct_input()
    probes = parameters.product.probes
    tall = ProbeEnsemble(
        array=probes.get_array(),
        opr_weights=None,
        pixel_geometry=PixelGeometry(width_m=PIXEL_M, height_m=2.0 * PIXEL_M),
    )
    product = dataclasses.replace(parameters.product, probes=tall)

    aligned = align_task_options_with_product(LSQMLOptions(), product)

    assert aligned.probe_options.pixel_size_m is None
    assert aligned.probe_options.pixel_size_aspect_ratio == pytest.approx(0.5)


def test_align_tolerates_a_probe_without_pixel_geometry() -> None:
    """A probe that cannot report its sampling must not make alignment raise.

    ``ProbeEnsemble.get_pixel_geometry`` raises when unset, and such a product
    reconstructed fine before the probe fields existed; it must still align.
    """
    parameters = _make_reconstruct_input()
    probes = parameters.product.probes
    ungeometried = ProbeEnsemble(
        array=probes.get_array(),
        opr_weights=None,
        pixel_geometry=None,
    )
    product = dataclasses.replace(parameters.product, probes=ungeometried)

    aligned = align_task_options_with_product(LSQMLOptions(), product)

    assert aligned.probe_options.pixel_size_m is None
    assert aligned.probe_options.pixel_size_aspect_ratio is None


def test_slice_spacings_from_an_ndarray_product_are_lists() -> None:
    """A multislice product read back from HDF5 carries an ndarray, not a list."""
    parameters = _make_reconstruct_input()
    rng = numpy.random.default_rng(1)
    multislice = Object(
        array=(
            rng.standard_normal((2, OBJ_HEIGHT_PX, OBJ_WIDTH_PX))
            + 1j * rng.standard_normal((2, OBJ_HEIGHT_PX, OBJ_WIDTH_PX))
        ).astype(numpy.complex128),
        pixel_geometry=PixelGeometry(width_m=PIXEL_M, height_m=PIXEL_M),
        center=ObjectCenter(x_m=0.0, y_m=0.0),
        # An ndarray on purpose: converting it to a list is what is under test.
        layer_spacing_m=numpy.array([3.0e-8]),  # type: ignore[arg-type]
    )
    product = dataclasses.replace(parameters.product, object_=multislice)

    aligned = align_task_options_with_product(LSQMLOptions(), product)

    assert isinstance(aligned.object_options.slice_spacings_m, list)
    assert aligned.object_options.slice_spacings_m == pytest.approx([3.0e-8])


def test_the_settings_write_nothing_the_product_owns() -> None:
    """Alignment must be the only writer of every field it owns.

    A second writer would make the helper's override warning fire on every
    reconstruction. Checked against a pristine options object rather than
    against a list of expected values: whatever pty-chi declares as the
    starting point is what an unwritten field still holds.
    """
    harness = _Harness()
    specs = {cls.spec.display_name: cls.spec for cls in _ALGORITHM_CLASSES}

    for name in harness.names:
        declared = harness.declared_task_options(name)
        pristine = specs[name].task_options_cls()

        for path, _expected in _PRODUCT_DERIVED_FIELDS:
            read = operator.attrgetter(path)
            assert read(declared) == read(pristine), f'{name}/{path}'

    assert not math.isfinite(PtychographyDataOptions().free_space_propagation_distance_m)


# ---------------------------------------------------------------------------
# Slice-spacing recovery
# ---------------------------------------------------------------------------


class _StubSliceSpacings:
    def __init__(self, values_m: list[float]) -> None:
        self.data = torch.tensor(values_m)


class _StubTaskObject:
    def __init__(self, values_m: list[float]) -> None:
        self.slice_spacings = _StubSliceSpacings(values_m)


class _StubTask:
    def __init__(self, task_object: object) -> None:
        self.object = task_object


def _make_layered_object(num_layers: int, spacing_m: float) -> Object:
    return Object(
        array=numpy.ones((num_layers, 4, 4), dtype=complex),
        pixel_geometry=PixelGeometry(width_m=1.0e-9, height_m=1.0e-9),
        center=ObjectCenter(x_m=0.0, y_m=0.0),
        layer_spacing_m=[spacing_m] * (num_layers - 1),
    )


def test_recover_layer_spacing_prefers_the_optimized_values() -> None:
    """pty-chi can optimize slice spacings, so the output must carry what it ended with."""
    object_in = _make_layered_object(3, 1.0e-6)
    task = _StubTask(_StubTaskObject([2.0e-6, 3.0e-6]))

    recovered = _recover_layer_spacing_m(task, object_in)

    numpy.testing.assert_allclose(recovered, [2.0e-6, 3.0e-6], atol=1.0e-15)


def test_recover_layer_spacing_falls_back_when_the_attribute_is_missing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The access path is pty-chi private structure, so a version that moves it must
    degrade to the input spacing rather than crash the reconstruction."""
    object_in = _make_layered_object(3, 1.0e-6)

    with caplog.at_level(logging.WARNING):
        recovered = _recover_layer_spacing_m(_StubTask(object()), object_in)

    numpy.testing.assert_allclose(recovered, [1.0e-6, 1.0e-6], atol=1.0e-15)
    assert 'Could not read slice spacings back' in caplog.text


def test_recover_layer_spacing_falls_back_on_a_length_mismatch(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A wrong-length spacing would make the Object constructor raise, turning a cosmetic
    loss into a crash."""
    object_in = _make_layered_object(3, 1.0e-6)
    task = _StubTask(_StubTaskObject([2.0e-6, 3.0e-6, 4.0e-6]))

    with caplog.at_level(logging.WARNING):
        recovered = _recover_layer_spacing_m(task, object_in)

    numpy.testing.assert_allclose(recovered, [1.0e-6, 1.0e-6], atol=1.0e-15)
    assert 'slice spacing(s) for a 3-layer object' in caplog.text


def test_recover_layer_spacing_single_layer_needs_no_readback() -> None:
    """A single-layer object has no gaps, and pty-chi stores a placeholder there."""
    object_in = _make_layered_object(1, 0.0)

    assert _recover_layer_spacing_m(_StubTask(_StubTaskObject([0.0])), object_in) == []


# ---------------------------------------------------------------------------
# Reconstruction inputs
# ---------------------------------------------------------------------------

_INPUT_PHOTONS = 1.0e6
# A genuinely near-field sampling. The far-field constants above put the angular
# spectrum's sampling number nine orders below one, which the propagation check refuses.
_NEAR_FIELD_PIXEL_M = 1.0e-6
_NEAR_FIELD_DISTANCE_M = 1.0e-3


def _reconstruct_input(
    *,
    exit_wave_propagation: ExitWavePropagation = ExitWavePropagation.FRAUNHOFER,
    pixel_m: float = PIXEL_M,
    distance_m: float = DETECTOR_DISTANCE_M,
) -> ReconstructInput:
    """A product whose patterns total what its probe and object put on the detector.

    The probe carries `_INPUT_PHOTONS` photons, the object is uniform and transparent,
    and every pattern totals those photons, which is what a photon-conserving forward
    model records.
    """
    probe_array = numpy.ones((1, 1, PROBE_HEIGHT_PX, PROBE_WIDTH_PX), dtype=numpy.complex128)
    probe_array *= numpy.sqrt(_INPUT_PHOTONS / numpy.sum(numpy.abs(probe_array) ** 2))

    # Half a pixel before the origin, so the positions at the origin put the even
    # probe's axis, pixel N // 2, exactly on an object pixel and the patterns below need
    # no subpixel shift to match.
    obj = Object(
        array=numpy.ones((1, OBJ_HEIGHT_PX, OBJ_WIDTH_PX), dtype=complex),
        pixel_geometry=PixelGeometry(width_m=pixel_m, height_m=pixel_m),
        center=ObjectCenter(x_m=-0.5 * pixel_m, y_m=-0.5 * pixel_m),
        layer_spacing_m=[],
    )
    probes = ProbeEnsemble(
        array=probe_array,
        opr_weights=None,
        pixel_geometry=PixelGeometry(width_m=pixel_m, height_m=pixel_m),
    )
    positions = ProbePositionSequence(
        [ProbePosition(index=i, x_m=0.0, y_m=0.0) for i in range(NUM_PATTERNS)]
    )
    product = Product(
        metadata=ProductMetadata(
            name='matched',
            comments='',
            detector_distance_m=distance_m,
            photon_energy_eV=PHOTON_ENERGY_EV,
            probe_photon_count=_INPUT_PHOTONS,
            exposure_time_s=1.0,
            mass_attenuation_m2_per_kg=0.0,
            tomography_angle_deg=0.0,
            exit_wave_propagation=exit_wave_propagation,
        ),
        probe_positions=positions,
        probes=probes,
        object_=obj,
        losses=[],
    )
    patterns = numpy.full(
        (NUM_PATTERNS, PROBE_HEIGHT_PX, PROBE_WIDTH_PX),
        _INPUT_PHOTONS / (PROBE_HEIGHT_PX * PROBE_WIDTH_PX),
        dtype=numpy.float64,
    )
    return ReconstructInput(
        diffraction_patterns=patterns,
        bad_pixels=numpy.zeros((PROBE_HEIGHT_PX, PROBE_WIDTH_PX), dtype=numpy.bool_),
        product=product,
    )


def _aligned_for(parameters: ReconstructInput) -> PtychographyTaskOptions:
    return align_task_options_with_product(LSQMLOptions(), parameters.product)


_NEAR_FIELD_INPUT = partial(
    _reconstruct_input,
    exit_wave_propagation=ExitWavePropagation.ANGULAR_SPECTRUM,
    pixel_m=_NEAR_FIELD_PIXEL_M,
    distance_m=_NEAR_FIELD_DISTANCE_M,
)


@pytest.mark.parametrize(
    'make_input',
    [
        pytest.param(_reconstruct_input, id='far-field'),
        pytest.param(_NEAR_FIELD_INPUT, id='near-field-angular-spectrum'),
        pytest.param(
            partial(
                _reconstruct_input, exit_wave_propagation=ExitWavePropagation.FRESNEL_TRANSFORM
            ),
            id='fresnel-transform',
        ),
    ],
)
def test_fft_shift_is_set_exactly_when_no_near_field_propagator_is(
    make_input: Callable[[], ReconstructInput],
) -> None:
    """pty-chi rolls the patterns on `fft_shift`, but leaves setting it to the caller.

    Only far field compares against the plain FFT, whose DC component sits at a corner,
    and only far field leaves the near-field propagator unselected.
    """
    aligned = _aligned_for(make_input())
    near_field_propagator = (
        aligned.reconstructor_options.forward_model_options.near_field_propagator
    )

    assert aligned.data_options.fft_shift == (
        near_field_propagator is NearFieldPropagators.UNSELECTED
    )


@pytest.mark.parametrize(
    'make_input',
    [
        pytest.param(_reconstruct_input, id='far-field'),
        pytest.param(_NEAR_FIELD_INPUT, id='near-field-angular-spectrum'),
    ],
)
# pty-chi builds its ROI bounding box from the position tensor, which carries a gradient
# whether or not positions are optimized; nothing ptychodus passes changes that.
@pytest.mark.filterwarnings(
    'ignore:Converting a tensor with requires_grad=True to a scalar:UserWarning'
)
def test_ptychi_predicts_the_photons_a_matched_probe_carries(
    make_input: Callable[[], ReconstructInput],
) -> None:
    """The probe crosses unscaled, which is right only while pty-chi's forward model puts
    `sum|P|^2` photons on the detector.

    LSQML's first epoch measures exactly that: it updates nothing but the probe's scale,
    by the ratio of measured to predicted counts. A probe matched to its patterns must
    therefore come back carrying the photons it went in with; a units mismatch at the
    boundary shows as a factor, such as the pixel count.
    """
    from ptychi.api.enums import Devices

    parameters = make_input()
    options = _aligned_for(parameters)
    options.reconstructor_options.num_epochs = 1
    # pty-chi leaves torch's default device wherever the task put it.
    options.reconstructor_options.default_device = Devices.CPU
    # It moves the object's mean transmission onto the probe, a separate convention;
    # over positions that span no area it also divides by zero.
    options.object_options.remove_object_probe_ambiguity.enabled = False
    assert isinstance(options.reconstructor_options, LSQMLReconstructorOptions)
    assert options.reconstructor_options.rescale_probe_intensity_in_first_epoch

    product = next(reconstruct_with_ptychi(parameters, options, 1)).product

    # Single precision: pty-chi propagates in complex64 unless told not to.
    assert numpy.sum(numpy.abs(product.probes.get_array()) ** 2) == pytest.approx(
        _INPUT_PHOTONS, rel=1e-5
    )


# --- device -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('requested', 'visible', 'resolved'),
    [('gpu', True, 'gpu'), ('gpu', False, 'cpu'), ('cpu', True, 'cpu'), ('cpu', False, 'cpu')],
)
def test_the_device_falls_back_but_is_never_promoted(
    monkeypatch: pytest.MonkeyPatch, requested: str, visible: bool, resolved: str
) -> None:
    """An explicit CPU stays the CPU; a GPU falls back only when none is visible."""
    import torch
    from ptychi.api.enums import Devices

    from ptychodus.plugins.ptychi.algorithms import _resolve_default_device

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: visible)
    monkeypatch.setattr(torch, 'xpu', None, raising=False)
    options = LSQMLOptions()
    options.reconstructor_options.default_device = Devices(requested)

    _resolve_default_device(options)

    assert options.reconstructor_options.default_device == Devices(resolved)


# ---------------------------------------------------------------------------
# verify_exit_wave_propagation
# ---------------------------------------------------------------------------

_DETECTOR_PITCH_M = 1.0e-6


def _propagation_input(
    exit_wave_propagation: ExitWavePropagation,
    *,
    angular_spectrum_sampling_number: float,
    magnification: float = 1.0,
    with_detector_pitch: bool = True,
) -> ReconstructInput:
    """A matched product on the 8 px probe grid, its object pitch derived from the
    declaration, at a given angular-spectrum sampling number ``N p^2 / (lambda z_d M)``.

    The Fresnel transform's sampling number is ``M`` times that, so a cone beam separates
    the two.
    """
    wavelength_m = energy_eV_to_wavelength_m(PHOTON_ENERGY_EV)
    detector_distance_m = (
        PROBE_WIDTH_PX
        * _DETECTOR_PITCH_M**2
        / (wavelength_m * magnification * angular_spectrum_sampling_number)
    )
    detector_pixel_geometry = PixelGeometry(width_m=_DETECTOR_PITCH_M, height_m=_DETECTOR_PITCH_M)
    object_pixel_geometry = compute_object_plane_pixel_geometry(
        detector_pixel_geometry,
        ImageExtent(width_px=PROBE_WIDTH_PX, height_px=PROBE_HEIGHT_PX),
        exit_wave_propagation=exit_wave_propagation,
        wavelength_m=wavelength_m,
        detector_distance_m=detector_distance_m,
        magnification=magnification,
    )
    parameters = _reconstruct_input(
        exit_wave_propagation=exit_wave_propagation,
        pixel_m=object_pixel_geometry.width_m,
        distance_m=detector_distance_m,
    )
    # A focus upstream of the object gives M = (|z_f| + z_d) / |z_f|.
    focus_object_distance_m = (
        0.0 if magnification == 1.0 else -detector_distance_m / (magnification - 1.0)
    )
    product = dataclasses.replace(
        parameters.product,
        metadata=dataclasses.replace(
            parameters.product.metadata, focus_object_distance_m=focus_object_distance_m
        ),
    )
    assert product.metadata.magnification == pytest.approx(magnification)
    return dataclasses.replace(
        parameters,
        product=product,
        detector_pixel_geometry=detector_pixel_geometry if with_detector_pitch else None,
    )


def _verify(parameters: ReconstructInput) -> PtychographyTaskOptions:
    aligned = _aligned_for(parameters)
    verify_exit_wave_propagation(aligned, parameters)
    return aligned


@pytest.mark.parametrize(
    ('exit_wave_propagation', 'near_field_propagator'),
    [
        (ExitWavePropagation.ANGULAR_SPECTRUM, NearFieldPropagators.ANGULAR_SPECTRUM),
        (ExitWavePropagation.FRESNEL_TRANSFORM, NearFieldPropagators.FRESNEL_TRANSFORM),
    ],
)
def test_a_sampled_declaration_is_what_ptychi_runs(
    exit_wave_propagation: ExitWavePropagation, near_field_propagator: NearFieldPropagators
) -> None:
    parameters = _propagation_input(exit_wave_propagation, angular_spectrum_sampling_number=4.0)

    aligned = _verify(parameters)

    assert aligned.reconstructor_options.forward_model_options.near_field_propagator is (
        near_field_propagator
    )


def test_an_undersampled_angular_spectrum_is_refused_with_its_remedies() -> None:
    """Below S = 1 the angular spectrum aliases the detector plane, so the run would
    reconstruct against a forward model that cannot produce the patterns."""
    parameters = _propagation_input(
        ExitWavePropagation.ANGULAR_SPECTRUM, angular_spectrum_sampling_number=0.64
    )

    with pytest.raises(ValueError, match='undersampled') as excinfo:
        _verify(parameters)

    message = str(excinfo.value)
    assert '0.64' in message
    assert 'bin the patterns by at least 2' in message
    assert '13 x 13 pixels' in message
    assert 'Fresnel-transform' not in message


def test_an_undersampled_fresnel_transform_is_refused() -> None:
    """At M = 1 the Fresnel transform's sampling number equals the angular spectrum's."""
    parameters = _propagation_input(
        ExitWavePropagation.FRESNEL_TRANSFORM, angular_spectrum_sampling_number=0.64
    )

    with pytest.raises(ValueError, match='undersampled') as excinfo:
        _verify(parameters)

    assert 'Fresnel-transform' not in str(excinfo.value)


def test_a_cone_beam_too_coarse_for_the_angular_spectrum_suggests_the_fresnel_transform() -> None:
    """At M = 1e4 the Fresnel transform's sampling number is 1e4 times larger."""
    angular_spectrum = _propagation_input(
        ExitWavePropagation.ANGULAR_SPECTRUM,
        angular_spectrum_sampling_number=0.5,
        magnification=1.0e4,
    )

    with pytest.raises(ValueError, match='declare Fresnel-transform propagation'):
        _verify(angular_spectrum)

    fresnel = _propagation_input(
        ExitWavePropagation.FRESNEL_TRANSFORM,
        angular_spectrum_sampling_number=0.5,
        magnification=1.0e4,
    )
    aligned = _verify(fresnel)
    assert aligned.reconstructor_options.forward_model_options.near_field_propagator is (
        NearFieldPropagators.FRESNEL_TRANSFORM
    )


def _with_object_pitch_of(
    parameters: ReconstructInput, exit_wave_propagation: ExitWavePropagation
) -> ReconstructInput:
    """The same product redeclared, its arrays left on the other propagation's pitch."""
    return dataclasses.replace(
        parameters, product=_with_propagation(parameters.product, exit_wave_propagation)
    )


def test_an_object_pitch_from_another_propagation_is_refused_given_the_detector_pitch() -> None:
    parameters = _with_object_pitch_of(
        _propagation_input(
            ExitWavePropagation.FRESNEL_TRANSFORM, angular_spectrum_sampling_number=4.0
        ),
        ExitWavePropagation.ANGULAR_SPECTRUM,
    )

    with pytest.raises(ValueError, match='implies a detector pitch'):
        _verify(parameters)


def test_without_a_detector_pitch_a_mismatched_object_pitch_fails_the_sampling_check() -> None:
    """Redeclared, the stored pitch reads as sampling number 1 / S, which cannot pass."""
    parameters = _with_object_pitch_of(
        _propagation_input(
            ExitWavePropagation.FRESNEL_TRANSFORM,
            angular_spectrum_sampling_number=4.0,
            with_detector_pitch=False,
        ),
        ExitWavePropagation.ANGULAR_SPECTRUM,
    )

    with pytest.raises(ValueError, match='undersampled'):
        _verify(parameters)


def test_a_fraunhofer_pitch_mismatch_only_warns(caplog) -> None:
    parameters = dataclasses.replace(
        _reconstruct_input(),
        detector_pixel_geometry=PixelGeometry(width_m=1.0, height_m=1.0),
    )

    with caplog.at_level(logging.WARNING, logger='ptychodus.plugins.ptychi.task'):
        _verify(parameters)

    assert 'implies a detector pitch' in caplog.text


def test_reconstruct_refuses_an_undersampled_declaration_before_running() -> None:
    parameters = _propagation_input(
        ExitWavePropagation.ANGULAR_SPECTRUM, angular_spectrum_sampling_number=0.64
    )

    with pytest.raises(ValueError, match='undersampled'):
        next(reconstruct_with_ptychi(parameters, _aligned_for(parameters), 1))


# --- simulated_intensity_binning_factor -------------------------------------


def _binned_options(binning_factor: int) -> LSQMLOptions:
    options = LSQMLOptions()
    options.reconstructor_options.forward_model_options.simulated_intensity_binning_factor = (
        binning_factor
    )
    return options


def _binned_propagation_input(
    exit_wave_propagation: ExitWavePropagation,
    *,
    angular_spectrum_sampling_number: float,
    binning_factor: int = 2,
) -> ReconstructInput:
    """A matched product on the wave grid of *binning_factor*, its patterns on the 8 px
    detector, at a binned angular-spectrum sampling number ``N p^2 / (lambda z_d U)``."""
    wavelength_m = energy_eV_to_wavelength_m(PHOTON_ENERGY_EV)
    detector_distance_m = (
        PROBE_WIDTH_PX
        * _DETECTOR_PITCH_M**2
        / (wavelength_m * binning_factor * angular_spectrum_sampling_number)
    )
    detector_pixel_geometry = PixelGeometry(width_m=_DETECTOR_PITCH_M, height_m=_DETECTOR_PITCH_M)
    object_pixel_geometry = compute_object_plane_pixel_geometry(
        detector_pixel_geometry,
        ImageExtent(width_px=PROBE_WIDTH_PX, height_px=PROBE_HEIGHT_PX),
        exit_wave_propagation=exit_wave_propagation,
        wavelength_m=wavelength_m,
        detector_distance_m=detector_distance_m,
        magnification=1.0,
        binning_factor=binning_factor,
    )
    parameters = _reconstruct_input(
        exit_wave_propagation=exit_wave_propagation,
        pixel_m=object_pixel_geometry.width_m,
        distance_m=detector_distance_m,
    )
    probes = ProbeEnsemble(
        array=numpy.ones(
            (1, 1, binning_factor * PROBE_HEIGHT_PX, binning_factor * PROBE_WIDTH_PX),
            dtype=complex,
        ),
        opr_weights=None,
        pixel_geometry=object_pixel_geometry,
    )
    return dataclasses.replace(
        parameters,
        product=dataclasses.replace(parameters.product, probes=probes),
        detector_pixel_geometry=detector_pixel_geometry,
    )


def _verify_binned(parameters: ReconstructInput, binning_factor: int = 2) -> None:
    aligned = align_task_options_with_product(_binned_options(binning_factor), parameters.product)
    verify_exit_wave_propagation(aligned, parameters)


def test_alignment_keeps_the_callers_binning_factor() -> None:
    aligned = align_task_options_with_product(_binned_options(2), _make_reconstruct_input().product)

    assert (
        aligned.reconstructor_options.forward_model_options.simulated_intensity_binning_factor == 2
    )


@pytest.mark.parametrize(
    'exit_wave_propagation',
    [ExitWavePropagation.ANGULAR_SPECTRUM, ExitWavePropagation.FRESNEL_TRANSFORM],
)
def test_a_product_built_for_the_binning_factor_passes(
    exit_wave_propagation: ExitWavePropagation,
) -> None:
    """Does not raise; the refusal below proves the same check can."""
    _verify_binned(
        _binned_propagation_input(exit_wave_propagation, angular_spectrum_sampling_number=4.0)
    )


def test_a_probe_on_the_pattern_grid_is_refused_when_binning() -> None:
    parameters = _propagation_input(
        ExitWavePropagation.ANGULAR_SPECTRUM, angular_spectrum_sampling_number=4.0
    )

    with pytest.raises(ValueError, match='must be 2 times the 8x8 px patterns, 16x16 px'):
        _verify_binned(parameters)


def test_an_undersampled_binned_grid_names_its_crop_in_detector_pixels() -> None:
    """The minimum wave grid is 26 px, which the patterns would need cropped to 13."""
    parameters = _binned_propagation_input(
        ExitWavePropagation.ANGULAR_SPECTRUM, angular_spectrum_sampling_number=0.64
    )

    with pytest.raises(ValueError, match='undersampled') as excinfo:
        _verify_binned(parameters)

    assert '13 x 13 pixels' in str(excinfo.value)


def _binning_task_options(binning_factor: int, distance_m: float) -> LSQMLOptions:
    options = _binned_options(binning_factor)
    options.data_options.free_space_propagation_distance_m = distance_m

    if math.isfinite(distance_m):
        options.reconstructor_options.forward_model_options.near_field_propagator = (
            NearFieldPropagators.FRESNEL_TRANSFORM
        )

    return options


def _is_reflection_symmetric(binned: numpy.ndarray) -> bool:
    """Whether ``binned[i] == binned[-i]`` on both axes, which for an even extent is also
    symmetry about the centre pixel ``N // 2``, to pty-chi's single precision."""
    reflected = numpy.roll(numpy.flip(binned, axis=(-2, -1)), 1, axis=(-2, -1))
    return bool(numpy.allclose(binned, reflected, rtol=0.0, atol=1.0e-5 * binned.max()))


@pytest.mark.parametrize('binning_factor', [2, 3])
@pytest.mark.parametrize(
    'distance_m',
    [
        pytest.param(math.inf, id='fraunhofer'),
        pytest.param(1.0, id='fresnel-transform'),
        pytest.param(-1.0, id='fresnel-transform-negative-distance'),
    ],
)
def test_the_binning_phase_ramp_centres_ptychis_binned_detector(
    binning_factor: int, distance_m: float
) -> None:
    """A probe symmetric about its beam axis must bin symmetrically about the detector pixel
    on that axis, as a detector does; pty-chi's blocks open at that pixel instead."""
    from ptychi.image_proc import sum_bin_2d
    from ptychi.propagate import (
        FourierPropagator,
        FresnelTransformPropagator,
        WavefieldPropagatorParameters,
    )

    from ptychodus.plugins.ptychi.task import _get_binning_phase_ramp

    wave_px = binning_factor * PROBE_WIDTH_PX
    options = _binning_task_options(binning_factor, distance_m)
    propagator = (
        FourierPropagator()
        if math.isinf(distance_m)
        else FresnelTransformPropagator(
            WavefieldPropagatorParameters.create_simple(
                wavelength_m=1.0e-10,
                width_px=wave_px,
                height_px=wave_px,
                pixel_width_m=1.0e-8,
                pixel_height_m=1.0e-8,
                propagation_distance_m=distance_m,
            )
        )
    )
    coord = numpy.arange(wave_px) - wave_px // 2
    probe = numpy.exp(-(coord[:, None] ** 2 + coord[None, :] ** 2) / 8.0).astype(complex)
    ramp = _get_binning_phase_ramp(options, wave_px, wave_px)
    assert ramp is not None

    def binned_intensity(wavefield: numpy.ndarray) -> numpy.ndarray:
        out = propagator.propagate_forward(torch.from_numpy(wavefield))
        return sum_bin_2d(torch.abs(out) ** 2, binning_factor).numpy()

    assert _is_reflection_symmetric(binned_intensity(probe * ramp))
    assert not _is_reflection_symmetric(binned_intensity(probe))


def test_no_binning_needs_no_compensation() -> None:
    from ptychodus.plugins.ptychi.task import (
        _get_binning_phase_ramp,
        _get_binning_position_offset_px,
    )

    for distance_m in (math.inf, 1.0):
        options = _binning_task_options(1, distance_m)
        assert _get_binning_phase_ramp(options, 16, 16) is None
        assert _get_binning_position_offset_px(options) == 0.0


def test_the_angular_spectrum_offsets_positions_rather_than_the_probe() -> None:
    from ptychodus.plugins.ptychi.task import (
        _from_ptychi_positions_px,
        _get_binning_phase_ramp,
        _get_binning_position_offset_px,
        _to_ptychi_positions_px,
    )

    options = _binned_options(3)
    options.data_options.free_space_propagation_distance_m = 1.0
    options.reconstructor_options.forward_model_options.near_field_propagator = (
        NearFieldPropagators.ANGULAR_SPECTRUM
    )
    probes = _make_reconstruct_input().product.probes
    x_px, y_px = numpy.array([3.25, 7.5]), numpy.array([-1.0, 4.75])

    offset_px = _get_binning_position_offset_px(options)
    round_trip = _from_ptychi_positions_px(
        *_to_ptychi_positions_px(x_px, y_px, probes, binning_offset_px=offset_px),
        probes,
        binning_offset_px=offset_px,
    )

    assert offset_px == 1.0
    assert _get_binning_phase_ramp(options, 24, 24) is None
    numpy.testing.assert_allclose(round_trip, (x_px, y_px), rtol=0.0, atol=1.0e-12)
