"""Regression tests for the object conditioning pipeline (extra padding -> layers).

Two invariants carry the weight here.

First, the two operations sit on opposite sides of a split. generate_layers is
conditioning: it applies to generated and file-loaded objects alike, guarded so
it never destroys layers the input already has, because it truncates when asked
for fewer than it is given. pad_object is generation-only: it is strictly
additive and leaves no trace in the array, so there is no way to detect an
already-padded object and skip it. Applying it to a file-loaded object would grow
that object on every load/reconstruct/save/load round trip, unbounded -- and the
padding defaults to 1, so it would happen to users who never touched the setting.

Second, FromMemoryObjectBuilder must never condition. It holds an object that is
already conditioned -- a reconstruction, which ProcessingTaskMonitor
re-assigns to its product item on every reconstructor iteration, and
products loaded from HDF5/NPZ. Padding there would grow the array once per
iteration, and generate_layers would collapse a converged multislice result back
to whatever the item's layer spacing happens to say.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import cache
from pathlib import Path
from unittest.mock import MagicMock

import numpy
import numpy.testing
import pytest

from ptychodus.api.accumulate import DiffractionMoments, compute_diffraction_moments
from ptychodus.api.assemble import AssembledDiffractionData
from ptychodus.api.geometry import GeometryNotDefinedError, PixelGeometry
from ptychodus.api.object import (
    Object,
    ObjectCenter,
    ObjectFileReader,
    ObjectGeometry,
    ObjectGeometryProvider,
)
from ptychodus.api.plugins import PluginCatalog, PluginRegistry
from ptychodus.api.probe_positions import ProbePosition
from ptychodus.api.propagate import ExitWavePropagation
from ptychodus.api.simulate.object import ObjectGenerator
from ptychodus.model.settings import SettingsRegistry
from ptychodus.model.product.object.builder import (
    FromFileObjectBuilder,
    FromMemoryObjectBuilder,
    ObjectBuilder,
)
from ptychodus.model.product.object.builder_factory import ObjectBuilderFactory
from ptychodus.model.product.object.item import ObjectRepositoryItem
from ptychodus.model.product.object.settings import ObjectSettings

EXTENT_PX = 8
PIXEL_SIZE_M = 1.0e-6
LAYER_SPACING_M = 1.0e-6


def _make_settings() -> ObjectSettings:
    return ObjectSettings(SettingsRegistry())


def _make_rng() -> numpy.random.Generator:
    return numpy.random.default_rng(42)


@cache
def _object_generators() -> PluginCatalog[ObjectGenerator]:
    return PluginRegistry.load_plugins().object_generators


def _make_builder(
    name: str, settings: ObjectSettings, *, has_diffraction_data: bool = False
) -> ObjectBuilder:
    """The builder the factory makes for *name*, drawing from a freshly seeded rng."""
    factory = ObjectBuilderFactory(
        _make_rng(), settings, _object_generators(), MagicMock(), MagicMock()
    )
    return factory.create(name, has_diffraction_data=has_diffraction_data)


class _StubObjectGeometryProvider(ObjectGeometryProvider):
    def __init__(
        self,
        photon_wavelength_m: float = 1.0e-10,
        mean_amplitude_transmission: float = 1.0,
        assembled_data: AssembledDiffractionData | None = None,
        probe_positions: Sequence[ProbePosition] = (),
    ) -> None:
        self._photon_wavelength_m = photon_wavelength_m
        self._mean_amplitude_transmission = mean_amplitude_transmission
        self._assembled_data = assembled_data
        self._probe_positions = probe_positions

    def get_assembled_data(self) -> AssembledDiffractionData | None:
        return self._assembled_data

    def get_diffraction_moments(self) -> DiffractionMoments | None:
        data = self._assembled_data

        if data is None:
            return None

        return compute_diffraction_moments(
            data.get_indexes(),
            data.get_patterns(),
            bad_pixels=data.get_bad_pixels(),
            background=data.get_background(),
            flat_field=data.get_flat_field(),
        )

    @property
    def photon_wavelength_m(self) -> float:
        return self._photon_wavelength_m

    @property
    def mean_amplitude_transmission(self) -> float:
        return self._mean_amplitude_transmission

    @property
    def exit_wave_propagation_distance_m(self) -> float:
        return 1.0

    @property
    def exit_wave_propagation(self) -> ExitWavePropagation:
        return ExitWavePropagation.FRAUNHOFER

    def get_probe_positions(self) -> Sequence[ProbePosition]:
        return self._probe_positions

    def get_object_geometry(self) -> ObjectGeometry:
        return ObjectGeometry(
            width_px=EXTENT_PX,
            height_px=EXTENT_PX,
            pixel_width_m=PIXEL_SIZE_M,
            pixel_height_m=PIXEL_SIZE_M,
            center_x_m=0.0,
            center_y_m=0.0,
        )


def _make_object(num_layers: int) -> Object:
    """A deterministic, non-degenerate object with the requested layer count."""
    rng = numpy.random.default_rng(7)
    shape = (num_layers, EXTENT_PX, EXTENT_PX)
    # Keep the amplitude away from zero so the phase unwrapping in
    # generate_layers is well conditioned.
    array = (1.0 + 0.1 * rng.normal(size=shape)) * numpy.exp(1j * 0.1 * rng.normal(size=shape))
    return Object(
        array=array.astype(complex),
        pixel_geometry=PixelGeometry(width_m=PIXEL_SIZE_M, height_m=PIXEL_SIZE_M),
        center=ObjectCenter(x_m=0.0, y_m=0.0),
        layer_spacing_m=[LAYER_SPACING_M] * (num_layers - 1),
    )


class _UnboundObjectGeometryProvider(_StubObjectGeometryProvider):
    """No diffraction data bound, as for a product opened without its patterns."""

    def get_object_geometry(self) -> ObjectGeometry:
        raise GeometryNotDefinedError('No diffraction dataset is bound.')


class _StubObjectFileReader(ObjectFileReader):
    def __init__(self, object_: Object) -> None:
        self._object = object_

    def get_file_description(self) -> str:
        return 'Stub Object Files'

    def get_file_extensions(self) -> set[str]:
        return {'.npy'}

    def read(self, file_path: Path) -> Object:
        return self._object


def _make_from_file_builder(settings: ObjectSettings, object_: Object) -> FromFileObjectBuilder:
    return FromFileObjectBuilder(settings, _StubObjectFileReader(object_))


def test_generator_pads_canvas() -> None:
    """The padding moved from the shared pipeline into _build_raw; the generative
    path must still honor it."""
    settings = _make_settings()
    builder = _make_builder('random', settings)
    builder.extra_padding_x.set_value(3)
    builder.extra_padding_y.set_value(2)

    object_ = builder.build(_StubObjectGeometryProvider(), [])

    assert object_.width_px == EXTENT_PX + 6
    assert object_.height_px == EXTENT_PX + 4


def test_generator_generates_layers() -> None:
    settings = _make_settings()
    builder = _make_builder('random', settings)

    object_ = builder.build(_StubObjectGeometryProvider(), [LAYER_SPACING_M] * 2)

    assert object_.num_layers == 3
    assert list(object_.layer_spacing_m) == [LAYER_SPACING_M] * 2


def test_from_file_builder_generates_layers() -> None:
    """FromFileObjectBuilder.build() used to return the reader's output verbatim,
    so the layer spacing was silently ignored for every file-loaded object."""
    settings = _make_settings()
    builder = _make_from_file_builder(settings, _make_object(1))

    object_ = builder.build(_StubObjectGeometryProvider(), [LAYER_SPACING_M] * 2)

    assert object_.num_layers == 3
    assert list(object_.layer_spacing_m) == [LAYER_SPACING_M] * 2


def test_from_file_builder_keeps_existing_layers(caplog: pytest.LogCaptureFixture) -> None:
    """An empty spacing is the unset default, not a request for one layer, so it must not
    collapse a converged four-layer warm start. Reslicing itself is non-destructive now;
    this guards the ambiguity in the setting, not the arithmetic."""
    settings = _make_settings()
    from_file = _make_object(4)
    builder = _make_from_file_builder(settings, from_file)

    with caplog.at_level('INFO'):
        object_ = builder.build(_StubObjectGeometryProvider(), [])

    assert object_.num_layers == 4
    assert 'keeping them rather than collapsing to one' in caplog.text


def test_from_file_builder_reslices_a_multislice_object_without_losing_it() -> None:
    """Reslicing used to be refused because generate_layers kept only layer zero when
    growing and truncated when shrinking. It now resamples, so an explicit spacing is
    honored and the projected object survives it."""
    settings = _make_settings()
    from_file = _make_object(4)
    builder = _make_from_file_builder(settings, from_file)

    object_ = builder.build(_StubObjectGeometryProvider(), [LAYER_SPACING_M] * 6)

    assert object_.num_layers == 7
    numpy.testing.assert_allclose(
        object_.get_layers_flattened(), from_file.get_layers_flattened(), atol=1.0e-12
    )


def test_from_file_builder_does_not_pad() -> None:
    """Padding is generation-only. It is strictly additive and undetectable after
    the fact, so applying it here would grow a warm-start object by twice the
    padding on every load/save round trip -- with the default padding of 1, for
    users who never touched the setting."""
    settings = _make_settings()
    from_file = _make_object(1)
    builder = _make_from_file_builder(settings, from_file)

    assert builder.extra_padding_x.get_value() == 1
    assert builder.extra_padding_y.get_value() == 1

    object_ = builder.build(_StubObjectGeometryProvider(), [])

    assert object_.width_px == from_file.width_px
    assert object_.height_px == from_file.height_px


def test_from_file_conditioning_is_idempotent() -> None:
    """Several rebuild paths -- a geometry-provider notification, a
    builder-parameter edit -- can re-run build() on an already-conditioned
    object."""
    settings = _make_settings()
    provider = _StubObjectGeometryProvider()
    layer_spacing_m = [LAYER_SPACING_M] * 2

    conditioned = _make_from_file_builder(settings, _make_object(1)).build(
        provider, layer_spacing_m
    )
    reconditioned = _make_from_file_builder(settings, conditioned).build(provider, layer_spacing_m)

    assert numpy.array_equal(reconditioned.get_array(), conditioned.get_array())
    assert list(reconditioned.layer_spacing_m) == list(conditioned.layer_spacing_m)


def test_from_memory_builder_ignores_conditioning() -> None:
    """Guards reconstructions: the from-memory builder must return its
    object verbatim no matter what the conditioning parameters say."""
    settings = _make_settings()
    raw = _make_object(3)
    builder = FromMemoryObjectBuilder(settings, raw)
    builder.extra_padding_x.set_value(5)
    builder.extra_padding_y.set_value(5)

    object_ = builder.build(_StubObjectGeometryProvider(), [])

    assert numpy.array_equal(object_.get_array(), raw.get_array())
    assert list(object_.layer_spacing_m) == list(raw.layer_spacing_m)


def test_from_memory_builder_needs_no_diffraction_data() -> None:
    """A product opened without its patterns keeps the object it was saved with."""
    raw = _make_object(2)
    builder = FromMemoryObjectBuilder(_make_settings(), raw)

    object_ = builder.build(_UnboundObjectGeometryProvider(), [])

    assert numpy.array_equal(object_.get_array(), raw.get_array())
    assert object_.get_pixel_geometry() == raw.get_pixel_geometry()
    assert object_.get_center() == raw.get_center()


def test_an_editable_from_memory_object_is_resliced_but_not_padded() -> None:
    settings = _make_settings()
    raw = _make_object(1)
    builder = FromMemoryObjectBuilder(settings, raw)
    builder.extra_padding_x.set_value(5)
    builder.make_editable()

    unchanged = builder.build(_StubObjectGeometryProvider(), list(raw.layer_spacing_m))
    resliced = builder.build(_StubObjectGeometryProvider(), [LAYER_SPACING_M, LAYER_SPACING_M])

    assert builder.is_editable
    assert numpy.array_equal(unchanged.get_array(), raw.get_array())
    assert resliced.num_layers == 3
    assert resliced.get_array().shape[-2:] == raw.get_array().shape[-2:]
    numpy.testing.assert_allclose(
        resliced.get_layers_flattened(), raw.get_layers_flattened(), rtol=1e-9, atol=1e-12
    )


def test_a_copy_of_an_editable_object_builder_is_editable() -> None:
    builder = FromMemoryObjectBuilder(_make_settings(), _make_object(2))
    assert not builder.copy().is_editable

    builder.make_editable()

    assert builder.copy().is_editable


def test_repeated_from_memory_builds_are_idempotent() -> None:
    """The reconstruct loop rebuilds the output item's object once per iteration.
    pad_object is strictly additive, so conditioning here would grow the array
    without bound."""
    settings = _make_settings()
    settings.extra_padding_x.set_value(4)
    settings.extra_padding_y.set_value(4)

    provider = _StubObjectGeometryProvider()
    expected = _make_object(3)
    object_ = expected

    for _ in range(3):
        builder = FromMemoryObjectBuilder(settings, object_)
        object_ = builder.build(provider, [])

    assert object_.get_array().shape == expected.get_array().shape
    assert numpy.array_equal(object_.get_array(), expected.get_array())
    assert list(object_.layer_spacing_m) == list(expected.layer_spacing_m)


def test_item_adopts_layer_spacing_actually_produced() -> None:
    """ObjectRepositoryItem.rebuild overwrites its own layer_spacing_m parameter
    from whatever the builder returned, so the parameter tracks the layers the
    object really has rather than the ones that were asked for."""
    settings = _make_settings()
    builder = _make_from_file_builder(settings, _make_object(4))

    item = ObjectRepositoryItem(_StubObjectGeometryProvider(), settings, builder)

    assert item.get_object().num_layers == 4
    assert list(item.layer_spacing_m.get_value()) == [LAYER_SPACING_M] * 3


@pytest.mark.parametrize('builder_name', ['random', 'from_file'])
def test_copy_preserves_padding_parameters(builder_name: str) -> None:
    """copy() iterates parameters() generically, so the padding rides along
    without any per-subclass change."""
    settings = _make_settings()
    builder: ObjectBuilder

    if builder_name == 'random':
        builder = _make_builder('random', settings)
    else:
        builder = _make_from_file_builder(settings, _make_object(1))

    builder.extra_padding_x.set_value(2)
    builder.extra_padding_y.set_value(3)

    duplicate = builder.copy()

    assert duplicate.extra_padding_x.get_value() == 2
    assert duplicate.extra_padding_y.get_value() == 3


def test_from_file_builder_resamples_an_object_sampled_at_another_pixel_size() -> None:
    """A warm start saved by a run at a different pixel size is a misscaled initial
    guess; reconstructing from it produces a silently wrong result."""
    settings = _make_settings()
    coarse = Object(
        array=_make_object(1).get_array(),
        pixel_geometry=PixelGeometry(width_m=2.0 * PIXEL_SIZE_M, height_m=2.0 * PIXEL_SIZE_M),
        center=ObjectCenter(x_m=0.0, y_m=0.0),
    )
    builder = _make_from_file_builder(settings, coarse)

    object_ = builder.build(_StubObjectGeometryProvider(), [])

    # Half the pitch, twice the pixels, the same physical extent.
    assert object_.get_pixel_geometry().width_m == pytest.approx(PIXEL_SIZE_M)
    assert object_.width_px == 2 * EXTENT_PX
    assert object_.height_px == 2 * EXTENT_PX
    geometry = object_.get_geometry()
    assert geometry.width_m == pytest.approx(2.0 * PIXEL_SIZE_M * EXTENT_PX)


def test_from_file_builder_leaves_an_object_without_a_pixel_size_alone() -> None:
    """Every registered object format records no pixel size, so the common path must
    keep returning the array verbatim."""
    settings = _make_settings()
    source = _make_object(1)
    bare = Object(array=source.get_array(), pixel_geometry=None, center=None)
    builder = _make_from_file_builder(settings, bare)

    object_ = builder.build(_StubObjectGeometryProvider(), [])

    numpy.testing.assert_array_equal(object_.get_array(), source.get_array())
    assert object_.get_pixel_geometry().width_m == pytest.approx(PIXEL_SIZE_M)


class TestPaganinReadsTheExperiment:
    """The wavelength and propagation distance come from the product, not from settings.

    They were builder parameters defaulting to 1.0e-10 m and 1.0 m, with nothing
    syncing them, so a product at any energy other than 12.4 keV was filtered at the
    wrong cutoff. The three inputs enter the filter only as a product, so the error was
    absorbable into a hand-tuned delta/beta and never surfaced.
    """

    def _build(self, photon_wavelength_m: float) -> numpy.ndarray:
        num_positions = 25
        patterns = numpy.full((num_positions, 4, 4), 100.0, dtype=numpy.float64)
        patterns[:, 2, 2] += numpy.arange(num_positions, dtype=numpy.float64)
        assembled = AssembledDiffractionData(
            numpy.arange(num_positions, dtype=numpy.intp),
            patterns,
            PixelGeometry(width_m=1e-6, height_m=1e-6),
            numpy.zeros((4, 4), dtype=numpy.bool_),
        )
        builder = _make_builder('paganin', _make_settings(), has_diffraction_data=True)
        # A real 5x5 grid: the STXM step triangulates the positions, so coincident
        # points degenerate the hull.
        span_m = EXTENT_PX * PIXEL_SIZE_M / 3.0
        positions = [
            ProbePosition(
                index=row * 5 + col,
                x_m=(col - 2) * span_m / 4.0,
                y_m=(row - 2) * span_m / 4.0,
            )
            for row in range(5)
            for col in range(5)
        ]
        provider = _StubObjectGeometryProvider(
            photon_wavelength_m=photon_wavelength_m,
            assembled_data=assembled,
            probe_positions=positions,
        )
        return builder.build(provider, [0.0]).get_array()

    def test_photon_energy_reaches_the_filter(self) -> None:
        """Impossible to satisfy before: the builder ignored the product entirely."""
        at_6_keV = self._build(2.0664e-10)  # noqa: N806
        at_20_keV = self._build(6.1992e-11)  # noqa: N806

        assert not numpy.allclose(at_6_keV, at_20_keV)


# ---------------------------------------------------------------------------
# Mean amplitude transmission
# ---------------------------------------------------------------------------


def test_generated_object_carries_the_measured_mean_transmission() -> None:
    """A generated object is scaled to the opacity the data implies.

    A unit-modulus guess asserts a transparent sample and so predicts more signal than
    the detector recorded. Putting the difference here keeps it out of the probe, which
    has to go on meaning the incident illumination.
    """
    settings = _make_settings()
    transmission = 0.6

    opaque = _make_builder('random', settings).build(
        _StubObjectGeometryProvider(mean_amplitude_transmission=transmission), []
    )
    transparent = _make_builder('random', settings).build(_StubObjectGeometryProvider(), [])

    numpy.testing.assert_allclose(
        opaque.get_array(), transparent.get_array() * transmission, atol=1e-12
    )


def test_from_file_object_keeps_its_own_transmission() -> None:
    """Diffraction data constrains the product of probe and object, not either alone,
    so rescaling a warm-start object would decouple it from the probe it was solved
    with."""
    settings = _make_settings()
    from_file = _make_object(1)
    builder = _make_from_file_builder(settings, from_file)

    object_ = builder.build(_StubObjectGeometryProvider(mean_amplitude_transmission=0.6), [])

    numpy.testing.assert_allclose(object_.get_array(), from_file.get_array(), atol=1e-12)


def test_from_memory_object_keeps_its_own_transmission() -> None:
    """A reconstruction flows through this builder once per iteration, so a
    rescale here would compound on every one."""
    settings = _make_settings()
    raw = _make_object(1)
    builder = FromMemoryObjectBuilder(settings, raw)

    object_ = builder.build(_StubObjectGeometryProvider(mean_amplitude_transmission=0.6), [])

    numpy.testing.assert_allclose(object_.get_array(), raw.get_array(), atol=1e-12)


@pytest.mark.parametrize('transmission', [0.0, -0.5, 1.5, float('nan')])
def test_an_unusable_transmission_leaves_a_generated_object_alone(transmission: float) -> None:
    """An initial guess degrades rather than stopping a reconstruction."""
    settings = _make_settings()

    scaled = _make_builder('random', settings).build(
        _StubObjectGeometryProvider(mean_amplitude_transmission=transmission), []
    )
    unscaled = _make_builder('random', settings).build(_StubObjectGeometryProvider(), [])

    numpy.testing.assert_allclose(scaled.get_array(), unscaled.get_array(), atol=1e-12)
