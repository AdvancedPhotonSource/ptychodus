"""A Siemens star resolution target."""

from __future__ import annotations

import numpy
from pydantic import BaseModel, Field

from ptychodus.api.constants import PI
from ptychodus.api.object import Object, ObjectGeometryProvider
from ptychodus.api.probe import ProbeEnsemble
from ptychodus.api.simulate.object import ObjectGenerator, generate_siemens_star_object
from ptychodus.api.options import expect_options


class SiemensStarOptions(BaseModel):
    num_spokes: int = Field(32, ge=2, title='Number of Spokes:')
    outer_radius_fraction: float = Field(
        0.45,
        gt=0.0,
        le=1.0,
        title='Outer Radius Fraction:',
        description="The star's radius as a fraction of the canvas's smaller half-extent.",
    )
    spoke_amplitude: float = Field(0.0, ge=0.0, le=1.0, title='Spoke Amplitude:')
    background_amplitude: float = Field(1.0, ge=0.0, le=1.0, title='Background Amplitude:')
    spoke_phase_rad: float = Field(-0.5 * PI, title='Spoke Phase:')
    background_phase_rad: float = Field(0.0, title='Background Phase:')
    num_subsamples_per_axis: int = Field(
        4,
        ge=1,
        le=16,
        title='Number of Subsamples Per Axis:',
        description='Each pixel averages this many jittered points along each axis.',
    )


class SiemensStarObjectGenerator(ObjectGenerator):
    """Alternating angular wedges of two transmissions, circular in physical space.

    Each pixel is the mean transmission over its jittered subsamples, so wedge edges and
    the singular center are box filtered.
    """

    def get_default_options(self) -> BaseModel:
        return SiemensStarOptions()

    def generate(
        self,
        options: BaseModel,
        geometry_provider: ObjectGeometryProvider,
        *,
        rng: numpy.random.Generator,
        probes: ProbeEnsemble | None,
    ) -> Object:
        star = expect_options(options, SiemensStarOptions)
        return generate_siemens_star_object(
            rng,
            geometry_provider.get_object_geometry(),
            num_spokes=star.num_spokes,
            outer_radius_fraction=star.outer_radius_fraction,
            spoke_amplitude=star.spoke_amplitude,
            background_amplitude=star.background_amplitude,
            spoke_phase_rad=star.spoke_phase_rad,
            background_phase_rad=star.background_phase_rad,
            num_subsamples_per_axis=star.num_subsamples_per_axis,
        )
