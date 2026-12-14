"""Flat-phased apertures: a disk, a rectangle and a super-Gaussian profile.

Each forms an amplitude at the object plane, takes the quadratic phase of a beam sampled
the product's defocus past the focus under Fraunhofer or Fresnel-transform propagation, and
is then carried by its propagation distance.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from ptychodus.api.probe import Probe, ProbeGeometryProvider
from ptychodus.api.simulate.probe import (
    ProbeGenerator,
    generate_disk_probe,
    generate_rectangular_probe,
    generate_super_gaussian_probe,
)
from ptychodus.api.options import expect_options

from ._options import propagation_distance_field
from ._shaping import shape_parametric_field


class DiskOptions(BaseModel):
    diameter_m: float = Field(
        1e-6, ge=0.0, title='Diameter:', json_schema_extra={'probe_extent': 'disk_diameter_m'}
    )
    propagation_distance_m: float = propagation_distance_field()


class DiskProbeGenerator(ProbeGenerator):
    """A circular aperture, box-filtered at its edge."""

    def get_default_options(self) -> BaseModel:
        return DiskOptions()

    def generate(self, options: BaseModel, geometry_provider: ProbeGeometryProvider) -> Probe:
        disk = expect_options(options, DiskOptions)
        probe = generate_disk_probe(
            geometry_provider.get_probe_geometry(), radius_m=disk.diameter_m / 2.0
        )
        return shape_parametric_field(
            probe,
            geometry_provider,
            propagation_distance_m=disk.propagation_distance_m,
        )


class RectangularOptions(BaseModel):
    width_m: float = Field(
        1e-6, ge=0.0, title='Width:', json_schema_extra={'probe_extent': 'rectangle_width_m'}
    )
    height_m: float = Field(
        1e-6, ge=0.0, title='Height:', json_schema_extra={'probe_extent': 'rectangle_height_m'}
    )
    propagation_distance_m: float = propagation_distance_field()


class RectangularProbeGenerator(ProbeGenerator):
    """A rectangular aperture, box-filtered at its edges."""

    def get_default_options(self) -> BaseModel:
        return RectangularOptions()

    def generate(self, options: BaseModel, geometry_provider: ProbeGeometryProvider) -> Probe:
        rectangle = expect_options(options, RectangularOptions)
        probe = generate_rectangular_probe(
            geometry_provider.get_probe_geometry(),
            width_m=rectangle.width_m,
            height_m=rectangle.height_m,
        )
        return shape_parametric_field(
            probe,
            geometry_provider,
            propagation_distance_m=rectangle.propagation_distance_m,
        )


class SuperGaussianOptions(BaseModel):
    annular_radius_m: float = Field(
        0.0,
        ge=0.0,
        title='Annular Radius:',
        description='Zero gives a spot; a positive radius gives a ring.',
        json_schema_extra={'display_unit': 'MICROMETER'},
    )
    full_width_at_half_maximum_m: float = Field(
        400e-6,
        ge=0.0,
        title='Full Width at Half Maximum:',
        json_schema_extra={'probe_extent': 'gaussian_fwhm_m'},
    )
    order_parameter: float = Field(1.0, ge=1.0, title='Order Parameter:')
    propagation_distance_m: float = propagation_distance_field()


class SuperGaussianProbeGenerator(ProbeGenerator):
    """An analytic super-Gaussian amplitude, a spot or a ring."""

    def get_default_options(self) -> BaseModel:
        return SuperGaussianOptions()

    def generate(self, options: BaseModel, geometry_provider: ProbeGeometryProvider) -> Probe:
        profile = expect_options(options, SuperGaussianOptions)
        probe = generate_super_gaussian_probe(
            geometry_provider.get_probe_geometry(),
            annular_radius_m=profile.annular_radius_m,
            fwhm_m=profile.full_width_at_half_maximum_m,
            order_parameter=profile.order_parameter,
        )
        return shape_parametric_field(
            probe,
            geometry_provider,
            propagation_distance_m=profile.propagation_distance_m,
        )
