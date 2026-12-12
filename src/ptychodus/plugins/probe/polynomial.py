"""Mode expansions: Hermite-Gauss modes and Zernike polynomials.

Each takes a list of complex coefficients in a fixed single-index order, so the length of
the list is the number of modes and a coefficient's position says which mode it weights.

The two meet the product's defocus differently. A Hermite-Gauss expansion describes a beam
at its focus, as an optic does, and is carried to the object in closed form, so it grows
with the defocus. A Zernike expansion describes the footprint at the object, as an
aperture does, and the defocus only curves it.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from ptychodus.api.geometry import HermiteMode, ZernikeMode
from ptychodus.api.probe import Probe, ProbeGeometryProvider
from ptychodus.api.simulate.probe import (
    ProbeGenerator,
    generate_hermite_gauss_probe,
    generate_zernike_probe,
    to_reconstruction_frame,
)
from ptychodus.api.options import expect_options

from ._options import propagation_distance_field
from ._shaping import propagate_formed_field, shape_parametric_field


class HermiteGaussOptions(BaseModel):
    beam_waist_x_m: float = Field(
        1e-6,
        gt=0.0,
        title='Beam Waist X:',
        description=(
            'Radius along x at which the intensity of mode (0, 0) falls to 1/e² of its '
            'peak, at the focus.'
        ),
        json_schema_extra={'display_unit': 'MICROMETER', 'probe_extent': 'focal_waist_x_m'},
    )
    beam_waist_y_m: float = Field(
        1e-6,
        gt=0.0,
        title='Beam Waist Y:',
        description=(
            'Radius along y at which the intensity of mode (0, 0) falls to 1/e² of its '
            'peak, at the focus.'
        ),
        json_schema_extra={'display_unit': 'MICROMETER', 'probe_extent': 'focal_waist_y_m'},
    )
    hermite_gauss_coefficients: list[complex] = Field(
        default_factory=lambda: [1 + 0j],
        min_length=1,
        title='Coefficients:',
        description=(
            'Complex amplitude of each unit-power Hermite-Gauss mode at the focus, in '
            'total-degree order: (0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2), ... '
            'Real coefficients put the modes in phase at the focus; complex ones set their '
            'relative phase there.'
        ),
    )
    propagation_distance_m: float = propagation_distance_field()


class HermiteGaussProbeGenerator(ProbeGenerator):
    """A superposition of Hermite-Gauss modes, focused and carried to the object."""

    def get_default_options(self) -> BaseModel:
        return HermiteGaussOptions()

    def generate(self, options: BaseModel, geometry_provider: ProbeGeometryProvider) -> Probe:
        expansion = expect_options(options, HermiteGaussOptions)
        coefficients = expansion.hermite_gauss_coefficients

        if not coefficients:
            raise ValueError('A Hermite-Gauss probe needs at least one coefficient.')

        photon_wavelength_m = geometry_provider.photon_wavelength_m
        defocus_distance_m = geometry_provider.defocus_distance_m
        probe = generate_hermite_gauss_probe(
            geometry_provider.get_probe_geometry(),
            [HermiteMode.from_index(index, value) for index, value in enumerate(coefficients)],
            beam_waist_x_m=expansion.beam_waist_x_m,
            beam_waist_y_m=expansion.beam_waist_y_m,
            photon_wavelength_m=photon_wavelength_m,
            defocus_distance_m=defocus_distance_m,
        )
        # As for an optic: the beam at the defocus, with the focus's spherical wave divided
        # out under angular-spectrum propagation. The propagation distance then moves the
        # plane within that frame, as it does for every other generator.
        probe = to_reconstruction_frame(
            probe,
            exit_wave_propagation=geometry_provider.exit_wave_propagation,
            photon_wavelength_m=photon_wavelength_m,
            defocus_distance_m=defocus_distance_m,
        )
        return propagate_formed_field(
            probe, geometry_provider, propagation_distance_m=expansion.propagation_distance_m
        )


class ZernikeOptions(BaseModel):
    diameter_m: float = Field(1e-6, ge=0.0, title='Diameter:')
    zernike_coefficients: list[complex] = Field(
        default_factory=lambda: [1 + 0j],
        min_length=1,
        title='Coefficients:',
        description=(
            'Complex amplitude of each Zernike polynomial across the footprint at the '
            'object, in OSA/ANSI order: (0, 0), (1, -1), (1, 1), (2, -2), (2, 0), (2, 2), ... '
            'Real parts shape the amplitude; imaginary parts add phase, a small one '
            'approximating that aberration. Keep (2, 0) real: an imaginary (2, 0) '
            'approximates a defocus, which the product already states.'
        ),
    )
    propagation_distance_m: float = propagation_distance_field()


class ZernikeProbeGenerator(ProbeGenerator):
    """A superposition of Zernike polynomials inside a circular footprint."""

    def get_default_options(self) -> BaseModel:
        return ZernikeOptions()

    def generate(self, options: BaseModel, geometry_provider: ProbeGeometryProvider) -> Probe:
        expansion = expect_options(options, ZernikeOptions)
        coefficients = expansion.zernike_coefficients

        if not coefficients:
            raise ValueError('A Zernike probe needs at least one coefficient.')

        probe = generate_zernike_probe(
            geometry_provider.get_probe_geometry(),
            [ZernikeMode.from_osa_index(index, value) for index, value in enumerate(coefficients)],
            radius_m=expansion.diameter_m / 2.0,
        )
        return shape_parametric_field(
            probe,
            geometry_provider,
            propagation_distance_m=expansion.propagation_distance_m,
        )
