"""How the generators in this package carry a formed field to the product's defocus."""

from __future__ import annotations

from ptychodus.api.probe import Probe, ProbeGeometryProvider
from ptychodus.api.simulate.probe import apply_defocus_phase, propagate_probe


def propagate_formed_field(
    probe: Probe,
    geometry_provider: ProbeGeometryProvider,
    *,
    propagation_distance_m: float,
) -> Probe:
    """Carry a field already in its reconstruction frame to another plane.

    A zero propagation distance skips the propagator, whose FFT round trip would otherwise
    perturb the field at round-off level.
    """
    if propagation_distance_m == 0.0:
        return probe

    return propagate_probe(
        probe,
        photon_wavelength_m=geometry_provider.photon_wavelength_m,
        propagation_distance_m=propagation_distance_m,
    )


def shape_parametric_field(
    probe: Probe,
    geometry_provider: ProbeGeometryProvider,
    *,
    propagation_distance_m: float,
) -> Probe:
    """Curve a footprint at the object to the product's defocus, then carry it to another plane.

    Under Fraunhofer and Fresnel-transform propagation the defocus is the curvature of the
    beam the footprint models. Under the angular spectrum the footprint is left as it is,
    which is the Fresnel-scaled equivalent parallel-beam frame the magnification already
    places the probe in. The propagation moves the plane afterwards.
    """
    if not geometry_provider.exit_wave_propagation.is_near_field:
        probe = apply_defocus_phase(
            probe,
            photon_wavelength_m=geometry_provider.photon_wavelength_m,
            defocus_distance_m=geometry_provider.defocus_distance_m,
        )

    return propagate_formed_field(
        probe, geometry_provider, propagation_distance_m=propagation_distance_m
    )
