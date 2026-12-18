"""The spectral object refinement as a reconstructor, on the device PyTorch sees.

The host side: options, validation and the setup the CPU refinement computes before its
first step, all from :mod:`ptychodus.api`. PyTorch is imported only inside
:meth:`SpectralReconstructor.reconstruct`, where :mod:`.refinement` takes over.
"""

from __future__ import annotations

from collections.abc import Iterator
from functools import partial
from typing import Any
import logging

from pydantic import BaseModel

from ptychodus.api.forward_model import prepare_forward_model
from ptychodus.api.geometry import ImageExtent
from ptychodus.api.options import expect_options
from ptychodus.api.reconstruct import (
    ReconstructInput,
    ReconstructOutput,
    Reconstructor,
    warn_if_propagation_regime_disagrees,
)
from ptychodus.api.simulate.object import prepare_spectral_refinement

from .options import SpectralRefinementOptions, default_options

logger = logging.getLogger(__name__)


class SpectralReconstructor(Reconstructor):
    """:func:`ptychodus.api.simulate.object.generate_spectral_object` on PyTorch.

    Refines the product's object as the start with the product's probe as given, OPR
    weights included, and yields one product per power step: the refined object, scaled
    by the factor that fits the measured amplitudes best
    (:func:`ptychodus.api.forward_model.fit_object_scale`), with the probe and positions
    unchanged and the amplitude residual as the loss. The patterns are used as measured,
    corrected only for the detector maps they still carry.
    """

    @property
    def name(self) -> str:
        return 'spectral'

    def get_default_options(self) -> BaseModel:
        return default_options()

    def reconstruct(
        self, input_: ReconstructInput, *, options: BaseModel
    ) -> Iterator[ReconstructOutput]:
        declared = expect_options(options, SpectralRefinementOptions)
        product = input_.product
        warn_if_propagation_regime_disagrees(product)

        if product.object_.num_layers != 1:
            raise ValueError(
                f'The spectral refinement refines a single-layer object; this one has'
                f' {product.object_.num_layers} layers.'
            )

        metadata = product.metadata
        exit_wave_propagation = metadata.exit_wave_propagation
        # The angular spectrum propagates in the equivalent parallel-beam geometry, so a
        # cone beam contributes its demagnified distance; the Fresnel transform propagates
        # the lab-frame distance, its probe carrying the focus curvature.
        propagation_distance_m = (
            metadata.detector_distance_m / metadata.magnification
            if exit_wave_propagation.is_near_field
            else metadata.detector_distance_m
        )
        height_px, width_px = input_.diffraction_patterns.shape[-2:]
        geometry = product.object_.get_geometry()
        forward_model_arguments: dict[str, Any] = dict(
            bad_pixels=input_.bad_pixels,
            background=input_.background,
            flat_field=input_.flat_field,
            pattern_extent=ImageExtent(width_px=width_px, height_px=height_px),
            photon_wavelength_m=metadata.photon_wavelength_m,
            propagation_distance_m=propagation_distance_m,
            exit_wave_propagation=exit_wave_propagation,
        )
        # Validates the geometry before PyTorch is imported.
        forward_model = prepare_forward_model(
            geometry, product.probe_positions, product.probes, **forward_model_arguments
        )
        prepare = partial(
            prepare_spectral_refinement,
            geometry,
            product.probe_positions,
            product.probes,
            start=product.object_,
            num_iterations=declared.num_iterations,
            preprocessing=declared.preprocessing,
            lower_bound=declared.lower_bound,
            threshold_fraction=declared.threshold_fraction,
            modulus=declared.modulus,
            support_fraction=declared.support_fraction,
            reference_floor=declared.reference_floor,
            **forward_model_arguments,
        )

        # Deferred: the module imports torch.
        from .refinement import refine

        yield from refine(input_, forward_model, prepare, declared)
