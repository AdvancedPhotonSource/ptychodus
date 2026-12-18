"""What the spectral reconstructor accepts, declared for ptychodus to generate settings from.

The declaration is ptychodus's own, so it carries its bounds, choices and display text
inline through ``pydantic.Field``. The refinement's options are those of
:func:`ptychodus.api.simulate.object.generate_spectral_object`; the batch size and the
compilation mode are the device's.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from ptychodus.api.simulate.object import SpectralModulus
from ptychodus.api.spectral import SpectralPreprocessing

__all__ = [
    'SpectralCompile',
    'SpectralRefinementOptions',
    'default_options',
]


class SpectralCompile(StrEnum):
    """How the refinement's kernels run."""

    EAGER = 'eager'
    """Uncompiled: no compilation on the first run, slower on every run after it."""
    STATIC = 'static'
    """Compiled for each shape seen, which a repeated shape repays."""
    DYNAMIC = 'dynamic'
    """Compiled once for every shape, which a canvas that changes from run to run needs."""


class SpectralRefinementOptions(BaseModel):
    model_config = ConfigDict(extra='forbid', validate_assignment=True)

    num_iterations: int = Field(
        3,
        ge=1,
        le=10,
        title='Iterations:',
        description=(
            'Power-method steps from the start, at most when stopping on the residual. A few'
            ' resolve the detail finer than the probe; more steps degrade the estimate,'
            " amplifying the probe's errors and concentrating it on the most strongly"
            ' scattering regions.'
        ),
    )
    stop_when_residual_rises: bool = Field(
        False,
        title='Stop When Residual Rises',
        description=(
            'Stop at the first step that does not lower the amplitude residual, and keep the'
            ' estimate with the lowest.'
        ),
    )
    preprocessing: SpectralPreprocessing = Field(
        SpectralPreprocessing.IDENTITY,
        title='Preprocessing:',
        description=(
            'How each intensity, normalized to unit mean, is weighted: identity is the'
            ' intensity itself, optimal is max(-floor, 1 - 1/y), which gives the dark field'
            ' no weight, and threshold keeps the brightest fraction of pixels.'
        ),
    )
    lower_bound: float = Field(
        0.25,
        ge=0.0,
        le=1.0,
        title='Lower Bound:',
        description=(
            'Floor of the optimal preprocessing, which every intensity below 1 / (1 +'
            ' floor) of the mean takes.'
        ),
    )
    threshold_fraction: float = Field(
        0.2,
        ge=0.01,
        le=1.0,
        title='Threshold Fraction:',
        description='Fraction of good pixels the threshold preprocessing sets to one.',
    )
    modulus: SpectralModulus = Field(
        SpectralModulus.START,
        title='Modulus:',
        description=(
            "Where the modulus comes from: the start's, smoothed over the probe's width; the"
            " refinement's own, which also measures how strongly the sample scatters; or the"
            " refinement's own divided by that of an empty object, which cancels uneven"
            ' sampling.'
        ),
    )
    reference_floor: float = Field(
        1e-6,
        gt=0.0,
        lt=1.0,
        title='Reference Floor:',
        description=(
            "Floor of the empty object's modulus the reference modulus divides by, as a"
            ' fraction of its peak over the support.'
        ),
    )
    support_fraction: float = Field(
        0.05,
        gt=0.0,
        le=1.0,
        title='Support Fraction:',
        description=(
            'Fraction of the peak summed illumination that bounds the support, where the'
            ' estimate is normalized; beyond it the object is uniform.'
        ),
    )
    min_probe_consistency: float = Field(
        0.5,
        ge=-1.0,
        le=1.0,
        title='Minimum Probe Consistency:',
        description=(
            'Warn when the far-field intensity the probe predicts correlates with the mean'
            ' diffraction pattern below this.'
        ),
    )
    max_patterns_per_chunk: int = Field(
        512,
        ge=1,
        le=65536,
        title='Patterns Per Chunk:',
        description=(
            'Patterns the device processes at once, which bounds its working memory without'
            ' changing the result.'
        ),
    )
    compile: SpectralCompile = Field(
        SpectralCompile.EAGER,
        title='Compile:',
        description=(
            'Eager kernels start at once and suit one-off runs and the GUI; static ones'
            ' compile for each shape and run faster after; dynamic ones compile once for'
            ' every shape, which suits a long-lived stream processor whose canvas changes'
            ' with every scan. The CPU always runs eager kernels.'
        ),
    )


def default_options() -> SpectralRefinementOptions:
    return SpectralRefinementOptions()
