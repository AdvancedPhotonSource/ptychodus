"""The standard single-scan reconstruction, shared by the per-instrument drivers.

Most beamlines reconstruct one scan the same way: read a diffraction series and a position
file, resolve the geometry, condition the patterns, build an initial probe and object, and
hand the result to pty-chi. What differs between instruments is which reader plugins to use,
what the fallback geometry is when a file records none, and how the files are described in
``--help`` -- all of it data. :class:`InstrumentProfile` carries that data and
:func:`run_standard_reconstruction` runs the pipeline, so a driver is a profile and a
``main()`` rather than a copy of the pipeline.

A driver can also stop after the preparation: ``--prepare-only`` writes the assembled
patterns, the initial product and the options document as a prepared directory and
exits, and ``ptychodus-reconstruct`` runs the reconstruction from that directory later,
on another node or with other options, without reading the raw files again.

Two instruments vary more than a constant. A reader whose patterns arrive already cropped and
centered sets ``conditions_patterns=False``, which drops the conditioning stage and the
options that drive it. An instrument that wants the MAD, end-trim and per-line pattern
filters sets ``offers_pattern_filters=True``; those filters are not instrument-specific, so
they live here and the flag only decides who is offered them.
"""

from __future__ import annotations

import argparse
import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from enum import StrEnum
from pathlib import Path

import numpy

from ptychodus.api.options import OptionsError
from ptychodus.api.affine import AffineTransform, transform_probe_positions
from ptychodus.api.accumulate import (
    AssemblyMomentAccumulator,
    DiffractionMoments,
    IncidentBeamEstimate,
)
from ptychodus.api.assemble import (
    AssembledDiffractionData,
    DetectorCorrections,
    assemble_dataset,
    compute_dataset_detector_sums,
)
from ptychodus.api.constants import energy_eV_to_wavelength_m
from ptychodus.api.defocus import DefocusMethod
from ptychodus.api.diffraction import (
    BadPixels,
    CropRegion,
    DiffractionDataset,
    DiffractionMetadata,
)
from ptychodus.api.exit_codes import ExitCode
from ptychodus.api.typing import BooleanArrayType, RealArrayType
from ptychodus.api.geometry import ImageExtent, PixelGeometry
from ptychodus.api.io import StandardFileLayout, save_product
from ptychodus.api.object import Object, ObjectGeometry, compute_object_geometry
from ptychodus.api.propagate import compute_magnification
from ptychodus.api.plugins import PluginRegistry
from ptychodus.api.preprocess.diffraction import (
    BinningStep,
    DiffractionPrepPipeline,
    FilterValuesStep,
)
from ptychodus.api.preprocess.noise import compute_robust_statistics
from ptychodus.api.probe import Probe, ProbeGeometry, ProbeEnsemble, normalize_by_probe_power
from ptychodus.api.probe_positions import RASTER_LINE_INDEX_STRIDE, ProbePositionSequence
from ptychodus.api.product import Product, ProductMetadata
from ptychodus.api.propagate import ExitWavePropagation
from ptychodus.api.scattering.frame import (
    resolve_exit_frame_transform,
    transform_probe_to_exit_frame,
)
from ptychodus.api.scattering.geometry import ScatteringGeometry
from ptychodus.api.simulate.object import (
    STXMDPCSignals,
    generate_stxm_dpc_object,
    generate_uniform_object,
)
from ptychodus.api.simulate.probe import (
    generate_coherent_probe_modes,
    generate_fresnel_zone_plate_probe,
    generate_incoherent_probe_modes,
    rescale_probe_intensity,
    to_reconstruction_frame,
)
from ptychodus.cli import (
    install_signal_handlers,
    DirectoryType,
    add_detector_map_arguments,
    add_log_level_argument,
    add_version_argument,
    configure_logging,
    crop_extent_px,
    open_action_log,
    positive_int,
    read_detector_corrections,
)
from ptychodus.cli._reconstruct_common import (
    ResolvedReconstruction,
    add_options_argument,
    add_print_options_argument,
    check_ptychi_options,
    estimate_incident_beam_from_assembled_data,
    generate_average_pattern_initial_probe,
    get_simulated_intensity_binning_factor,
    invalid_count_threshold,
    is_main_process,
    pair_patterns_with_positions,
    process_rank,
    resolve_crop_region,
    resolve_flag,
    estimate_focus_object_distance_m,
    require_near_field_focus_object_distance_m,
    resolve_stated_focus_object_distance_m,
    resolve_ptychi_reconstruction,
    resolve_quantity,
    run_reconstruction,
    save_assembled_diffraction,
    save_reconstruct_options,
)

__all__ = [
    'InitialObject',
    'InstrumentProfile',
    'build_standard_parser',
    'run_standard_reconstruction',
]


class InitialObject(StrEnum):
    """What the reconstruction's initial object is generated from."""

    STXM_DPC = 'stxm_dpc'
    """The transmission and phase gradients of the patterns, by STXM-DPC."""
    UNIFORM = 'uniform'
    """The mean transmission alone."""


@dataclass(frozen=True)
class InstrumentProfile:
    """What distinguishes one instrument's standard reconstruction from another's."""

    logger_name: str
    description: str
    product_name: str
    diffraction_reader: str
    position_reader: str
    diffraction_file_help: str
    position_file_help: str
    fzp_preset_help: str

    # Operating points observed across an instrument's batch scripts. They are a last
    # resort: a value the file records always wins, because the fixture can move between
    # run cycles and the file cannot be stale about itself.
    default_detector_distance_m: float | None = None
    # None means the file must record a pixel size and it is an error when it does not.
    default_detector_pixel_size_m: float | None = None

    # Fraunhofer everywhere: an instrument whose data needs the Fresnel transform or the
    # angular spectrum states it here, else a run states it with --exit-wave-propagation.
    default_exit_wave_propagation: ExitWavePropagation = ExitWavePropagation.FRAUNHOFER

    # STXM-DPC everywhere, since every instrument here measures hard x-rays in transmission;
    # an instrument whose data it misleads opts out here rather than in every command.
    default_initial_object: InitialObject = InitialObject.STXM_DPC
    default_bad_pixels_reader: str = 'NPY_Bad_Pixels'
    # The detector's invalid-pixel marker by stored dtype name, where it is not the dtype
    # maximum; the default for --max-valid-count.
    default_invalid_counts: Mapping[str, int] = field(default_factory=dict)

    # False drops the crop, beam-center, value-filter and bad-pixel options along with the
    # stages that read them, for a reader that hands over patterns already prepared.
    conditions_patterns: bool = True
    # True adds --detector-pixel-size-m, for a layout that records no geometry of its own.
    offers_detector_pixel_size: bool = False
    # True adds --probe-photon-count, for a layout whose recorded flux is worth overriding.
    offers_probe_photon_count: bool = False
    # Incident photons per unit of the I0 the positions carry; zero leaves I0 uncalibrated.
    default_i0_photons_per_count: float = 0.0
    # True adds the MAD, end-trim and per-line pattern filters. They are instrument-agnostic;
    # this only decides which instruments offer them.
    offers_pattern_filters: bool = False
    # The --dp-mad-k default where the pattern filters are offered; None leaves it off.
    default_dp_mad_k: float | None = None
    # True adds --two-theta-deg, --detector-gamma-deg and --incidence-angle-deg, for an
    # instrument that measures off the forward direction (Bragg or Laue). Positions and a
    # zone-plate probe are then carried into the exit frame, and the product records the
    # geometry. Elsewhere the geometry stays forward.
    offers_scattering_geometry: bool = False


def build_standard_parser(profile: InstrumentProfile) -> argparse.ArgumentParser:
    """Build the argument parser `profile` describes."""
    parser = argparse.ArgumentParser(
        description=profile.description,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        '--diffraction-file',
        required=True,
        type=Path,
        help=profile.diffraction_file_help,
    )
    parser.add_argument(
        '--position-file',
        required=True,
        type=Path,
        help=profile.position_file_help,
    )
    parser.add_argument(
        '--output-directory',
        required=True,
        type=DirectoryType(must_exist=False),
        help=(
            'Destination directory, written in the ptychodus standard layout: '
            'diffraction.h5, reconstruct_options.yaml, reconstruct.log, product.NNNNNN.h5 '
            'checkpoints, the final product.h5, and with --save-images an images/ folder. '
            'With --prepare-only, the prepared '
            'directory: diffraction.h5, the initial product.h5 and reconstruct_options.yaml.'
        ),
    )
    parser.add_argument(
        '--no-save-diffraction',
        action='store_true',
        help='Skip diffraction.h5. The assembled patterns can run to several GB. Not allowed '
        'with --prepare-only, whose prepared directory needs it.',
    )
    parser.add_argument(
        '--save-images',
        action=argparse.BooleanOptionalAction,
        default=False,
        help='Write PNG images of the object, probe, loss and probe positions to images/ at '
        'each checkpoint. Not allowed with --prepare-only, which reconstructs nothing.',
    )

    if profile.conditions_patterns:
        parser.add_argument(
            '--crop-extent-px',
            type=crop_extent_px,
            default=None,
            help='Square crop side in raw detector pixels, about the beam center; "auto" for '
            'the smallest power of two holding the signal above the noise floor; or "full" '
            'to read the whole frame. Omitted, it is the --probe-file extent divided by the '
            "options document's simulated_intensity_binning_factor when a probe file is "
            'given, and "auto" otherwise.',
        )
        parser.add_argument(
            '--beam-center-x-px',
            type=int,
            default=None,
            help='Beam center column. File value, then an estimate from the data, otherwise.',
        )
        parser.add_argument(
            '--beam-center-y-px',
            type=int,
            default=None,
            help='Beam center row. File value, then an estimate from the data, otherwise.',
        )

    parser.add_argument(
        '--detector-distance-m',
        type=float,
        default=None,
        help='Sample-to-detector distance. Overrides the file.',
    )

    parser.add_argument(
        '--photon-energy-eV',
        type=float,
        default=None,
        help='Photon energy in electron volts. Overrides the file.',
    )

    if profile.offers_detector_pixel_size:
        parser.add_argument(
            '--detector-pixel-size-m',
            type=float,
            default=None,
            help='Detector pixel pitch, both axes. Overrides the file.',
        )

    if profile.conditions_patterns:
        parser.add_argument(
            '--min-detector-sum',
            type=int,
            default=None,
            help='Drop patterns whose detector sums fall below this, with their positions.',
        )

        if profile.offers_pattern_filters:
            _add_pattern_filter_arguments(parser, default_dp_mad_k=profile.default_dp_mad_k)

        parser.add_argument(
            '--max-valid-count',
            type=int,
            default=None,
            help=(
                "Zero pixels at or above this count. Defaults to the instrument's invalid "
                "marker for the pattern dtype, else the dtype's maximum, which is how Dectris "
                'detectors mark invalid pixels.'
            ),
        )
        parser.add_argument(
            '--bad-pixels-file',
            type=Path,
            default=None,
            help='Bad-pixel mask covering the full, uncropped detector.',
        )
        parser.add_argument(
            '--bad-pixels-file-type',
            default=profile.default_bad_pixels_reader,
            help='Name of the bad-pixel file reader plugin.',
        )
        add_detector_map_arguments(parser)

    parser.add_argument(
        '--probe-file',
        type=Path,
        default=None,
        help=(
            'Initial probe, normally a product HDF5 from a previous scan. '
            'A model probe is built when omitted.'
        ),
    )
    parser.add_argument(
        '--probe-file-type',
        default='HDF5',
        help='Name of the probe file reader plugin; HDF5 reads a ptychodus product.',
    )
    parser.add_argument(
        '--fzp-preset',
        default='',
        help=profile.fzp_preset_help,
    )
    parser.add_argument(
        '--exit-wave-propagation',
        type=ExitWavePropagation,
        choices=list(ExitWavePropagation),
        # None: the file may declare the propagation, and "unset" has to stay
        # distinguishable from an explicit choice.
        default=None,
        help=(
            'How the exit wave reaches the detector. fraunhofer and fresnel_transform '
            'sample the object through the Fourier relation, the latter keeping the '
            'quadratic phase; angular_spectrum (near field) samples it at the detector '
            'pitch demagnified. Unset, it is read from the diffraction file, else the '
            f'instrument default ({profile.default_exit_wave_propagation}).'
        ),
    )
    parser.add_argument(
        '--focus-object-distance-m',
        type=float,
        default=None,
        help=(
            'Signed position of the beam focus with the origin at the object, so a focus '
            'upstream is negative. Its negation is the defocus every model probe is built '
            'at, and in near field it sets the magnification besides. Unset, it is read '
            'from the diffraction file, else estimated from the data unless the '
            'propagation is angular_spectrum, which requires it (0 for a parallel beam). '
            'Attach a negative value with "=" -- argparse reads a bare -9e-4 as an '
            'option name, though -0.0009 is fine.'
        ),
    )
    parser.add_argument(
        '--probe-propagation-distance-m',
        type=float,
        default=0.0,
        help=(
            'Propagate the data-derived initial probe this far after back-propagating it, '
            'to refine where the probe plane sits; unless the propagation is angular_spectrum, '
            'it adds to the defocus. '
            'Ignored with --fzp-preset or --probe-file.'
        ),
    )
    parser.add_argument(
        '--num-probe-modes',
        type=positive_int,
        default=1,
        help='Incoherent probe modes.',
    )
    parser.add_argument(
        '--num-opr-modes',
        type=positive_int,
        default=1,
        help='Coherent (OPR) probe modes; 1 disables OPR.',
    )
    parser.add_argument(
        '--initial-object',
        type=InitialObject,
        choices=list(InitialObject),
        default=None,
        help=(
            'What the initial object is generated from: stxm_dpc, the transmission and '
            'phase gradients of the patterns, or uniform, the mean transmission alone. '
            f'Omitted, it is {profile.default_initial_object}, but uniform where the defocus '
            "is only the window prior, since STXM-DPC needs the probe's phase. Near-field "
            'data and Bragg or Laue geometry always generate a uniform object.'
        ),
    )
    parser.add_argument(
        '--object-padding-px',
        type=int,
        default=64,
        help='Object-canvas margin added to each side of the scan bounding box.',
    )
    parser.add_argument('--seed', type=int, default=0, help='RNG seed for the initial guesses.')
    parser.add_argument(
        '--num-sync-epochs',
        type=positive_int,
        default=None,
        help='Epochs between reconstructor sync points and progress logs. Overrides the '
        'options document, whose default is 100.',
    )

    if profile.offers_probe_photon_count:
        parser.add_argument(
            '--probe-photon-count',
            type=float,
            default=None,
            help='Override the probe photon count, the photons per exposure. Takes '
            'precedence over the count --i0-photons-per-count sets.',
        )
    parser.add_argument(
        '--i0-photons-per-count',
        type=_non_negative_float,
        default=profile.default_i0_photons_per_count,
        help='Incident photons per unit of the I0 the probe positions carry, which sets the '
        'probe photon count and the object transmission from I0. Zero (the default unless '
        'the instrument names one) leaves I0 to correct beam decay only. Ignored with '
        '--discard-i0.',
    )
    parser.add_argument(
        '--discard-i0',
        action='store_true',
        help='Store the probe positions without the I0 the file records, when it is unreliable. '
        'Beam decay goes uncorrected, and the probe photon count is estimated from the '
        'detector sums alone. Options acting on I0 are then ignored.',
    )
    parser.add_argument(
        '--tomography-angle-deg',
        type=float,
        default=None,
        help='Override the tomography angle in degrees.',
    )

    if profile.offers_scattering_geometry:
        _add_scattering_geometry_arguments(parser)

    _add_defocus_estimate_arguments(parser)

    add_options_argument(parser)
    add_print_options_argument(parser, library='PtyChi')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        '--dry-run',
        action='store_true',
        help='Build everything and report the resolved configuration without reconstructing.',
    )
    mode.add_argument(
        '--prepare-only',
        action='store_true',
        help=(
            'Stop before reconstructing: write diffraction.h5, the initial product.h5 and '
            'reconstruct_options.yaml to the output directory and exit. Reconstruct it '
            'later with "ptychodus-reconstruct -i OUTPUT_DIR -o RESULT_DIR". Not allowed '
            'with --no-save-diffraction.'
        ),
    )
    add_log_level_argument(parser)
    add_version_argument(parser)
    return parser


def _add_scattering_geometry_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group(
        'scattering geometry',
        'Off the forward direction (Bragg or Laue), the positions are carried into the exit '
        'frame, where the detector records the Fourier transform of the sample projected '
        'along the exit beam. Each angle defaults to the diffraction file, else forward. '
        'See ptychodus.api.scattering.geometry.ScatteringGeometry for the conventions.',
    )
    group.add_argument(
        '--two-theta-deg',
        type=float,
        default=None,
        help='Detector arm angle about y, from the incident beam toward +x.',
    )
    group.add_argument(
        '--detector-gamma-deg',
        type=float,
        default=None,
        help='Exit-beam elevation out of the x-z plane, toward +y.',
    )
    group.add_argument(
        '--incidence-angle-deg',
        type=float,
        default=None,
        help='Angle between the incident beam and the sample surface, turning in the sense '
        'of two-theta; 90 is normal incidence.',
    )


def _add_defocus_estimate_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group(
        'defocus estimate',
        'Unless the propagation is angular_spectrum, when neither --focus-object-distance-m, '
        'the diffraction file nor --probe-file settles the focus, the defocus is measured from '
        'the parallax between bright-field images, binned as the patterns are assembled. A '
        'resolved estimate sets the focus, refined by autofocus when asked; an unresolved one '
        'sets the defocus at which the probe fills half its window. Either way the probe is '
        "made to span the step between probe positions. The defaults match the GUI's "
        'Products settings.',
    )
    group.add_argument(
        '--defocus-estimate',
        choices=('autofocus', 'parallax'),
        default='parallax',
        help='Apply the parallax estimate, or refine it by autofocus: the defocus whose '
        'average-pattern probe best explains the patterns, at the cost of a minute or more.',
    )
    group.add_argument(
        '--parallax-bin-size-px',
        type=positive_int,
        default=4,
        help='Detector pixels per bin, a side. Larger bins leave fewer inside the bright field.',
    )
    group.add_argument(
        '--parallax-min-significance',
        type=_non_negative_float,
        default=3.0,
        help='Standard errors the defocus must reach to be applied.',
    )
    group.add_argument(
        '--parallax-min-defocus-dof',
        type=_non_negative_float,
        default=1.0,
        help='Depths of focus the defocus must reach to be applied.',
    )


def _resolve_scattering_geometry(
    logger: logging.Logger,
    args: argparse.Namespace,
    recorded: ScatteringGeometry | None,
    profile: InstrumentProfile,
) -> ScatteringGeometry:
    """The geometry from the command line, then the diffraction file, then forward.

    Forward is the ordinary case, not a guess, so falling back to it is not a warning.
    An instrument that does not offer the flags is always forward.
    """
    forward = ScatteringGeometry()

    if not profile.offers_scattering_geometry:
        return forward

    values: dict[str, float] = {}

    for name, flag in (
        ('two_theta_deg', '--two-theta-deg'),
        ('detector_gamma_deg', '--detector-gamma-deg'),
        ('incidence_angle_deg', '--incidence-angle-deg'),
    ):
        override = getattr(args, name)

        if override is not None:
            logger.info('%s: %g (from %s)', name, override, flag)
            values[name] = float(override)
        elif recorded is not None:
            values[name] = getattr(recorded, name)
            logger.info('%s: %g (from the diffraction file)', name, values[name])
        else:
            values[name] = getattr(forward, name)

    return ScatteringGeometry(**values)


def _log_scattering_geometry(
    logger: logging.Logger,
    geometry: ScatteringGeometry,
    transform: AffineTransform,
    probe_geometry: ProbeGeometry,
) -> None:
    """One line saying what the geometry does to the positions and the surface sampling."""
    if geometry.is_forward:
        return

    column_axis, _ = geometry.get_detector_axes()
    trace, _ = geometry.get_surface_axes()
    foreshortening = abs(float(column_axis @ trace))
    incidence_sine = abs(geometry.get_incident_sine())
    logger.info(
        '%s geometry %s: positions map by [[%+.6f, %+.6f], [%+.6f, %+.6f]]; one exit-frame '
        'pixel spans %.4g m of surface along its in-plane axis, and the footprint is '
        'stretched %.3gx along it.',
        geometry.regime.value.capitalize(),
        geometry,
        transform.a00,
        transform.a01,
        transform.a10,
        transform.a11,
        probe_geometry.pixel_width_m / foreshortening if foreshortening > 0.0 else math.inf,
        1.0 / incidence_sine if incidence_sine > 0.0 else math.inf,
    )


def _optional_positive_float(text: str) -> float | None:
    if text.lower() == 'none':
        return None

    value = float(text)

    if not value > 0.0:
        raise argparse.ArgumentTypeError(f"expected a positive number or 'none', got {text!r}")

    return value


def _add_pattern_filter_arguments(
    parser: argparse.ArgumentParser, *, default_dp_mad_k: float | None
) -> None:
    parser.add_argument(
        '--dp-mad-k',
        type=_optional_positive_float,
        default=default_dp_mad_k,
        help=(
            'Drop patterns whose detector sums are more than this many median absolute '
            'deviations (raw, unscaled) from the median, or none to skip. A robust 5 sigma '
            'is 7.4.'
        ),
    )
    parser.add_argument(
        '--i0-mad-k',
        type=float,
        default=None,
        help=(
            'Drop patterns whose position-side I0 is more than this many MADs from the median. '
            'The beamline script uses 5.0. Fly scans only. Omit to skip. Ignored with '
            '--discard-i0.'
        ),
    )
    parser.add_argument(
        '--drop-leading-patterns',
        type=int,
        default=0,
        help='Drop this many patterns from the start of the probe path, after the MAD filters.',
    )
    parser.add_argument(
        '--drop-trailing-patterns',
        type=int,
        default=0,
        help='Drop this many patterns from the end of the probe path, after the MAD filters.',
    )
    parser.add_argument(
        '--drop-line-leading-patterns',
        type=int,
        default=0,
        help=(
            'Drop the patterns of the first this many columns of every scan line, where the '
            'stage is still accelerating. Needs a line-by-line raster.'
        ),
    )
    parser.add_argument(
        '--drop-line-trailing-patterns',
        type=int,
        default=0,
        help=(
            'Drop the patterns of the last this many columns of every scan line, as the '
            'probe positions record the line. Needs a line-by-line raster.'
        ),
    )


def _non_negative_float(text: str) -> float:
    value = float(text)

    if not value >= 0.0:
        raise argparse.ArgumentTypeError(f'expected a non-negative number, got {text!r}')

    return value


def _mad_bounds(values: RealArrayType, k: float) -> tuple[float, float]:
    """Symmetric MAD interval about the median, excluding non-positive values.

    Reproduces the beamline script's ``_mad_mask(x, k, require_positive=True)``, zero-MAD
    degenerate case included: ``get_bounds`` then returns an interval open on the upper
    side, so a constant trace keeps every positive point instead of rejecting all of them.
    """
    interval = compute_robust_statistics(values).get_bounds(k, require_positive=True)
    return interval.lower, interval.upper


def _select_patterns(
    logger: logging.Logger,
    assembled_data: AssembledDiffractionData,
    keep: BooleanArrayType,
    reason: str,
) -> AssembledDiffractionData:
    """Return the patterns `keep` selects, as a new AssembledDiffractionData.

    Patterns are dropped rather than positions. Dropping a position would not remove its
    pattern: `prepare_reconstruct_input` interpolates a pattern index that falls inside the
    position range but has no exact match, so the pattern would come back with a made-up
    coordinate instead of being discarded.
    """
    num_dropped = int((~keep).sum())

    if num_dropped == 0:
        logger.info('%s dropped no patterns.', reason)
        return assembled_data

    if not keep.any():
        raise ValueError(f'{reason} dropped every pattern. Loosen or remove the option.')

    logger.warning(
        '%s dropped %d of %d patterns (kept %d).',
        reason,
        num_dropped,
        keep.size,
        int(keep.sum()),
    )

    return AssembledDiffractionData(
        indexes=assembled_data.get_indexes()[keep],
        patterns=assembled_data.get_patterns()[keep],
        pixel_geometry=assembled_data.get_pixel_geometry(),
        bad_pixels=assembled_data.get_bad_pixels(),
        background=assembled_data.get_background(),
        flat_field=assembled_data.get_flat_field(),
    )


def _detector_sum_bounds(
    logger: logging.Logger,
    args: argparse.Namespace,
    raw_dataset: DiffractionDataset,
    pipeline: DiffractionPrepPipeline | None,
    bad_pixels: BadPixels | None,
    read_region: CropRegion | None,
    corrections: DetectorCorrections | None = None,
) -> tuple[int | None, int | None]:
    """Resolve the detector-sum window from --min-detector-sum and --dp-mad-k.

    The MAD bound needs the distribution before it can pick a threshold, so this makes a
    measuring pass with `compute_dataset_detector_sums` -- same crop, same pipeline, same
    processed bad-pixel mask as the assembler, and no assembled buffer. Whichever of the
    two options gives the tighter lower bound wins, so they compose rather than override.
    """
    lower = args.min_detector_sum
    upper: int | None = None

    if getattr(args, 'dp_mad_k', None) is None:
        return lower, upper

    logger.info('Measuring per-pattern detector sums for the --dp-mad-k window')
    measured = compute_dataset_detector_sums(
        raw_dataset,
        pipeline,
        bad_pixels=bad_pixels,
        read_region=read_region,
        corrections=corrections,
    )
    mad_lower, mad_upper = _mad_bounds(measured.detector_sums.astype(float), args.dp_mad_k)

    # The filter compares integer counts inclusively, so widen each bound outward to the
    # nearest integer; rounding inward would reject patterns the float interval admits.
    if math.isfinite(mad_lower):
        mad_lower_int = int(math.floor(mad_lower))
        lower = mad_lower_int if lower is None else max(lower, mad_lower_int)

    if math.isfinite(mad_upper):
        upper = int(math.ceil(mad_upper))

    logger.info(
        'Detector sums (median %.4g, MAD %.4g over %d patterns): keeping [%s, %s]',
        float(numpy.median(measured.detector_sums)),
        float(
            numpy.median(numpy.abs(measured.detector_sums - numpy.median(measured.detector_sums)))
        ),
        measured.detector_sums.size,
        lower,
        upper,
    )
    return lower, upper


def _reject_i0_outliers(
    logger: logging.Logger,
    assembled_data: AssembledDiffractionData,
    positions: ProbePositionSequence,
    mad_k: float,
) -> AssembledDiffractionData:
    """Drop patterns whose position-side I0 is a MAD outlier.

    I0 is recorded per position, not per pattern, so the rejection is expressed as a set of
    scan indexes and then applied to the patterns. Fly scans record it: the softGlueZynq
    stream reduces the I0 counter over each trigger group, while step-scan motor readbacks
    have no counter to reduce. Positions carry none when it was discarded or invalid.
    """
    counts = positions.get_i0()

    if counts is None:
        logger.warning('Ignoring --i0-mad-k: these positions carry no I0.')
        return assembled_data

    lower, upper = _mad_bounds(numpy.asarray(counts, dtype=float), mad_k)
    rejected = {
        int(position.index)
        for position, count in zip(positions, counts)
        if not lower <= float(count) <= upper
    }
    logger.info(
        'I0 (%d positions): keeping [%.6g, %.6g]; %d positions rejected',
        len(counts),
        lower,
        upper,
        len(rejected),
    )
    keep = numpy.array(
        [int(index) not in rejected for index in assembled_data.get_indexes()], dtype=bool
    )
    return _select_patterns(logger, assembled_data, keep, 'The --i0-mad-k filter')


def _trim_ends(
    logger: logging.Logger,
    assembled_data: AssembledDiffractionData,
    num_leading: int,
    num_trailing: int,
) -> AssembledDiffractionData:
    """Drop the first and last patterns of the probe path.

    The scanner takes a few stabilization patterns as the stage comes up to speed, and may
    take a shutter-close pattern at the end. This runs after the MAD filters, so the counts
    are of surviving patterns, matching the beamline script's ``_start_drop_mask`` applied
    to the combined keep mask.
    """
    num_patterns = assembled_data.get_num_patterns()

    if num_leading + num_trailing >= num_patterns:
        raise ValueError(
            f'Trimming {num_leading} leading and {num_trailing} trailing patterns would '
            f'consume all {num_patterns} of them.'
        )

    keep = numpy.ones(num_patterns, dtype=bool)

    if num_leading > 0:
        keep[:num_leading] = False

    if num_trailing > 0:
        keep[num_patterns - num_trailing :] = False

    return _select_patterns(logger, assembled_data, keep, 'The end trim')


def _trim_line_ends(
    logger: logging.Logger,
    assembled_data: AssembledDiffractionData,
    positions: ProbePositionSequence,
    num_leading: int,
    num_trailing: int,
) -> AssembledDiffractionData:
    """Drop the patterns of the first and last columns of every scan line.

    A fly scan's stage accelerates over the first points of each line, and with a gated
    detector those points are exposed for longer. Columns are read from line-major indexes,
    ``line * RASTER_LINE_INDEX_STRIDE + column``, and a line's last column is the last its
    probe positions record, so patterns already dropped by another filter do not move it. A
    line the positions do not record at all is dropped whole.
    """
    position_indexes = positions.get_indexes()

    if position_indexes.size == 0 or int(position_indexes.max()) < RASTER_LINE_INDEX_STRIDE:
        raise ValueError(
            'Per-line pattern drops need a line-by-line raster, whose probe positions are '
            'numbered line by line; these are numbered by running count.'
        )

    position_lines = position_indexes // RASTER_LINE_INDEX_STRIDE
    last_column = {
        int(line): int(position_indexes[position_lines == line].max() % RASTER_LINE_INDEX_STRIDE)
        for line in numpy.unique(position_lines)
    }
    indexes = assembled_data.get_indexes()
    columns = indexes % RASTER_LINE_INDEX_STRIDE
    lines = indexes // RASTER_LINE_INDEX_STRIDE
    upper = numpy.array([last_column.get(int(line), -1) for line in lines]) - num_trailing
    keep = (columns >= num_leading) & (columns <= upper)
    return _select_patterns(logger, assembled_data, keep, 'The per-line trim')


def _resolve_detector_pixel_size(
    logger: logging.Logger,
    args: argparse.Namespace,
    metadata: DiffractionMetadata,
    profile: InstrumentProfile,
) -> float:
    """The detector pitch, from the command line, the file, or an instrument default.

    Kept apart from the other two geometry values because the three instrument classes
    disagree about what to do when the file is silent: a layout that records no geometry at
    all offers an override, an instrument with a fixed detector carries a default, and
    everything else treats a missing pitch as an error rather than guessing one.
    """
    pixel_geometry = metadata.detector_pixel_geometry
    from_file = None if pixel_geometry is None else pixel_geometry.width_m

    if profile.offers_detector_pixel_size or profile.default_detector_pixel_size_m is not None:
        return resolve_quantity(
            logger,
            'Detector pixel size (m)',
            getattr(args, 'detector_pixel_size_m', None),
            from_file,
            profile.default_detector_pixel_size_m,
            '--detector-pixel-size-m',
        )

    if from_file is None:
        raise ValueError('The diffraction file records no detector pixel size!')

    logger.info('Detector pixel size (m): %g (from the diffraction file)', from_file)
    return from_file


def _warn_unused_probe_propagation(
    logger: logging.Logger, args: argparse.Namespace, source: str
) -> None:
    """Say so when the propagation knob was set but the probe did not come from the data.

    It applies to the back-propagated average pattern only, so with a zone-plate preset or
    a probe file it would otherwise be silently inert.
    """
    if args.probe_propagation_distance_m == 0.0:
        return

    # A zone-plate probe moves with the focus; a file-supplied one has no way to move, so
    # offering the focus there would be advice the user cannot take.
    remedy = (
        ' Use --focus-object-distance-m to move a zone-plate probe.'
        if source == '--fzp-preset'
        else ''
    )
    logger.warning(
        '--probe-propagation-distance-m %g is ignored: the initial probe came from %s.%s',
        args.probe_propagation_distance_m,
        source,
        remedy,
    )


def _resolve_initial_object(
    logger: logging.Logger,
    requested: InitialObject | None,
    profile: InstrumentProfile,
    defocus_method: DefocusMethod | None,
) -> InitialObject:
    """The --initial-object asked for, else the instrument's, else uniform under a window prior.

    STXM-DPC removes the probe's own phase gradient from every centroid, and a probe
    defocused to the window prior has a phase nothing measured: the correction, many times
    the sample's gradient, then swamps it. A uniform object starts the reconstruction from
    the mean transmission instead.
    """
    if requested is not None:
        return requested

    if (
        profile.default_initial_object is InitialObject.STXM_DPC
        and defocus_method is DefocusMethod.WINDOW
    ):
        logger.info(
            'The defocus is only the window prior, so the probe phase STXM-DPC corrects for '
            'is unknown; generating a uniform initial object. Pass --initial-object to choose.'
        )
        return InitialObject.UNIFORM

    return profile.default_initial_object


def _generate_initial_object(
    logger: logging.Logger,
    initial_object: InitialObject,
    object_geometry: ObjectGeometry,
    incident_beam: IncidentBeamEstimate,
    positions: ProbePositionSequence,
    probes: ProbeEnsemble,
    *,
    detector_extent: ImageExtent,
    exit_wave_propagation: ExitWavePropagation,
    scattering_geometry: ScatteringGeometry,
) -> Object:
    """The object the reconstruction starts from, scaled to the measured transmission.

    STXM-DPC reads the incident-beam estimate's uncorrected moments, each detector sum
    divided by the power the probe ensemble carries at its position, and the mean probe
    sets the region it is supported on; a change in the incident beam belongs to the
    probe, not the object, so the I0 the positions record is not applied. It needs Fraunhofer or
    Fresnel-transform propagation, and a forward geometry: off axis the positions are in the exit frame while the centroids
    are not. Where it cannot serve, or fails, the object is uniform. Either way it is not
    transparent but scaled to the mean transmission the patterns imply, so the exit wave
    predicts the detector sums recorded instead of the unobstructed beam; absorption
    belongs here rather than in the probe, which has to go on meaning the incident
    illumination that probe_photon_count states.
    """
    transmission = incident_beam.mean_amplitude_transmission

    if initial_object is InitialObject.STXM_DPC:
        if exit_wave_propagation.is_near_field:
            logger.info('STXM-DPC needs far-field data; generating a uniform initial object.')
        elif not scattering_geometry.is_forward:
            logger.info('STXM-DPC needs a forward geometry; generating a uniform initial object.')
        else:
            try:
                object_ = generate_stxm_dpc_object(
                    object_geometry,
                    STXMDPCSignals.from_moments(
                        normalize_by_probe_power(
                            incident_beam.uncorrected_moments, probes, list(positions)
                        )
                    ),
                    positions,
                    detector_extent=detector_extent,
                    probe=probes.get_mean_probe(),
                )
            except ValueError as exc:
                logger.warning('STXM-DPC failed (%s); generating a uniform initial object.', exc)
            else:
                logger.info('Generated the initial object by STXM-DPC')
                # STXM-DPC's modulus is a contrast map of mean one over its support.
                return Object(
                    array=object_.get_array() * transmission,
                    pixel_geometry=object_.get_pixel_geometry(),
                    center=object_.get_center(),
                )

    logger.info('Generated a uniform initial object')
    return generate_uniform_object(object_geometry, amplitude=transmission)


def _read_initial_probe(
    logger: logging.Logger, args: argparse.Namespace, registry: PluginRegistry
) -> ProbeEnsemble | None:
    """The --probe-file warm start, read ahead of the crop it may size, or None."""
    if args.probe_file is None:
        return None

    logger.info('Reading the initial probe from %s', args.probe_file)
    probe_reader = registry.probe_file_readers.get_strategy_by_name(args.probe_file_type)
    return probe_reader.read(args.probe_file)


def _get_probe_extent(probe: ProbeEnsemble) -> ImageExtent:
    height_px, width_px = probe.get_array().shape[-2:]
    return ImageExtent(width_px=width_px, height_px=height_px)


def _build_initial_probe(
    logger: logging.Logger,
    args: argparse.Namespace,
    registry: PluginRegistry,
    probe_from_file: ProbeEnsemble | None,
    probe_geometry: ProbeGeometry,
    moments: DiffractionMoments,
    *,
    detector_pixel_geometry: PixelGeometry,
    photon_wavelength_m: float,
    detector_distance_m: float,
    exit_wave_propagation: ExitWavePropagation,
    focus_object_distance_m: float,
    probe_photon_count: float,
    scattering_geometry: ScatteringGeometry,
) -> Probe:
    """The probe the reconstruction starts from: a warm start, a zone plate, or the data.

    A generated probe is normalized to *probe_photon_count*, so its array carries the
    photons the illumination delivers and is comparable with the patterns it will be
    refined against. A warm start is left at the intensity it was reconstructed at:
    rescaling it would decouple it from a matching object, because the data constrains
    the product of the two and not either alone.

    Off axis, a zone-plate probe describes the beam's cross section and is carried into
    the exit frame. A warm start and a probe estimated from the patterns are already in it.
    """
    if probe_from_file is not None:
        array = probe_from_file.get_mean_probe().get_array()

        # The warm-start probe must sit on the grid it will be refined on: the patterns,
        # times the binning factor. Omitting --crop-extent-px crops to it, so a mismatch
        # means an explicit or estimated extent disagreed with it.
        if array.shape[-2:] != (probe_geometry.height_px, probe_geometry.width_px):
            raise ValueError(
                f'Probe file extent {array.shape[-2]}x{array.shape[-1]} does not match the '
                f'probe grid {probe_geometry.height_px}x{probe_geometry.width_px}, the '
                'patterns times the simulated_intensity_binning_factor. Omit '
                '--crop-extent-px to crop to the probe file.'
            )

        _warn_unused_probe_propagation(logger, args, '--probe-file')
        return Probe(array=array, pixel_geometry=probe_geometry.get_pixel_geometry())

    if args.fzp_preset:
        _warn_unused_probe_propagation(logger, args, '--fzp-preset')
        logger.info('Simulating the initial probe from zone plate preset "%s"', args.fzp_preset)
        zone_plate = registry.fresnel_zone_plates.get_strategy_by_name(args.fzp_preset)
        zone_plate_probe = rescale_probe_intensity(
            to_reconstruction_frame(
                generate_fresnel_zone_plate_probe(
                    probe_geometry,
                    zone_plate,
                    photon_wavelength_m=photon_wavelength_m,
                    # The displacement the product states, in the probe's frame.
                    defocus_distance_m=-focus_object_distance_m,
                ),
                exit_wave_propagation=exit_wave_propagation,
                photon_wavelength_m=photon_wavelength_m,
                defocus_distance_m=-focus_object_distance_m,
            ),
            probe_photon_count,
        )
        return transform_probe_to_exit_frame(
            ProbeEnsemble.from_probe(zone_plate_probe),
            scattering_geometry,
            near_field=exit_wave_propagation.is_near_field,
        ).get_mean_probe()

    # No zone-plate preset was asked for, so the cold start comes from the data.
    return generate_average_pattern_initial_probe(
        logger,
        probe_geometry,
        moments,
        detector_pixel_geometry=detector_pixel_geometry,
        photon_wavelength_m=photon_wavelength_m,
        detector_distance_m=detector_distance_m,
        exit_wave_propagation=exit_wave_propagation,
        focus_object_distance_m=focus_object_distance_m,
        probe_photon_count=probe_photon_count,
        propagation_distance_m=args.probe_propagation_distance_m,
    )


def _write_prepared_directory(
    logger: logging.Logger,
    output_directory: Path,
    assembled_data: AssembledDiffractionData,
    product: Product,
    resolved: ResolvedReconstruction,
) -> None:
    """Write what a reconstruction starts from, so it can run later without the raw files.

    The product is written unpaired -- every position the file recorded, with its I0 --
    because pairing is deterministic and the reconstruction redoes it. It is still done
    once here so that patterns and positions that do not overlap fail now rather than in a
    queued job. A copy of the options is aligned against the paired product, which is the
    one that will run, so options the reconstruction would reject are rejected here as well;
    the document written is the unaligned one, since alignment happens again at run time.
    """
    product_file = StandardFileLayout.PRODUCT.path(output_directory)
    previous_products = sorted(output_directory.glob(f'{product_file.stem}*{product_file.suffix}'))

    if previous_products:
        logger.warning(
            'Overwriting %s with an initial product; %d product file(s) were already in %s, '
            'which looks like an earlier reconstruction.',
            product_file.name,
            len(previous_products),
            output_directory,
        )

    save_assembled_diffraction(logger, output_directory, assembled_data, skip=False)
    reconstruct_input = pair_patterns_with_positions(logger, assembled_data, product)

    if is_main_process():
        logger.info('Writing %s', product_file)
        save_product(product_file, product)

    check_ptychi_options(resolved, reconstruct_input.product)
    save_reconstruct_options(logger, resolved, output_directory)
    logger.info(
        'Prepared %s; reconstruct it with: ptychodus-reconstruct -i %s -o RESULT_DIR',
        output_directory,
        output_directory,
    )


def run_standard_reconstruction(profile: InstrumentProfile) -> ExitCode:
    """Reconstruct one scan of `profile`'s instrument, end to end.

    Parses the command line, assembles the dataset, builds an initial product and runs
    pty-chi to convergence, writing the standard layout into ``--output-directory``.
    With ``--prepare-only`` it stops ahead of pty-chi instead, and writes a prepared
    directory that ``ptychodus-reconstruct`` takes as its input.

    To reconstruct with something other than stock LSQML, pass a pty-chi options document
    with ``--options``; ``--print-options`` writes one, and any run leaves one behind in
    ``reconstruct_options.yaml``.
    """
    logger = logging.getLogger(profile.logger_name)
    parser = build_standard_parser(profile)
    args = parser.parse_args()

    if args.prepare_only and args.no_save_diffraction:
        parser.error('--prepare-only needs diffraction.h5; drop --no-save-diffraction.')

    if args.prepare_only and args.save_images:
        parser.error('--prepare-only reconstructs nothing to image; drop --save-images.')

    configure_logging(args)

    if not args.dry_run:
        open_action_log(
            args.output_directory, StandardFileLayout.RECONSTRUCT_LOG, rank=process_rank()
        )

    # Installed before the first long operation, so a cancel during the file reads is
    # already honored. Nothing earlier than this is interruptible. A run that only prepares
    # has no partial result worth stopping politely for, so there Ctrl-C keeps its default
    # and ends the process at once.
    cancellation = None if args.prepare_only else install_signal_handlers()

    registry = PluginRegistry.load_plugins()
    diffraction_reader = registry.diffraction_file_readers.get_strategy_by_name(
        profile.diffraction_reader
    )
    position_reader = registry.probe_position_file_readers.get_strategy_by_name(
        profile.position_reader
    )
    # Read first, because its extent is the crop when --crop-extent-px is omitted.
    probe_from_file = _read_initial_probe(logger, args, registry)

    logger.info(
        'Reading diffraction from %s as %s', args.diffraction_file, profile.diffraction_reader
    )
    raw_dataset = diffraction_reader.read(args.diffraction_file)
    metadata = raw_dataset.get_metadata()

    num_raw_patterns = sum(metadata.num_patterns_per_array)
    logger.info(
        'Series: %d array(s), %d pattern(s), detector %dx%d',
        len(metadata.num_patterns_per_array),
        num_raw_patterns,
        metadata.detector_extent.width_px,
        metadata.detector_extent.height_px,
    )

    detector_distance_m = resolve_quantity(
        logger,
        'Detector distance (m)',
        args.detector_distance_m,
        metadata.detector_distance_m,
        profile.default_detector_distance_m,
        '--detector-distance-m',
    )
    photon_energy_eV = resolve_quantity(  # noqa: N806
        logger,
        'Photon energy (eV)',
        args.photon_energy_eV,
        metadata.photon_energy_eV,
        None,
        '--photon-energy-eV',
    )
    exit_wave_propagation = resolve_flag(
        logger,
        'Exit-wave propagation',
        args.exit_wave_propagation,
        metadata.exit_wave_propagation,
        profile.default_exit_wave_propagation,
        '--exit-wave-propagation',
    )

    # Before the crop and the probe grid, which the binning factor sizes.
    try:
        resolved = resolve_ptychi_reconstruction(
            registry.reconstructor_libraries,
            args.options,
            exit_wave_propagation=exit_wave_propagation,
            num_sync_epochs=args.num_sync_epochs,
        )
    except OptionsError as exc:
        logger.error('%s', exc)
        return ExitCode.USAGE

    binning_factor = get_simulated_intensity_binning_factor(resolved)

    # The one statement of the defocus every model probe is built at, and in near field
    # the magnification besides. Near field needs it now, for the probe geometry;
    # Fraunhofer and the Fresnel transform estimate an unstated one once the object
    # geometry exists.
    stated_focus_object_distance_m = resolve_stated_focus_object_distance_m(
        logger, args.focus_object_distance_m, metadata.focus_object_distance_m
    )
    focus_object_distance_m = 0.0

    if exit_wave_propagation.is_near_field:
        try:
            focus_object_distance_m = require_near_field_focus_object_distance_m(
                stated_focus_object_distance_m, source='--focus-object-distance-m'
            )
        except ValueError as exc:
            parser.error(str(exc))
    elif stated_focus_object_distance_m is not None:
        focus_object_distance_m = stated_focus_object_distance_m
    detector_pixel_size_m = _resolve_detector_pixel_size(logger, args, metadata, profile)
    raw_pixel_geometry = PixelGeometry(
        width_m=detector_pixel_size_m, height_m=detector_pixel_size_m
    )

    bad_pixels: BadPixels | None = None
    corrections: DetectorCorrections | None = None
    pipeline: DiffractionPrepPipeline | None = None
    read_region: CropRegion | None = None
    lower_counts: int | None = None
    upper_counts: int | None = None

    if profile.conditions_patterns:
        if args.max_valid_count is not None:
            max_valid_count: int | None = args.max_valid_count
            invalid_source = '--max-valid-count'
        else:
            max_valid_count = invalid_count_threshold(
                metadata.pattern_dtype, profile.default_invalid_counts
            )
            invalid_source = (
                f"the instrument's {metadata.pattern_dtype} marker"
                if str(metadata.pattern_dtype) in profile.default_invalid_counts
                else f'the {metadata.pattern_dtype} maximum'
            )

        # One step, two consumers: the assembled patterns below and the mean pattern the beam
        # center is estimated from. Sharing the object is what keeps those two cuts identical.
        value_filter: FilterValuesStep | None = None

        if max_valid_count is not None:
            logger.info(
                'Zeroing pixels at or above %d as invalid (%s)', max_valid_count, invalid_source
            )
            value_filter = FilterValuesStep(lower_bound=0, upper_bound=max_valid_count)

        pipeline = None if value_filter is None else DiffractionPrepPipeline(steps=(value_filter,))

        if args.bad_pixels_file is not None:
            logger.info('Reading bad pixels from %s', args.bad_pixels_file)
            bad_pixels_reader = registry.bad_pixels_file_readers.get_strategy_by_name(
                args.bad_pixels_file_type
            )
            bad_pixels = bad_pixels_reader.read(args.bad_pixels_file)

        corrections = read_detector_corrections(registry, args, raw_dataset)
        read_region = resolve_crop_region(
            logger,
            raw_dataset,
            crop_extent_px=args.crop_extent_px,
            beam_center_x_px=args.beam_center_x_px,
            beam_center_y_px=args.beam_center_y_px,
            bad_pixels=bad_pixels,
            value_filter=value_filter,
            corrections=corrections,
            warm_start_extent=(
                None if probe_from_file is None else _get_probe_extent(probe_from_file)
            ),
            binning_factor=binning_factor,
        )
        lower_counts, upper_counts = _detector_sum_bounds(
            logger, args, raw_dataset, pipeline, bad_pixels, read_region, corrections
        )

    # A warm-start probe uses no focus, so none is estimated for it. Deciding before
    # assembly lets the patterns be binned for the parallax as they land.
    estimates_defocus = (
        not exit_wave_propagation.is_near_field
        and stated_focus_object_distance_m is None
        and probe_from_file is None
    )

    logger.info('Assembling diffraction patterns')
    # Accumulated as the arrays land, so the beam and defocus estimates below cost no
    # second pass.
    assembly_moments = AssemblyMomentAccumulator(
        binning=(
            BinningStep(bin_size_x=args.parallax_bin_size_px, bin_size_y=args.parallax_bin_size_px)
            if estimates_defocus
            else None
        )
    )

    if profile.conditions_patterns:
        assembled_data = assemble_dataset(
            raw_dataset,
            pipeline,
            bad_pixels=bad_pixels,
            raw_pixel_geometry=raw_pixel_geometry,
            read_region=read_region,
            corrections=corrections,
            detector_sum_lower_bound=lower_counts,
            detector_sum_upper_bound=upper_counts,
            on_array_assembled=assembly_moments.add_assembled,
        )
    else:
        assembled_data = assemble_dataset(
            raw_dataset,
            raw_pixel_geometry=raw_pixel_geometry,
            on_array_assembled=assembly_moments.add_assembled,
        )

    num_patterns = assembled_data.get_num_patterns()

    if num_patterns != num_raw_patterns:
        logger.warning(
            'Assembled %d of %d patterns; %d were filtered or failed to load.',
            num_patterns,
            num_raw_patterns,
            num_raw_patterns - num_patterns,
        )

    logger.info(
        'Reading probe positions from %s as %s', args.position_file, profile.position_reader
    )
    positions = position_reader.read(args.position_file)
    logger.info('Read %d probe positions', len(positions))

    if args.discard_i0 and positions.get_i0() is not None:
        logger.info('Discarding the I0 the probe positions carry (--discard-i0).')
        positions = positions.without_i0()

    if profile.offers_pattern_filters:
        # I0 lives on the positions, so its filter has to wait until they are read. The end
        # trim runs last so its counts are of patterns that survived both MAD filters.
        if args.i0_mad_k is not None:
            assembled_data = _reject_i0_outliers(logger, assembled_data, positions, args.i0_mad_k)

        if args.drop_line_leading_patterns > 0 or args.drop_line_trailing_patterns > 0:
            assembled_data = _trim_line_ends(
                logger,
                assembled_data,
                positions,
                args.drop_line_leading_patterns,
                args.drop_line_trailing_patterns,
            )

        if args.drop_leading_patterns > 0 or args.drop_trailing_patterns > 0:
            assembled_data = _trim_ends(
                logger, assembled_data, args.drop_leading_patterns, args.drop_trailing_patterns
            )

        num_patterns = assembled_data.get_num_patterns()

    # After the filters, which read the positions' I0 in whatever frame they arrive in.
    scattering_geometry = _resolve_scattering_geometry(
        logger, args, metadata.scattering_geometry, profile
    )
    exit_transform = resolve_exit_frame_transform(
        scattering_geometry, near_field=exit_wave_propagation.is_near_field
    )

    if exit_transform != AffineTransform.create_identity():
        positions = ProbePositionSequence(
            list(transform_probe_positions(positions, exit_transform))
        )

    photon_wavelength_m = energy_eV_to_wavelength_m(photon_energy_eV)
    # Keyed off the declaration rather than off a magnification of one: a near-field
    # scan with no focusing optic is a parallel beam at M = 1, and sampling that through
    # the Fraunhofer relation would still be wrong. Fraunhofer and the Fresnel transform
    # ignore the magnification, which cancels in their Fourier relation.
    magnification = compute_magnification(detector_distance_m, focus_object_distance_m)

    if exit_wave_propagation.is_near_field:
        logger.info('Magnification: %g', magnification)

    # The pattern grid, which the defocus estimates bin against, and the wave grid the
    # probe is built on, the binning factor times finer.
    pattern_probe_geometry, probe_geometry = (
        ProbeGeometry.from_detector(
            assembled_data.get_pixel_geometry(),
            assembled_data.get_image_extent(),
            exit_wave_propagation=exit_wave_propagation,
            wavelength_m=photon_wavelength_m,
            detector_distance_m=detector_distance_m,
            magnification=magnification,
            binning_factor=factor,
        )
        for factor in (1, binning_factor)
    )

    if binning_factor > 1:
        logger.info(
            'Probe geometry: %s, simulated_intensity_binning_factor %d',
            probe_geometry,
            binning_factor,
        )
    else:
        logger.info('Probe geometry: %s', probe_geometry)
    _log_scattering_geometry(logger, scattering_geometry, exit_transform, probe_geometry)

    # Resolved before the probe is built, because a generated probe is normalized to it.
    incident_beam = estimate_incident_beam_from_assembled_data(
        assembled_data,
        positions,
        assembly_moments=assembly_moments,
        i0_photons_per_count=args.i0_photons_per_count,
    )
    probe_photon_count_override = getattr(args, 'probe_photon_count', None)
    probe_photon_count = (
        incident_beam.incident_photon_count
        if probe_photon_count_override is None
        else float(probe_photon_count_override)
    )

    object_geometry = compute_object_geometry(
        positions, probe_geometry, padding_px=args.object_padding_px
    )
    logger.info('Object geometry: %s', object_geometry)

    defocus_method: DefocusMethod | None = None

    if estimates_defocus:
        focus_object_distance_m, defocus_method = estimate_focus_object_distance_m(
            logger,
            assembled_data,
            positions,
            object_geometry,
            pattern_probe_geometry,
            photon_wavelength_m=photon_wavelength_m,
            detector_distance_m=detector_distance_m,
            source='--focus-object-distance-m',
            i0_photons_per_count=args.i0_photons_per_count,
            bin_size_px=args.parallax_bin_size_px,
            minimum_significance=args.parallax_min_significance,
            minimum_defocus_dof=args.parallax_min_defocus_dof,
            autofocus=args.defocus_estimate == 'autofocus',
            moments=incident_beam.moments,
            window_geometry=probe_geometry,
        )
        # The binned patterns served only the estimate; they need not outlive it.
        incident_beam = replace(
            incident_beam, moments=incident_beam.moments.without_binned_patterns()
        )
    elif not exit_wave_propagation.is_near_field and stated_focus_object_distance_m is None:
        logger.info('The focus is not estimated for the --probe-file warm start; it is zero.')

    rng = numpy.random.default_rng(args.seed)
    probe = _build_initial_probe(
        logger,
        args,
        registry,
        probe_from_file,
        probe_geometry,
        incident_beam.moments,
        detector_pixel_geometry=assembled_data.get_pixel_geometry(),
        photon_wavelength_m=photon_wavelength_m,
        detector_distance_m=detector_distance_m,
        exit_wave_propagation=exit_wave_propagation,
        focus_object_distance_m=focus_object_distance_m,
        probe_photon_count=probe_photon_count,
        scattering_geometry=scattering_geometry,
    )

    if args.num_probe_modes > 1:
        probe = generate_incoherent_probe_modes(probe, args.num_probe_modes)

    probe_ensemble: ProbeEnsemble = generate_coherent_probe_modes(
        rng,
        probe,
        num_cmodes=args.num_opr_modes,
        num_positions=len(positions),
    )
    logger.info('Probe: %s', probe_ensemble.get_array().shape)

    object_ = _generate_initial_object(
        logger,
        _resolve_initial_object(logger, args.initial_object, profile, defocus_method),
        object_geometry,
        incident_beam,
        positions,
        probe_ensemble,
        detector_extent=assembled_data.get_image_extent(),
        exit_wave_propagation=exit_wave_propagation,
        scattering_geometry=scattering_geometry,
    )

    product = Product(
        metadata=ProductMetadata(
            name=profile.product_name,
            comments=f'Reconstructed from {args.diffraction_file.name}',
            detector_distance_m=detector_distance_m,
            focus_object_distance_m=focus_object_distance_m,
            exit_wave_propagation=exit_wave_propagation,
            photon_energy_eV=photon_energy_eV,
            probe_photon_count=probe_photon_count,
            exposure_time_s=float(metadata.exposure_time_s or 0.0),
            mass_attenuation_m2_per_kg=0.0,
            tomography_angle_deg=(
                0.0 if args.tomography_angle_deg is None else float(args.tomography_angle_deg)
            ),
            i0_photons_per_count=args.i0_photons_per_count,
            scattering_geometry=scattering_geometry,
        ),
        probe_positions=positions,
        probes=probe_ensemble,
        object_=object_,
        losses=[],
    )

    output_directory = args.output_directory
    diffraction_file = StandardFileLayout.DIFFRACTION.path(output_directory)
    product_file = StandardFileLayout.PRODUCT.path(output_directory)

    if args.prepare_only:
        _write_prepared_directory(logger, output_directory, assembled_data, product, resolved)
        return ExitCode.SUCCESS

    if args.dry_run:
        logger.info(
            'Dry run: %d patterns, %s %s, probe %s, object %s.',
            num_patterns,
            resolved.library,
            resolved.reconstructor.name,
            probe_ensemble.get_array().shape,
            object_.get_array().shape,
        )
        logger.info('Would write %s', product_file)

        if not args.no_save_diffraction:
            logger.info('Would write %s', diffraction_file)

        logger.info('Would write %s', StandardFileLayout.RECONSTRUCT_OPTIONS.path(output_directory))

        if args.save_images:
            logger.info('Would write %s', StandardFileLayout.IMAGES.path(output_directory))

        logger.info('Nothing written.')
        return ExitCode.SUCCESS

    # Narrowed for the checker: only --prepare-only skips the handlers, and it returned above.
    assert cancellation is not None

    save_assembled_diffraction(
        logger, output_directory, assembled_data, skip=args.no_save_diffraction
    )
    reconstruct_input = pair_patterns_with_positions(logger, assembled_data, product)
    run_reconstruction(
        logger,
        resolved,
        reconstruct_input,
        output_directory,
        cancellation=cancellation,
        save_images=args.save_images,
    )
    return ExitCode.CANCELLED if cancellation.is_cancelled else ExitCode.SUCCESS
