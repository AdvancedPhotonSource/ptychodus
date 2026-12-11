"""Reconstruct one LamNI projection into its own standard-layout directory.

Split from the driver because this is the half that pulls in a GPU stack, and it must not
be imported until the process that will run it has chosen its device. The driver plans a
run without importing any of this; a worker imports it only after setting
``CUDA_VISIBLE_DEVICES``.

Everything a scan produces is written here, into that scan's own directory. Nothing is
written above it. That is what lets scans run concurrently without coordinating: they
share no output path, so the usual single-writer rules have nothing to protect.
"""

from __future__ import annotations

import math
import logging
from dataclasses import dataclass, replace
from pathlib import Path

import numpy
import yaml

from ptychodus.api.affine import AffineFitResult, estimate_refinement_affine
from ptychodus.api.accumulate import AssemblyMomentAccumulator, DiffractionMoments
from ptychodus.api.assemble import assemble_dataset
from ptychodus.api.constants import energy_eV_to_wavelength_m
from ptychodus.api.diffraction import BadPixels, CropRegion
from ptychodus.api.geometry import PixelGeometry
from ptychodus.api.io import StandardFileLayout, save_product
from ptychodus.api.propagate import ExitWavePropagation, compute_magnification
from ptychodus.api.object import (
    Object,
    ObjectGeometry,
    compute_object_geometry,
    compute_uniform_layer_spacing_m,
    resample_object_layers,
    resample_object_to_pixel_size,
)
from ptychodus.api.plugins import PluginRegistry
from ptychodus.api.preprocess.diffraction import (
    BinningStep,
    DiffractionPrepPipeline,
    FilterValuesStep,
)
from ptychodus.api.probe import ProbeGeometry, ProbeEnsemble, fit_probe_ensemble
from ptychodus.api.probe_positions import ProbePositionSequence
from ptychodus.api.product import Product, ProductMetadata
from ptychodus.api.reconstruct import prepare_reconstruct_input
from ptychodus.api.simulate.object import generate_layers, generate_uniform_object
from ptychodus.api.simulate.probe import (
    generate_coherent_probe_modes,
    generate_fresnel_zone_plate_probe,
    generate_incoherent_probe_modes,
    to_reconstruction_frame,
)
from ptychodus.cli._batch_lamni_settings import BatchSettings
from ptychodus.plugins.aps31id_lamni.diffraction_file import LamNIDiffractionFileReader
from ptychodus.cli import CancellationToken
from ptychodus.cli._reconstruct_common import (
    estimate_incident_beam_from_assembled_data,
    generate_average_pattern_initial_probe,
    get_simulated_intensity_binning_factor,
    invalid_count_threshold,
    resolve_flag,
    estimate_focus_object_distance_m,
    require_near_field_focus_object_distance_m,
    resolve_stated_focus_object_distance_m,
    resolve_quantity,
    ResolvedReconstruction,
    run_reconstruction,
    save_assembled_diffraction,
)

__all__ = ['ScanRequest', 'reconstruct_one_scan', 'write_affine_fit']

logger = logging.getLogger('reconstruct_batch_lamni')

DIFFRACTION_READER = 'APS_LamNI'
POSITION_READER = 'APS_LamNI'


@dataclass(frozen=True)
class ScanRequest:
    """One scan's identity, as the scan table recorded it."""

    scan_no: int
    label: str
    encoder_angle_deg: float
    text: str


def write_affine_fit(file_path: Path, result: AffineFitResult) -> None:
    """Record the transform fitted from this scan's own measured and refined positions."""
    components = result.components
    transform = result.linear_transform
    payload = {
        'scale': components.scale,
        'asymmetry': components.asymmetry,
        'rotation_deg': math.degrees(components.rotation_rad),
        'shear_deg': math.degrees(components.shear_rad),
        'rms_residual_m': result.rms_residual_m,
        'linear_transform': [
            [transform.a00, transform.a01, transform.a02],
            [transform.a10, transform.a11, transform.a12],
        ],
        'pairs': [
            {
                'translation_x_m': pair.translation_x_m,
                'translation_y_m': pair.translation_y_m,
                'num_points': pair.num_points,
                'num_inliers': pair.num_inliers,
                'rms_residual_m': pair.rms_residual_m,
            }
            for pair in result.pairs
        ],
    }
    file_path.parent.mkdir(parents=True, exist_ok=True)
    # sort_keys=False: the payload is ordered to be read, coarsest description first.
    file_path.write_text(yaml.safe_dump(payload, sort_keys=False))


def _estimate_and_write_affine_fit(
    output_directory: Path,
    measured: ProbePositionSequence,
    reconstructed: ProbePositionSequence,
    *,
    object_pixel_size_m: float,
    seed: int,
    min_refinement_px: float = 0.01,
) -> None:
    """Fit this scan's own affine transform, if its positions were refined at all.

    Deliberately a single-scan fit, which is the noisy one: ``estimate_affine_transform``
    exists to pool several scans against one shared linear part, and a lone pair gives up
    that averaging. These files are the per-scan inputs to such a pooled fit, not a
    scanner calibration on their own.

    A failure here must not cost a finished reconstruction, so every way the fit can
    refuse is dropped, and ``product.h5`` is already on disk by this point. Displacements
    up to `min_refinement_px` object pixels count as no refinement.
    """
    fit = estimate_refinement_affine(
        measured,
        reconstructed,
        min_refinement_m=min_refinement_px * object_pixel_size_m,
        rng=numpy.random.default_rng(seed),
    )

    if fit is None:
        return

    affine_file = output_directory / 'affine_fit.yaml'
    logger.info('Writing %s', affine_file)
    write_affine_fit(affine_file, fit)


def _build_initial_probe(
    settings: BatchSettings,
    registry: PluginRegistry,
    probe_geometry: ProbeGeometry,
    moments: DiffractionMoments,
    *,
    detector_pixel_geometry: PixelGeometry,
    photon_wavelength_m: float,
    detector_distance_m: float,
    num_positions: int,
    rng: numpy.random.Generator,
    exit_wave_propagation: ExitWavePropagation,
    focus_object_distance_m: float,
    probe_photon_count: float,
) -> ProbeEnsemble:
    """The initial probe: generated from the scan's mean pattern or from the zone-plate
    preset, or read from one file shared by every scan."""
    initial = settings.initial_probe

    if initial.probe_source == 'average_pattern':
        probes = ProbeEnsemble.from_probe(
            generate_average_pattern_initial_probe(
                logger,
                probe_geometry,
                moments,
                detector_pixel_geometry=detector_pixel_geometry,
                photon_wavelength_m=photon_wavelength_m,
                detector_distance_m=detector_distance_m,
                exit_wave_propagation=exit_wave_propagation,
                focus_object_distance_m=focus_object_distance_m,
                probe_photon_count=probe_photon_count,
            )
        )
    elif initial.probe_source == 'simulated':
        preset = initial.simulated_probe.fzp_preset
        logger.info('Simulating the initial probe from zone plate preset "%s"', preset)
        zone_plate = registry.fresnel_zone_plates.get_strategy_by_name(preset)
        probes = ProbeEnsemble(
            array=to_reconstruction_frame(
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
            ).get_array(),
            opr_weights=None,
            pixel_geometry=probe_geometry.get_pixel_geometry(),
        )
    else:
        file_path = initial.probe_from_file.file_path
        assert file_path is not None  # the settings model requires it for "file"
        logger.info('Reading the initial probe from %s', file_path)
        reader = registry.probe_file_readers.get_strategy_by_name(initial.probe_from_file.file_type)

        # Fitted to *this* scan's geometry rather than once for the run: the probe pitch
        # follows the wavelength and detector distance, and both are resolved per scan.
        # A no-op whenever they agree, and it is what lets a warm start come from a
        # reconstruction done at a different resolution or on a different crop.
        probes = fit_probe_ensemble(reader.read(file_path), probe_geometry)

    probe = probes.get_mean_probe()

    # Only ever grows the stack. A file carrying more modes than were asked for keeps
    # them, because discarding reconstructed modes is the worse of the two surprises.
    if initial.num_probe_modes > 1 and probe.get_array().shape[0] < initial.num_probe_modes:
        probe = generate_incoherent_probe_modes(probe, initial.num_probe_modes)

    return generate_coherent_probe_modes(
        rng,
        probe,
        num_cmodes=initial.num_opr_modes,
        num_positions=num_positions,
    )


def _build_initial_object(
    settings: BatchSettings,
    registry: PluginRegistry,
    object_geometry: ObjectGeometry,
    mean_amplitude_transmission: float,
) -> Object:
    """The starting object: uniformly absorbing, or one file shared by every scan.

    Either is resliced onto the requested layers with the layer product preserved, so the
    whole stack transmits what the patterns imply, or what the warm start was
    reconstructed with, however many layers it is split into.
    """
    initial = settings.initial_object
    layer_spacing_m = compute_uniform_layer_spacing_m(
        initial.total_thickness_m or 0.0, initial.num_layers
    )

    if initial.object_source == 'simulated':
        # Uniform and zero phase: a guess that asserts no structure, but carries the
        # mean transmission the patterns imply so the exit wave predicts their detector sums.
        uniform = generate_uniform_object(object_geometry, amplitude=mean_amplitude_transmission)
        return generate_layers(uniform, layer_spacing_m)

    file_path = initial.object_from_file.file_path
    assert file_path is not None  # the settings model requires it for "file"
    logger.info('Reading the initial object from %s', file_path)
    reader = registry.object_file_readers.get_strategy_by_name(initial.object_from_file.file_type)
    source = reader.read(file_path)

    # A file recording its own sampling, center and depths keeps them, so each can be
    # reconciled below; one recording none is taken to be sampled the way this scan is,
    # its layers spread over the depth this run asked for.
    try:
        source_pixel_geometry = source.get_pixel_geometry()
    except ValueError:
        source_pixel_geometry = object_geometry.get_pixel_geometry()

    try:
        source_center = source.get_center()
    except ValueError:
        source_center = object_geometry.get_center()

    source_layer_spacing_m = (
        list(source.layer_spacing_m)
        if source.get_total_thickness_m() > 0.0
        else compute_uniform_layer_spacing_m(initial.total_thickness_m or 0.0, source.num_layers)
    )

    object_ = Object(
        array=source.get_array(),
        pixel_geometry=source_pixel_geometry,
        center=source_center,
        layer_spacing_m=source_layer_spacing_m,
    )
    object_ = resample_object_to_pixel_size(object_, object_geometry.get_pixel_geometry())

    # Unwrapped, since a reconstructed phase may wrap and dividing a wrapped phase among
    # new layers would hand each a fraction of every 2 pi jump. A file already on the
    # requested grid is returned as it is.
    return resample_object_layers(object_, layer_spacing_m, unwrap_phase_rad=True)


def reconstruct_one_scan(
    settings: BatchSettings,
    settings_text: str,
    registry: PluginRegistry,
    request: ScanRequest,
    resolved: ResolvedReconstruction,
    *,
    read_region: CropRegion | None,
    bad_pixels: BadPixels | None,
    cancellation: CancellationToken,
) -> bool:
    """Reconstruct one projection. Returns False when it was cancelled before finishing."""
    output_directory = settings.output_directory(request.scan_no)
    diffraction_file_path = settings.diffraction_file(request.scan_no)
    position_file_path = settings.position_file(request.scan_no)

    diffraction_reader = registry.diffraction_file_readers.get_strategy_by_name(DIFFRACTION_READER)
    position_reader = registry.probe_position_file_readers.get_strategy_by_name(POSITION_READER)

    logger.info('Reading diffraction from %s', diffraction_file_path)
    raw_dataset = diffraction_reader.read(diffraction_file_path)
    metadata = raw_dataset.get_metadata()
    overrides = settings.metadata_overrides

    detector_distance_m = resolve_quantity(
        logger,
        'Detector distance (m)',
        overrides.detector_distance_m,
        metadata.detector_distance_m,
        None,
        'metadata_overrides.detector_distance_m',
        level=logging.DEBUG,
    )
    photon_energy_eV = resolve_quantity(  # noqa: N806
        logger,
        'Photon energy (eV)',
        overrides.probe_energy_eV,
        metadata.photon_energy_eV,
        None,
        'metadata_overrides.probe_energy_eV',
        level=logging.DEBUG,
    )

    exit_wave_propagation = resolve_flag(
        logger,
        'Exit-wave propagation',
        overrides.exit_wave_propagation,
        metadata.exit_wave_propagation,
        ExitWavePropagation.FRAUNHOFER,
        'metadata_overrides.exit_wave_propagation',
        level=logging.DEBUG,
    )
    # The one statement of the defocus. Near field needs it now, for the probe geometry;
    # Fraunhofer and the Fresnel transform estimate an unstated one per scan, so a
    # drifting defocus is followed.
    focus_source = 'metadata_overrides.focus_object_distance_m'
    stated_focus_object_distance_m = resolve_stated_focus_object_distance_m(
        logger,
        overrides.focus_object_distance_m,
        metadata.focus_object_distance_m,
        source=focus_source,
        level=logging.DEBUG,
    )
    focus_object_distance_m = 0.0

    if exit_wave_propagation.is_near_field:
        focus_object_distance_m = require_near_field_focus_object_distance_m(
            stated_focus_object_distance_m, source=focus_source
        )
    elif stated_focus_object_distance_m is not None:
        focus_object_distance_m = stated_focus_object_distance_m

    if metadata.detector_pixel_geometry is None:
        raise ValueError('The diffraction file records no detector pixel size!')

    detector_pixel_size_m = metadata.detector_pixel_geometry.width_m
    logger.debug('Detector pixel size (m): %g (from the diffraction file)', detector_pixel_size_m)
    raw_pixel_geometry = PixelGeometry(
        width_m=detector_pixel_size_m, height_m=detector_pixel_size_m
    )

    max_valid_count = (
        invalid_count_threshold(metadata.pattern_dtype, LamNIDiffractionFileReader.INVALID_COUNTS)
        if settings.diffraction.max_valid_count is None
        else settings.diffraction.max_valid_count
    )
    pipeline = (
        None
        if max_valid_count is None
        else DiffractionPrepPipeline(
            steps=(FilterValuesStep(lower_bound=0, upper_bound=max_valid_count),)
        )
    )

    # A probe read from a file uses no focus, so none is estimated for it. Deciding before
    # assembly lets the patterns be binned for the parallax as they land.
    estimates_defocus = (
        not exit_wave_propagation.is_near_field
        and stated_focus_object_distance_m is None
        and settings.initial_probe.probe_source != 'file'
    )
    # Accumulated as the arrays land, so the beam and defocus estimates below cost no
    # second pass.
    assembly_moments = AssemblyMomentAccumulator(
        binning=BinningStep(bin_size_x=4, bin_size_y=4) if estimates_defocus else None
    )
    assembled_data = assemble_dataset(
        raw_dataset,
        pipeline,
        bad_pixels=bad_pixels,
        raw_pixel_geometry=raw_pixel_geometry,
        read_region=read_region,
        detector_sum_lower_bound=settings.diffraction.min_total_counts,
        on_array_assembled=assembly_moments.add_assembled,
    )
    num_patterns = assembled_data.get_num_patterns()
    num_raw_patterns = sum(metadata.num_patterns_per_array)

    if num_patterns != num_raw_patterns:
        logger.warning(
            'Assembled %d of %d patterns; %d were filtered or failed to load.',
            num_patterns,
            num_raw_patterns,
            num_raw_patterns - num_patterns,
        )

    save_assembled_diffraction(
        logger, output_directory, assembled_data, skip=not settings.misc.save_diffraction
    )

    measured_positions = position_reader.read(position_file_path)
    logger.info('Read %d probe positions from %s', len(measured_positions), position_file_path)

    transform = settings.positions.get_transform()

    if transform is None:
        positions = measured_positions
    else:
        from ptychodus.api.affine import transform_probe_positions

        positions = ProbePositionSequence(
            [*transform_probe_positions(measured_positions, transform)]
        )

    photon_wavelength_m = energy_eV_to_wavelength_m(photon_energy_eV)
    magnification = compute_magnification(detector_distance_m, focus_object_distance_m)

    if exit_wave_propagation.is_near_field:
        logger.debug('Magnification: %g', magnification)

    # The pattern grid, which the defocus estimate bins against, and the wave grid the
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
        for factor in (1, get_simulated_intensity_binning_factor(resolved))
    )

    object_geometry = compute_object_geometry(
        positions, probe_geometry, padding_px=settings.initial_object.object_padding_px
    )

    incident_beam = estimate_incident_beam_from_assembled_data(
        assembled_data, positions, assembly_moments=assembly_moments
    )

    if estimates_defocus:
        focus_object_distance_m, _ = estimate_focus_object_distance_m(
            logger,
            assembled_data,
            positions,
            object_geometry,
            pattern_probe_geometry,
            photon_wavelength_m=photon_wavelength_m,
            detector_distance_m=detector_distance_m,
            source=focus_source,
            moments=incident_beam.moments,
            window_geometry=probe_geometry,
        )
        # The binned patterns served only the estimate; they need not outlive it.
        incident_beam = replace(
            incident_beam, moments=incident_beam.moments.without_binned_patterns()
        )
    probe_photon_count = (
        incident_beam.incident_photon_count
        if overrides.probe_photon_count is None
        else overrides.probe_photon_count
    )
    rng = numpy.random.default_rng(settings.misc.seed)
    probe_ensemble = _build_initial_probe(
        settings,
        registry,
        probe_geometry,
        incident_beam.moments,
        detector_pixel_geometry=assembled_data.get_pixel_geometry(),
        photon_wavelength_m=photon_wavelength_m,
        detector_distance_m=detector_distance_m,
        num_positions=len(positions),
        rng=rng,
        exit_wave_propagation=exit_wave_propagation,
        focus_object_distance_m=focus_object_distance_m,
        probe_photon_count=probe_photon_count,
    )
    object_ = _build_initial_object(
        settings,
        registry,
        object_geometry,
        incident_beam.mean_amplitude_transmission,
    )
    logger.info('Object geometry: %d layer(s)', object_.num_layers)

    tomography_angle_deg = (
        request.encoder_angle_deg
        if overrides.tomography_angle_deg is None
        else overrides.tomography_angle_deg
    )

    product = Product(
        metadata=ProductMetadata(
            name=f'scan{request.scan_no:05d}_{request.label}',
            comments=request.text,
            detector_distance_m=detector_distance_m,
            focus_object_distance_m=focus_object_distance_m,
            exit_wave_propagation=exit_wave_propagation,
            photon_energy_eV=photon_energy_eV,
            probe_photon_count=probe_photon_count,
            exposure_time_s=float(metadata.exposure_time_s or 0.0),
            mass_attenuation_m2_per_kg=0.0,
            tomography_angle_deg=tomography_angle_deg,
        ),
        probe_positions=positions,
        probes=probe_ensemble,
        object_=object_,
        losses=[],
    )

    reconstruct_input = prepare_reconstruct_input(assembled_data, product)

    if settings.misc.save_input_product:
        input_file = output_directory / 'input_product.h5'
        logger.info('Writing %s', input_file)
        save_product(input_file, reconstruct_input.product)

    settings_file = output_directory / 'batch_settings.yaml'
    logger.info('Writing %s', settings_file)
    settings_file.write_text(settings_text)

    final_product = run_reconstruction(
        logger,
        resolved,
        reconstruct_input,
        output_directory,
        cancellation=cancellation,
        save_images=settings.misc.save_images,
    )

    if final_product is None:
        return False

    _estimate_and_write_affine_fit(
        output_directory,
        # The measured positions as the reconstruction saw them: pattern-paired, so they
        # index-match the refined positions coming back out.
        reconstruct_input.product.probe_positions,
        final_product.probe_positions,
        object_pixel_size_m=min(
            final_product.object_.get_pixel_geometry().width_m,
            final_product.object_.get_pixel_geometry().height_m,
        ),
        seed=settings.misc.seed,
    )
    return True


def product_exists(settings: BatchSettings, scan_no: int) -> bool:
    """Whether this scan already has a final product, for a resumed run."""
    return StandardFileLayout.PRODUCT.path(settings.output_directory(scan_no)).is_file()
