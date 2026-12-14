"""Unit tests for the parallax between bright-field images: the defocus, and the orientation.

Every scan is simulated by the far-field forward model, with a probe whose far field is a
uniform disk, propagated from its focus by the defocus under test. The sign of the
estimate is therefore pinned against that model rather than derived.

Behaviors verified:
  - a defocus beyond the depth of focus is recovered with its sign, pairing patterns
    with positions by index rather than by order
  - the depth of focus is the disk's ``lambda / NA**2 = 1 / (lambda * q_max**2)``, and
    the Fresnel number is the defocus in units of it
  - a probe at focus and a featureless sample are not resolved, and the depth-of-focus
    threshold is what rejects the probe at focus
  - too few bright-field bins give None; moments without binned patterns, or frames
    that do not match the probe, are rejected
  - the eight detector orientations: each map is what its prep steps do to a pixel, and
    a half turn is negation
  - the matrix fit names the orientation of patterns flipped or transposed after
    simulation -- the positive-defocus reading's steps restore them exactly -- tells a
    reflection apart, and reads a rotated scan as a position correction that, applied,
    leaves no rotation on a refit
"""

from collections.abc import Callable
from functools import cache
import math

import numpy
import pytest

from parallax_scan_fixtures import (
    DEPTH_OF_FOCUS_M,
    METADATA,
    OBJECT_GEOMETRY,
    PIXEL_GEOMETRY,
    PIXEL_SIZE_M,
    PROBE_GEOMETRY,
    WAVELENGTH_M,
    accumulate_scan,
    make_positions,
    make_probe,
    make_transmission,
    simulate_scan,
)
from ptychodus.api.accumulate import DiffractionMoments, compute_diffraction_moments
from ptychodus.api.affine import AffineTransform
from ptychodus.api.defocus import (
    DefocusMethod,
    ParallaxEstimate,
    estimate_defocus_from_assembled_data,
    estimate_defocus_from_parallax,
)
from ptychodus.api.parallax import (
    DetectorOrientation,
    ParallaxTransform,
    compute_geometry_mismatch,
    estimate_parallax_transform,
)
from ptychodus.api.preprocess.diffraction import BinningStep, DiffractionPrepPipeline
from ptychodus.api.object import Object, ObjectCenter
from ptychodus.api.probe import ProbeEnsemble, ProbeGeometry
from ptychodus.api.probe_positions import ProbePosition, ProbePositionSequence
from ptychodus.api.product import Product
from ptychodus.api.scattering.frame import compute_exit_frame_transform
from ptychodus.api.scattering.geometry import ScatteringGeometry
from ptychodus.model.diffraction.prep_pipeline import PrepPipelineBuilder
from ptychodus.model.diffraction.settings import DiffractionSettings
from ptychodus.model.settings import SettingsRegistry
from ptychodus.api.simulate.diffraction import generate_scattering_data


def _estimate(
    moments: DiffractionMoments, positions: list[ProbePosition] | None = None
) -> ParallaxEstimate | None:
    return estimate_defocus_from_parallax(
        moments,
        ProbePositionSequence(make_positions() if positions is None else positions),
        OBJECT_GEOMETRY,
        PROBE_GEOMETRY,
        photon_wavelength_m=WAVELENGTH_M,
    )


@pytest.mark.parametrize('defocus_m', [2.0e-3, -2.0e-3])
def test_a_defocus_is_recovered_with_its_sign(defocus_m: float) -> None:
    # Reversed, so pairing by order rather than by index would scramble the images.
    estimate = _estimate(accumulate_scan(defocus_m), make_positions()[::-1])

    assert estimate is not None
    # Measured within 4% at +-2 mm on this scan.
    assert estimate.defocus_distance_m == pytest.approx(defocus_m, rel=0.06)
    assert estimate.is_resolved()


def test_the_assembled_data_estimate_is_the_binned_moments_estimate() -> None:
    """One pass from the assembled patterns measures what their binned moments do."""
    defocus_m = 2.0e-3
    expected = _estimate(accumulate_scan(defocus_m, bin_size_px=2))

    estimate = estimate_defocus_from_assembled_data(
        simulate_scan(defocus_m),
        ProbePositionSequence(make_positions()),
        OBJECT_GEOMETRY,
        PROBE_GEOMETRY,
        photon_wavelength_m=WAVELENGTH_M,
        detector_distance_m=METADATA.detector_distance_m,
        bin_size_px=2,
    )

    assert estimate is not None and estimate.parallax is not None and expected is not None
    assert estimate.parallax.defocus_distance_m == pytest.approx(expected.defocus_distance_m)
    assert estimate.parallax.standard_error_m == pytest.approx(expected.standard_error_m)
    assert estimate.method is DefocusMethod.PARALLAX
    assert estimate.defocus_distance_m == pytest.approx(expected.defocus_distance_m)


def _estimate_capped(defocus_m: float, **kwargs: int) -> ParallaxEstimate | None:
    return estimate_defocus_from_parallax(
        accumulate_scan(defocus_m),
        ProbePositionSequence(make_positions()),
        OBJECT_GEOMETRY,
        PROBE_GEOMETRY,
        photon_wavelength_m=WAVELENGTH_M,
        **kwargs,
    )


@pytest.mark.parametrize('defocus_m', [2.0e-3, -2.0e-3])
def test_capping_the_bins_still_recovers_the_defocus_with_its_sign(defocus_m: float) -> None:
    """The fixture's bright field holds 20 bins; a cap of 12 keeps an even subset."""
    estimate = _estimate_capped(defocus_m, max_bins=12)

    assert estimate is not None
    assert estimate.num_bins <= 12
    # A bright field sampled in 12 bins puts the fit about 3% off.
    assert estimate.defocus_distance_m == pytest.approx(defocus_m, rel=0.06)
    assert estimate.is_resolved()


def test_a_cap_above_the_bright_field_changes_nothing() -> None:
    uncapped = _estimate_capped(2.0e-3, max_bins=1000)
    default = _estimate_capped(2.0e-3)

    assert uncapped is not None and default is not None
    assert default.num_bins == uncapped.num_bins
    assert default.defocus_distance_m == uncapped.defocus_distance_m


def test_mapping_one_bin_at_a_time_changes_nothing() -> None:
    one_at_a_time = _estimate_capped(2.0e-3, chunk_bins=1)
    default = _estimate_capped(2.0e-3)

    assert one_at_a_time is not None and default is not None
    assert one_at_a_time.defocus_distance_m == default.defocus_distance_m
    assert one_at_a_time.standard_error_m == default.standard_error_m


def test_a_cap_below_the_minimum_is_refused() -> None:
    with pytest.raises(ValueError, match='max_bins'):
        _estimate_capped(2.0e-3, max_bins=3)


def test_the_depth_of_focus_is_that_of_the_disk() -> None:
    estimate = _estimate(accumulate_scan(2.0e-3))

    assert estimate is not None
    # Second moments of the noisy pattern after its noise floor: measured within 4%.
    assert estimate.depth_of_focus_m == pytest.approx(DEPTH_OF_FOCUS_M, rel=0.08)
    assert estimate.fresnel_number == pytest.approx(
        abs(estimate.defocus_distance_m) / estimate.depth_of_focus_m
    )


def test_a_probe_at_focus_is_not_resolved() -> None:
    estimate = _estimate(accumulate_scan(0.0))

    # Its images differ by phase contrast, not by a shift, so the fit finds a slope
    # with little scatter -- but no larger than the depth of focus.
    assert estimate is not None
    assert estimate.fresnel_number < 1.0
    assert estimate.significance > 3.0
    assert not estimate.is_resolved()
    assert estimate.is_resolved(minimum_defocus_dof=0.5 * estimate.fresnel_number)


def test_a_featureless_sample_is_not_resolved() -> None:
    estimate = _estimate(accumulate_scan(2.0e-3, featureless=True))

    # Its images are independent photon noise, so the slope is too: measured at about
    # two standard errors on this scan, against three needed.
    assert estimate is not None
    assert estimate.significance < 3.0
    assert not estimate.is_resolved()


def test_too_few_bright_field_bins_give_none() -> None:
    # Bins of 8 pixels leave a disk of radius 8 with no bin away from its edge.
    assert _estimate(accumulate_scan(2.0e-3, bin_size_px=8)) is None


def test_moments_without_binned_patterns_are_rejected() -> None:
    moments = accumulate_scan(2.0e-3)
    unbinned = DiffractionMoments(
        num_patterns=moments.num_patterns,
        minimum_pattern=moments.minimum_pattern,
        mean_pattern=moments.mean_pattern,
        maximum_pattern=moments.maximum_pattern,
        bad_pixels=moments.bad_pixels,
        indexes=moments.indexes,
        detector_sums=moments.detector_sums,
        center_of_mass_x_px=moments.center_of_mass_x_px,
        center_of_mass_y_px=moments.center_of_mass_y_px,
    )

    with pytest.raises(ValueError, match='binning step'):
        _estimate(unbinned)


def test_frames_that_do_not_match_the_probe_are_rejected() -> None:
    probe_geometry = ProbeGeometry(
        width_px=32, height_px=32, pixel_width_m=PIXEL_SIZE_M, pixel_height_m=PIXEL_SIZE_M
    )

    with pytest.raises(ValueError, match='do not match'):
        estimate_defocus_from_parallax(
            accumulate_scan(2.0e-3),
            ProbePositionSequence(make_positions()),
            OBJECT_GEOMETRY,
            probe_geometry,
            photon_wavelength_m=WAVELENGTH_M,
        )


# ---------------------------------------------------------------------------
# Detector orientation
# ---------------------------------------------------------------------------


def test_there_are_eight_orientations_the_identity_first() -> None:
    orientations = DetectorOrientation.create_all()

    assert len(orientations) == 8
    assert orientations[0] == DetectorOrientation()
    numpy.testing.assert_array_equal(orientations[0].matrix, numpy.eye(2))
    assert len({tuple(o.matrix.ravel()) for o in orientations}) == 8


def _prep_pipeline(orientation: DetectorOrientation) -> DiffractionPrepPipeline:
    """The pipeline the diffraction settings build for this orientation's flips."""
    settings = DiffractionSettings(SettingsRegistry())
    settings.crop_enabled.set_value(False)
    settings.hflip.set_value(orientation.hflip)
    settings.vflip.set_value(orientation.vflip)
    settings.transpose.set_value(orientation.transpose)
    plan = PrepPipelineBuilder(settings).get_plan()
    assert plan.read_region is None
    return plan.pipeline


@pytest.mark.parametrize('orientation', DetectorOrientation.create_all(), ids=repr)
def test_an_orientations_map_is_what_its_settings_do_to_a_pixel(
    orientation: DetectorOrientation,
) -> None:
    """A lone pixel moves, about the frame midpoint, exactly as the map says."""
    frame = numpy.zeros((1, 9, 9))
    x, y = 3, -2
    frame[0, 4 + y, 4 + x] = 1.0

    moved = _prep_pipeline(orientation).apply_to_patterns(frame)

    row, column = numpy.argwhere(moved[0])[0]
    expected_x, expected_y = orientation.matrix @ numpy.array([x, y])
    assert (column - 4, row - 4) == (expected_x, expected_y)


@pytest.mark.parametrize('orientation', DetectorOrientation.create_all(), ids=repr)
def test_a_half_turn_is_negation_and_an_involution(orientation: DetectorOrientation) -> None:
    turned = orientation.rotated_by_half_turn()

    numpy.testing.assert_array_equal(turned.matrix, -orientation.matrix)
    assert turned.rotated_by_half_turn() == orientation


def _reflect(frames: numpy.ndarray, axis: int) -> numpy.ndarray:
    """A detector reflected about the beam, which a crop centers on the DC pixel N // 2."""
    size = frames.shape[axis]
    return numpy.roll(numpy.flip(frames, axis), 2 * (size // 2) - (size - 1), axis)


_RAW_FRAMES: dict[str, Callable[[numpy.ndarray], numpy.ndarray]] = {
    'identity': lambda frames: frames,
    'hflip': lambda frames: _reflect(frames, -1),
    'vflip': lambda frames: _reflect(frames, -2),
    'transpose': lambda frames: numpy.swapaxes(frames, -1, -2),
    'hflip_then_transpose': lambda frames: numpy.swapaxes(_reflect(frames, -1), -1, -2),
    'half_turn': lambda frames: _reflect(_reflect(frames, -1), -2),
}
_REFLECTIONS = {'hflip', 'vflip', 'transpose'}


@cache
def _transform(raw_frames: str, rotation_deg: float = 0.0) -> ParallaxTransform:
    """The matrix fit for the +2 mm scan, its patterns reoriented and its positions turned.

    Turning the recorded positions from x towards y while the patterns stay as simulated
    is a scan rotated relative to the detector.
    """
    data = simulate_scan(2.0e-3)
    patterns = _RAW_FRAMES[raw_frames](numpy.array(data.get_patterns()))
    moments = compute_diffraction_moments(
        numpy.array(data.get_indexes()),
        patterns,
        bad_pixels=numpy.zeros(patterns.shape[-2:], dtype=bool),
        binning=BinningStep(bin_size_x=2, bin_size_y=2),
    )
    assert moments is not None
    transform = estimate_parallax_transform(
        moments,
        ProbePositionSequence(_rotated_positions(rotation_deg)),
        OBJECT_GEOMETRY,
        PROBE_GEOMETRY,
        photon_wavelength_m=WAVELENGTH_M,
    )
    assert transform is not None
    return transform


@pytest.mark.parametrize('raw_frames', list(_RAW_FRAMES))
def test_the_positive_defocus_reading_restores_reoriented_patterns(raw_frames: str) -> None:
    transform = _transform(raw_frames)
    first, second = transform.orientation_candidates()
    standard = numpy.array(simulate_scan(2.0e-3).get_patterns())
    raw = _RAW_FRAMES[raw_frames](standard)

    restored = _prep_pipeline(first.orientation).apply_to_patterns(raw)

    numpy.testing.assert_array_equal(restored, standard)
    # Measured at 2.009 mm whatever the orientation.
    assert first.defocus_distance_m == pytest.approx(2.0e-3, rel=0.06)
    assert second.orientation == first.orientation.rotated_by_half_turn()
    assert second.defocus_distance_m == -first.defocus_distance_m
    assert transform.is_reflection == (raw_frames in _REFLECTIONS)
    assert transform.fresnel_number > 1.0


def test_an_aligned_scan_leaves_no_rotation_asymmetry_or_shear() -> None:
    components = _transform('identity').components()

    # Measured on the correction: -0.15 deg, 0.030 and -0.41 deg.
    assert abs(math.degrees(components.rotation_rad)) < 1.0
    assert abs(components.asymmetry) < 0.06
    assert abs(math.degrees(components.shear_rad)) < 1.5


def _rotated_positions(rotation_deg: float) -> list[ProbePosition]:
    """The scan's recorded positions turned from x towards y about the scan centre."""
    cos, sin = math.cos(math.radians(rotation_deg)), math.sin(math.radians(rotation_deg))
    return [
        ProbePosition(p.index, cos * p.x_m - sin * p.y_m, sin * p.x_m + cos * p.y_m)
        for p in make_positions()
    ]


def test_a_rotated_scan_needs_the_opposite_rotation_to_correct() -> None:
    transform = _transform('identity', rotation_deg=10.0)

    assert transform.orientation_candidates()[0].orientation == DetectorOrientation()
    # Positions turned +10 deg, x towards y, are turned back: measured -10.19 deg.
    assert math.degrees(transform.components().rotation_rad) == pytest.approx(-10.0, abs=1.0)
    assert transform.components().scale == pytest.approx(1.0, abs=1e-12)


def test_the_position_correction_removes_the_rotation_on_a_refit() -> None:
    def fit(positions: list[ProbePosition]) -> ParallaxTransform:
        transform = estimate_parallax_transform(
            accumulate_scan(2.0e-3),
            ProbePositionSequence(positions),
            OBJECT_GEOMETRY,
            PROBE_GEOMETRY,
            photon_wavelength_m=WAVELENGTH_M,
        )
        assert transform is not None
        return transform

    rotated = _rotated_positions(10.0)
    correction = fit(rotated).position_correction()

    refit = fit([correction(position) for position in rotated])

    # Measured 0.31 deg after correcting; the aligned scan itself reads -0.15 deg.
    assert abs(math.degrees(refit.components().rotation_rad)) < 1.0


def test_a_matrix_fit_needs_four_bins() -> None:
    with pytest.raises(ValueError, match='four bins'):
        estimate_parallax_transform(
            accumulate_scan(2.0e-3),
            ProbePositionSequence(make_positions()),
            OBJECT_GEOMETRY,
            PROBE_GEOMETRY,
            photon_wavelength_m=WAVELENGTH_M,
            minimum_bins=3,
        )


# --- scattering geometry -----------------------------------------------------------------


@pytest.mark.parametrize(
    'geometry',
    [
        ScatteringGeometry(two_theta_deg=47.35, incidence_angle_deg=23.675),  # a mirror
        ScatteringGeometry(two_theta_deg=45.0, incidence_angle_deg=90.0),  # cos 2θ along x
        ScatteringGeometry(two_theta_deg=30.0, detector_gamma_deg=8.0, incidence_angle_deg=80.0),
    ],
)
def test_the_parallax_of_an_off_axis_scan_matches_its_geometry(
    geometry: ScatteringGeometry,
) -> None:
    probe = make_probe(2.0e-3)
    product = Product(
        metadata=METADATA,
        probe_positions=ProbePositionSequence(make_positions()),
        probes=ProbeEnsemble(
            array=probe.get_array(), opr_weights=None, pixel_geometry=PIXEL_GEOMETRY
        ),
        object_=Object(
            array=make_transmission(featureless=False)[numpy.newaxis],
            pixel_geometry=PIXEL_GEOMETRY,
            center=ObjectCenter(x_m=0.0, y_m=0.0),
        ),
        losses=[],
    )
    data, _ = generate_scattering_data(product, geometry, numpy.random.default_rng(0))
    moments = compute_diffraction_moments(
        numpy.array(data.get_indexes()),
        numpy.array(data.get_patterns()),
        bad_pixels=numpy.array(data.get_bad_pixels()),
        binning=BinningStep(bin_size_x=2, bin_size_y=2),
    )
    assert moments is not None
    transform = estimate_parallax_transform(
        moments,
        ProbePositionSequence(make_positions()),
        OBJECT_GEOMETRY,
        PROBE_GEOMETRY,
        photon_wavelength_m=WAVELENGTH_M,
    )
    assert transform is not None

    matching = compute_geometry_mismatch(transform, geometry)
    forward = compute_geometry_mismatch(transform, ScatteringGeometry())

    assert transform.is_reflection is geometry.is_reflection
    assert matching < 0.1
    assert forward > 3.0 * matching

    if geometry.detector_gamma_deg != 0.0:
        # Sheared, the transpose differs from both the inverse and the map itself; the
        # parallax follows the transpose.
        positions_to_exit = compute_exit_frame_transform(geometry)
        assert compute_geometry_mismatch(transform, geometry) < 0.5 * min(
            _mismatch_from(transform, positions_to_exit.inverted()),
            _mismatch_from(transform, positions_to_exit),
        )


def _mismatch_from(transform: ParallaxTransform, predicted: AffineTransform) -> float:
    matrix = numpy.array([[predicted.a00, predicted.a01], [predicted.a10, predicted.a11]])
    matrix /= numpy.sqrt(abs(numpy.linalg.det(matrix)))
    measured = transform.matrix_m2 / numpy.sqrt(abs(numpy.linalg.det(transform.matrix_m2)))
    return float(min(numpy.linalg.norm(measured - matrix), numpy.linalg.norm(measured + matrix)))
