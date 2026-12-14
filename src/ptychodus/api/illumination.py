"""Illumination-map data structures and the algorithm that builds a photon-count canvas
from a ptychography product by summing subpixel-shifted probe intensities."""

from __future__ import annotations
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
import math

import numpy
import scipy.ndimage
import scipy.signal
from scipy.spatial import Delaunay, KDTree, QhullError

from .accumulate import compute_i0_scale
from .typing import RealArrayType
from .geometry import PixelGeometry
from .object import ObjectCenter
from .patch import accumulate_probe_intensity, iter_probe_patches
from .probe_positions import ProbePositionSequence, select_central_positions
from .product import Product
from .propagate import compute_product_geometry
from .constants import PI


@dataclass(frozen=True)
class IlluminationMap:
    """Per-object-pixel photon count plus the metadata needed to derive fluence and
    dose quantities."""

    photon_number: RealArrayType
    photon_flux_per_s: float
    photon_energy_J: float  # noqa: N815
    exposure_time_s: float
    mass_attenuation_m2_per_kg: float
    pixel_geometry: PixelGeometry
    center: ObjectCenter

    @property
    def photon_fluence_per_m2(self) -> RealArrayType:
        return self.photon_number / self.pixel_geometry.get_area_m2()

    @property
    def photon_fluence_rate_per_s_m2(self) -> RealArrayType:
        return self.photon_fluence_per_m2 / self.exposure_time_s

    @property
    def energy_fluence_J_per_m2(self) -> RealArrayType:  # noqa: N802
        return self.photon_fluence_per_m2 * self.photon_energy_J

    @property
    def energy_fluence_rate_W_per_m2(self) -> RealArrayType:  # noqa: N802
        return self.photon_fluence_rate_per_s_m2 * self.photon_energy_J

    @property
    def dose_Gy(self) -> RealArrayType:  # noqa: N802
        return self.energy_fluence_J_per_m2 * self.mass_attenuation_m2_per_kg

    @property
    def dose_rate_Gy_per_s(self) -> RealArrayType:  # noqa: N802
        return self.energy_fluence_rate_W_per_m2 * self.mass_attenuation_m2_per_kg

    def save_npz(self, file_path: Path) -> None:
        numpy.savez_compressed(
            file_path,
            allow_pickle=False,
            photon_number=self.photon_number,
            photon_fluence_per_m2=self.photon_fluence_per_m2,
            photon_fluence_rate_per_s_m2=self.photon_fluence_rate_per_s_m2,
            energy_fluence_J_per_m2=self.energy_fluence_J_per_m2,
            energy_fluence_rate_W_per_m2=self.energy_fluence_rate_W_per_m2,
            dose_Gy=self.dose_Gy,
            dose_rate_Gy_per_s=self.dose_rate_Gy_per_s,
            pixel_height_m=self.pixel_geometry.height_m,
            pixel_width_m=self.pixel_geometry.width_m,
            center_x_m=self.center.x_m,
            center_y_m=self.center.y_m,
        )


def compute_illumination_map(
    product: Product,
    *,
    i0_by_index: Mapping[int, float] | None = None,
) -> IlluminationMap:
    """Build a per-object-pixel photon-count canvas by summing the subpixel-shifted
    probe intensities at every probe position, packaged with the metadata needed to
    derive fluence and dose quantities.

    Pass ``i0_by_index`` (I0 readings keyed by scan index) to weight each
    probe-position contribution by its exposure, ``I0_j / mean(I0)`` -- the inverse of
    :func:`~ptychodus.api.accumulate.compute_i0_scale`, under the same rule: the mean is
    over the usable (finite, positive) readings paired with the probe positions, so the
    photon budget across the canvas matches the uniform-weight case, and a position
    whose reading is unusable or missing takes unit weight. Without a mapping the
    accumulation is uniform.
    """
    object_geometry = product.object_.get_geometry()
    weights: RealArrayType | None = None

    if i0_by_index:
        position_indexes = numpy.array(
            [position.index for position in product.probe_positions], dtype=numpy.intp
        )
        weights = 1.0 / compute_i0_scale(
            position_indexes,
            numpy.fromiter(i0_by_index.keys(), dtype=numpy.intp),
            numpy.fromiter(i0_by_index.values(), dtype=numpy.float64),
        )

    canvas = accumulate_probe_intensity(product, weights=weights)

    exposure_time_s = product.metadata.exposure_time_s
    # The flux has one definition, in compute_product_geometry. The detector geometry
    # it also derives is irrelevant here, so only the distance is supplied.
    product_geometry = compute_product_geometry(
        photon_energy_eV=product.metadata.photon_energy_eV,
        probe_photon_count=product.metadata.probe_photon_count,
        exposure_time_s=exposure_time_s,
        detector_distance_m=product.metadata.detector_distance_m,
    )

    return IlluminationMap(
        photon_number=canvas,
        photon_flux_per_s=product_geometry.probe_photon_flux_per_s,
        photon_energy_J=product.metadata.photon_energy_J,
        exposure_time_s=exposure_time_s,
        mass_attenuation_m2_per_kg=product.metadata.mass_attenuation_m2_per_kg,
        pixel_geometry=object_geometry.get_pixel_geometry(),
        center=object_geometry.get_center(),
    )


def _participation_ratio(values: RealArrayType) -> float:
    """Effective support size, in pixels, of a non-negative array.

    The participation ratio ``(sum f)^2 / sum f^2`` is the threshold-free
    counterpart of "count the pixels above some cutoff": for a top-hat it returns
    the support area exactly, for a Gaussian ``exp(-r^2 / 2 sigma^2)`` it returns
    ``4 pi sigma^2``, and it is invariant under a global rescale of ``f``. Zero for
    an all-zero array.
    """
    total = numpy.sum(values)
    total_squared = numpy.sum(numpy.square(values))

    if total_squared <= 0.0:
        return 0.0

    return float(total * total / total_squared)


def _compute_pairwise_overlap(
    product: Product,
    footprint_power: RealArrayType,
    *,
    neighbor_radius_m: float,
) -> RealArrayType:
    """Largest normalized footprint-overlap integral between each position and its neighbors.

    ``footprint_power`` holds ``integral(P_j^2)`` for every position, so the
    normalization is exact per position; the shared numerator ``integral(P_j P_k)``
    is read off the representative probe's autocorrelation at the pair displacement.

    ``neighbor_radius_m`` bounds which positions count as neighbors. Passing the
    effective probe diameter is exact for a top-hat -- two equal-area discs overlap if
    and only if their centers are closer than one diameter -- and truncates only the
    far tail of a smoothly decaying probe, where the overlap integral is negligible.
    """
    num_positions = len(product.probe_positions)
    overlap = numpy.zeros(num_positions)

    if num_positions < 2 or not neighbor_radius_m > 0.0:
        return overlap

    coordinates_m = numpy.array(
        [[point.x_m, point.y_m] for point in product.probe_positions], dtype=float
    )
    pairs = KDTree(coordinates_m).query_pairs(r=neighbor_radius_m, output_type='ndarray')

    if pairs.size == 0:
        return overlap

    probe = product.probes.get_mean_probe()
    pixel_geometry = probe.get_pixel_geometry()
    footprint = probe.get_intensity()
    # Linear (zero-padded) autocorrelation, so lag (0, 0) lands at (height_px - 1, width_px - 1).
    correlation = scipy.signal.correlate(footprint, footprint, mode='full', method='fft')

    displacement_m = coordinates_m[pairs[:, 1]] - coordinates_m[pairs[:, 0]]
    column = displacement_m[:, 0] / pixel_geometry.width_m + footprint.shape[-1] - 1
    row = displacement_m[:, 1] / pixel_geometry.height_m + footprint.shape[-2] - 1

    # 'grid-constant' pads with cval and still interpolates, so a displacement partly off
    # the autocorrelation support decays to zero instead of snapping to it ('constant').
    numerator = scipy.ndimage.map_coordinates(
        correlation, numpy.stack([row, column]), order=1, mode='grid-constant', cval=0.0
    )
    denominator = numpy.sqrt(footprint_power[pairs[:, 0]] * footprint_power[pairs[:, 1]])
    values = numpy.divide(
        numerator, denominator, out=numpy.zeros(numerator.shape), where=denominator > 0.0
    )

    numpy.maximum.at(overlap, pairs[:, 0], values)
    numpy.maximum.at(overlap, pairs[:, 1], values)
    return overlap


@dataclass(frozen=True)
class ProbeOverlapMetrics:
    """Threshold-free probe-overlap metrics for a scan, generalizing the linear overlap
    ratio to irregular position layouts and structured, multi-modal probes."""

    redundancy: RealArrayType
    """Per-object-pixel effective probe count ``S^2 / Q``, where ``S`` sums the probe
    footprints and ``Q`` sums their squares. Exactly ``k`` where ``k`` probes contribute
    equally; a soft count under unequal contributions; NaN where nothing is illuminated."""

    pairwise_overlap_by_position: RealArrayType
    """Shape ``(num_positions,)``. For each position, the largest normalized overlap
    integral ``integral(P_j P_k) / sqrt(integral(P_j^2) integral(P_k^2))`` against its
    spatial neighbors. Equals the circle-circle areal overlap ratio for top-hat probes.
    An entry near zero marks a position no neighbor constrains."""

    effective_probe_area_m2: float
    """Mean over positions of the participation-ratio area of a single probe footprint."""

    effective_covered_area_m2: float
    """Participation-ratio area of the accumulated illumination canvas."""

    num_positions: int
    """Number of probe positions the metrics were computed over."""

    pixel_geometry: PixelGeometry
    """Object pixel geometry, matching :attr:`redundancy`."""

    center: ObjectCenter
    """Object center, matching :attr:`redundancy`."""

    coverage_step_m: float
    """The positions' coverage step, :func:`estimate_coverage_step_m`; NaN where it cannot
    be estimated."""

    @property
    def effective_probe_diameter_m(self) -> float:
        """Diameter of the disc whose area is :attr:`effective_probe_area_m2`."""
        return 2.0 * math.sqrt(self.effective_probe_area_m2 / PI)

    @property
    def effective_step_size_m(self) -> float:
        """Side of the square whose area is the covered area per probe position."""
        return math.sqrt(self.effective_covered_area_m2 / self.num_positions)

    @property
    def areal_redundancy(self) -> float:
        """Total probe footprint area divided by the area actually covered: the number of
        probes illuminating a typical point. Only meaningful for many probe positions."""
        if not self.effective_covered_area_m2 > 0.0:
            return float('nan')

        return self.num_positions * self.effective_probe_area_m2 / self.effective_covered_area_m2

    @property
    def equivalent_linear_overlap(self) -> float:
        """The familiar overlap ratio ``1 - step / diameter``, evaluated on the effective
        step and diameter, and so equal to ``1 - sqrt(pi / (4 * areal_redundancy))``.

        Reproduces the textbook value for a square raster of circular probes and extends
        it to arbitrary layouts. Values at or below zero mean the footprints do not tile
        the illuminated region; they are reported as computed rather than clamped.
        """
        diameter_m = self.effective_probe_diameter_m

        if not diameter_m > 0.0:
            return float('nan')

        return 1.0 - self.effective_step_size_m / diameter_m

    @property
    def coverage_overlap(self) -> float:
        """``1 - coverage_step_m / effective_probe_diameter_m``, the gap-aware overlap ratio.

        It equals :attr:`equivalent_linear_overlap` on a raster or a spiral, whose coverage
        step is the effective step. Where scan lines leave gaps the areal measure does not
        see them, but the coverage step is wider than the effective step, so this falls
        below it. Values at or below zero mean the footprints do not span the step; they are
        reported as computed rather than clamped.
        """
        diameter_m = self.effective_probe_diameter_m

        if not diameter_m > 0.0:
            return float('nan')

        return 1.0 - self.coverage_step_m / diameter_m

    @property
    def mean_pairwise_overlap(self) -> float:
        if self.num_positions < 2:
            return float('nan')

        return float(numpy.mean(self.pairwise_overlap_by_position))

    @property
    def median_pairwise_overlap(self) -> float:
        if self.num_positions < 2:
            return float('nan')

        return float(numpy.median(self.pairwise_overlap_by_position))

    @property
    def minimum_pairwise_overlap(self) -> float:
        if self.num_positions < 2:
            return float('nan')

        return float(numpy.min(self.pairwise_overlap_by_position))

    @property
    def maximum_pairwise_overlap(self) -> float:
        if self.num_positions < 2:
            return float('nan')

        return float(numpy.max(self.pairwise_overlap_by_position))


def compute_probe_overlap(
    product: Product, *, roundoff_floor: float = 1.0e-12
) -> ProbeOverlapMetrics:
    """Measure how densely a scan's probe footprints tile the illuminated region.

    The classic linear overlap ratio ``1 - step / diameter`` presumes a regular raster
    of identical circular probes. This function measures the same thing directly from
    the footprints and positions the product actually holds, so it stays meaningful for
    spiral and jittered scans and for structured, multi-modal probes. Every quantity is
    threshold-free: areas are participation ratios rather than counts of pixels above a
    cutoff, so no tunable changes the answer, and all of them are invariant under a
    global rescale of the probe intensity.

    Two complementary views come back. :attr:`ProbeOverlapMetrics.areal_redundancy` and
    :attr:`ProbeOverlapMetrics.equivalent_linear_overlap` summarize the scan as a whole
    -- is it dense enough -- while
    :attr:`ProbeOverlapMetrics.pairwise_overlap_by_position` is per position and exposes
    weakly constrained points that a global average hides.

    The pairwise numerator is sampled from the autocorrelation of the representative
    probe returned by :meth:`ProbeEnsemble.get_mean_probe`, which keeps the cost at
    ``O(N log N)`` instead of ``O(N^2)``; orthogonal-probe-relaxation variation between
    positions therefore affects the exact per-position normalization but not the shared
    numerator. Treat the pairwise numbers as a scan-geometry diagnostic rather than a
    photometric one.

    ``roundoff_floor`` is the fraction of the peak illumination below which a pixel is
    treated as unilluminated and its redundancy reported as NaN. Subpixel Fourier shifts
    leave round-off of order 1e-16 relative to the peak on pixels no footprint reaches,
    and without a floor that noise fills the empty canvas with meaningless redundancy
    values. The default sits twelve orders of magnitude below the peak -- far under any
    physical signal, far over double-precision round-off -- so it suppresses the noise
    without acting as a coverage threshold. Raise it only to trim a genuinely faint halo
    from the map; it affects nothing but :attr:`ProbeOverlapMetrics.redundancy`.

    Raises ``ValueError`` if the product has no probe positions, or if the probe
    sequence carries no pixel geometry.
    """
    num_positions = len(product.probe_positions)

    if num_positions < 1:
        raise ValueError('Cannot compute probe overlap without probe positions!')

    object_geometry = product.object_.get_geometry()
    canvas = numpy.zeros((object_geometry.height_px, object_geometry.width_px))
    canvas_squared = numpy.zeros_like(canvas)
    footprint_area_px = numpy.zeros(num_positions)
    footprint_power = numpy.zeros(num_positions)

    # The per-position footprint scalars below are what keep this a per-position pass
    # rather than a single accumulation.
    for index, probe_patch in enumerate(iter_probe_patches(product)):
        patch = probe_patch.get_intensity()
        bounds = probe_patch.bounds
        patch_squared = numpy.square(patch)
        canvas[bounds.y_slice, bounds.x_slice] += patch
        canvas_squared[bounds.y_slice, bounds.x_slice] += patch_squared
        footprint_area_px[index] = _participation_ratio(patch)
        footprint_power[index] = numpy.sum(patch_squared)

    pixel_geometry = object_geometry.get_pixel_geometry()
    pixel_area_m2 = pixel_geometry.get_area_m2()
    effective_probe_area_m2 = float(numpy.mean(footprint_area_px)) * pixel_area_m2

    illuminated = canvas > numpy.max(canvas) * roundoff_floor
    redundancy = numpy.divide(
        numpy.square(canvas),
        canvas_squared,
        out=numpy.full(canvas.shape, numpy.nan),
        where=illuminated,
    )

    return ProbeOverlapMetrics(
        redundancy=redundancy,
        pairwise_overlap_by_position=_compute_pairwise_overlap(
            product,
            footprint_power,
            neighbor_radius_m=2.0 * math.sqrt(effective_probe_area_m2 / PI),
        ),
        effective_probe_area_m2=effective_probe_area_m2,
        effective_covered_area_m2=_participation_ratio(canvas) * pixel_area_m2,
        num_positions=num_positions,
        pixel_geometry=pixel_geometry,
        center=object_geometry.get_center(),
        coverage_step_m=_estimate_coverage_step_or_nan(product.probe_positions),
    )


def _estimate_coverage_step_or_nan(probe_positions: ProbePositionSequence) -> float:
    try:
        return estimate_coverage_step_m(probe_positions)
    except ValueError:
        return float('nan')


def estimate_coverage_step_m(
    probe_positions: ProbePositionSequence, *, max_positions: int = 20000
) -> float:
    """The scan step a probe must span to leave no gap between the positions.

    It is ``sqrt(2)`` times the median circumradius of the positions' Delaunay triangles,
    each triangle weighted by its area: a triangle's circumcircle is the largest empty disc
    among its corners, so the circumradius is how far a probe must reach from the nearest
    position to cover it. The factor makes the step ``s`` of a square raster read as ``s``;
    a fly scan whose lines lie ``b`` apart, with points much closer along them, reads as
    about ``b / sqrt(2)``. Where scan lines leave gaps this exceeds
    :attr:`ProbeOverlapMetrics.effective_step_size_m`, the area per position, which does not
    see them.

    The area weighting means no position need be merged first. Qhull leaves exactly
    coincident positions out of the triangulation, and positions almost coincident -- a
    burst at one site, or a revisit -- form triangles too small to carry weight, as do the
    slivers along the hull. Beyond *max_positions*, the central block
    :func:`~ptychodus.api.probe_positions.select_central_positions` keeps is measured.

    Raises:
        ValueError: if fewer than three positions are not collinear.
    """
    rows = select_central_positions(probe_positions, max_positions)
    xy = numpy.column_stack(
        (probe_positions.get_coordinates_x_m()[rows], probe_positions.get_coordinates_y_m()[rows])
    )

    try:
        triangulation = Delaunay(xy)
    except (ValueError, QhullError) as exc:
        raise ValueError('No coverage step: the positions span no area.') from exc

    corners = xy[triangulation.simplices]
    edge_a = corners[:, 2] - corners[:, 1]
    edge_b = corners[:, 0] - corners[:, 2]
    edge_c = corners[:, 1] - corners[:, 0]
    area = 0.5 * numpy.abs(edge_c[:, 0] * edge_b[:, 1] - edge_c[:, 1] * edge_b[:, 0])
    is_proper = area > 0.0

    if not numpy.any(is_proper):
        raise ValueError('No coverage step: the positions span no area.')

    lengths = numpy.prod(
        numpy.stack([numpy.hypot(*edge.T) for edge in (edge_a, edge_b, edge_c)]), axis=0
    )
    circumradius = lengths[is_proper] / (4.0 * area[is_proper])
    weight = area[is_proper]
    order = numpy.argsort(circumradius)
    cumulative = numpy.cumsum(weight[order])
    median = circumradius[order][numpy.searchsorted(cumulative, 0.5 * cumulative[-1])]
    return math.sqrt(2.0) * float(median)
