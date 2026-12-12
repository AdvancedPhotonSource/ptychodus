from collections.abc import Sequence
import math

from ptychodus.api.accumulate import DiffractionMoments
from ptychodus.api.assemble import AssembledDiffractionData
from ptychodus.api.constants import energy_eV_to_wavelength_m
from ptychodus.api.geometry import GeometryNotDefinedError, ImageExtent, PixelGeometry
from ptychodus.api.object import ObjectGeometry, ObjectGeometryProvider, compute_object_geometry
from ptychodus.api.probe import ProbeGeometry, ProbeGeometryProvider
from ptychodus.api.propagate import (
    ExitWavePropagation,
    ProductGeometry,
    compute_product_geometry,
)
from ptychodus.api.probe_positions import ProbePosition
from ptychodus.api.scattering.geometry import ScatteringGeometry

from ..diffraction import AssembledDiffractionDataset
from ..observer import Observable, Observer
from .metadata import MetadataRepositoryItem
from .probe_positions import ProbePositionsRepositoryItem


class ProductGeometryProvider(ProbeGeometryProvider, ObjectGeometryProvider, Observable, Observer):
    """Live product geometry: the bound metadata, probe positions and detector, as a provider.

    Adapts a product under edit to the two geometry-provider interfaces, tracking
    changes to the metadata and probe positions it was built from. The derived quantities
    themselves are the frozen :class:`ProductGeometry` returned by
    :meth:`get_derived_values`; this class only supplies its inputs and republishes
    the handful of them the provider interfaces require.
    """

    def __init__(
        self,
        metadata_item: MetadataRepositoryItem,
        probe_positions_item: ProbePositionsRepositoryItem,
    ) -> None:
        super().__init__()
        self._metadata_item = metadata_item
        self._probe_positions_item = probe_positions_item
        # Set via set_detector_extent()/set_detector_pixel_geometry() when a dataset
        # is bound (see ProductRepositoryItem.bind_dataset / unbind_dataset). Both
        # describe the assembled patterns (post-preprocessing), so downstream
        # calculations can consume them directly without re-folding a live
        # DiffractionSettings preprocessing pipeline -- re-folding would double-apply
        # binning on re-import of an already-preprocessed dataset. Derived quantities
        # degrade to zero-sized while unbound.
        self._detector_extent: ImageExtent | None = None
        self._detector_pixel_geometry: PixelGeometry | None = None
        # Also dataset-derived, and kept here rather than in the metadata because it
        # describes the patterns rather than the experiment: it is re-estimated whenever
        # they are, and nothing should persist it across a reload. One while unbound.
        self._mean_amplitude_transmission = 1.0
        # The bound dataset itself, so builders read the patterns at the point of use
        # rather than keeping a reference that a copy or a rebind would leave stale.
        self._dataset: AssembledDiffractionDataset | None = None

        self._metadata_item.add_observer(self)
        self._probe_positions_item.add_observer(self)

    def set_detector_extent(self, extent: ImageExtent | None) -> None:
        if extent == self._detector_extent:
            return
        self._detector_extent = extent
        self.notify_observers()

    def set_detector_pixel_geometry(self, geometry: PixelGeometry | None) -> None:
        if geometry == self._detector_pixel_geometry:
            return
        self._detector_pixel_geometry = geometry
        self.notify_observers()

    def set_diffraction_dataset(self, dataset: AssembledDiffractionDataset | None) -> bool:
        """Bind the dataset `get_assembled_data` answers from; return whether it changed.

        Observers are not notified: only the builders that read the patterns need
        rebuilding, and the product item rebuilds those itself, so a probe or object
        that does not depend on the data -- a random object above all -- is left as it is.
        """
        if dataset is self._dataset:
            return False

        self._dataset = dataset
        return True

    def get_assembled_data(self) -> AssembledDiffractionData | None:
        return None if self._dataset is None else self._dataset.get_assembled_data()

    def get_diffraction_moments(self) -> DiffractionMoments | None:
        return None if self._dataset is None else self._dataset.get_diffraction_moments()

    def set_mean_amplitude_transmission(self, transmission: float) -> None:
        if transmission == self._mean_amplitude_transmission:
            return
        self._mean_amplitude_transmission = transmission
        self.notify_observers()

    @property
    def mean_amplitude_transmission(self) -> float:
        return self._mean_amplitude_transmission

    def get_derived_values(self) -> ProductGeometry:
        """Beam and sampling quantities implied by the current metadata and detector.

        Recomputed per call rather than cached: it is a dozen float operations, and
        this class is :class:`Observable` precisely so that holders refresh after a
        change instead of reading a stale snapshot.
        """
        return compute_product_geometry(
            photon_energy_eV=self._metadata_item.photon_energy_eV.get_value(),
            probe_photon_count=self._metadata_item.probe_photon_count.get_value(),
            exposure_time_s=self._metadata_item.exposure_time_s.get_value(),
            detector_distance_m=self._metadata_item.detector_distance_m.get_value(),
            focus_object_distance_m=self._metadata_item.focus_object_distance_m.get_value(),
            exit_wave_propagation=self._metadata_item.get_exit_wave_propagation(),
            detector_extent=self._detector_extent,
            detector_pixel_geometry=self._detector_pixel_geometry,
        )

    @property
    def probe_photon_count(self) -> float:
        return self._metadata_item.probe_photon_count.get_value()

    @property
    def photon_wavelength_m(self) -> float:
        return energy_eV_to_wavelength_m(self._metadata_item.photon_energy_eV.get_value())

    @property
    def probe_power_W(self) -> float:  # noqa: N802
        return self.get_derived_values().probe_power_W

    @property
    def num_probe_positions(self) -> int:
        return len(self._probe_positions_item.get_probe_positions())

    @property
    def detector_distance_m(self) -> float:
        return self._metadata_item.detector_distance_m.get_value()

    @property
    def exit_wave_propagation(self) -> ExitWavePropagation:
        return self._metadata_item.get_exit_wave_propagation()

    @property
    def focus_object_distance_m(self) -> float:
        return self._metadata_item.focus_object_distance_m.get_value()

    @property
    def scattering_geometry(self) -> ScatteringGeometry:
        return self._metadata_item.get_scattering_geometry()

    def _get_detector_extent(self) -> ImageExtent:
        # No dataset bound yet: degrade to a zero-sized extent so downstream
        # divisions bail out gracefully (they already handle ZeroDivisionError).
        extent = self._detector_extent
        if extent is None:
            return ImageExtent(width_px=0, height_px=0)
        return extent

    def get_detector_pixel_geometry(self) -> PixelGeometry:
        # No dataset bound yet: degrade to a zero-sized geometry so downstream
        # divisions bail out gracefully (they already handle ZeroDivisionError).
        geometry = self._detector_pixel_geometry
        if geometry is None:
            return PixelGeometry(width_m=0.0, height_m=0.0)
        return geometry

    @property
    def exit_wave_propagation_distance_m(self) -> float:
        if not self.exit_wave_propagation.is_near_field:
            return self.detector_distance_m

        return self.get_derived_values().object_plane_propagation_distance_m

    def get_object_plane_pixel_geometry(self) -> PixelGeometry:
        """Sample-plane sampling implied by the detector and the declared propagation.

        See :attr:`ProductGeometry.object_plane_pixel_geometry`.

        Raises:
            GeometryNotDefinedError: while no diffraction dataset is bound, or where
                the geometry is degenerate. The pure function degrades to a zero-sized
                pitch; this adapter reports that as the transient state it is, rather
                than handing back a value for the caller to inspect.
        """
        pixel_geometry = self.get_derived_values().object_plane_pixel_geometry
        is_determined = all(
            math.isfinite(length_m) and length_m > 0.0
            for length_m in (pixel_geometry.width_m, pixel_geometry.height_m)
        )

        if not is_determined:
            raise GeometryNotDefinedError(
                'Object-plane sampling is not determined; no diffraction dataset is '
                'bound, or the geometry is degenerate.'
            )

        return pixel_geometry

    def get_probe_geometry(self) -> ProbeGeometry:
        extent = self._get_detector_extent()
        pixel_geometry = self.get_object_plane_pixel_geometry()
        return ProbeGeometry(
            width_px=extent.width_px,
            height_px=extent.height_px,
            pixel_width_m=pixel_geometry.width_m,
            pixel_height_m=pixel_geometry.height_m,
        )

    def get_probe_positions(self) -> Sequence[ProbePosition]:
        return self._probe_positions_item.get_probe_positions()

    def get_object_geometry(self) -> ObjectGeometry:
        probe_geometry = self.get_probe_geometry()

        try:
            return compute_object_geometry(self.get_probe_positions(), probe_geometry)
        except ValueError:
            # No probe positions: the sampling is known but no positions place it yet, so fall
            # back to a probe-sized canvas at the origin rather than raising.
            return ObjectGeometry(
                width_px=probe_geometry.width_px,
                height_px=probe_geometry.height_px,
                pixel_width_m=probe_geometry.pixel_width_m,
                pixel_height_m=probe_geometry.pixel_height_m,
                center_x_m=0.0,
                center_y_m=0.0,
            )

    def _update(self, observable: Observable) -> None:
        if observable is self._metadata_item:
            self.notify_observers()
        elif observable is self._probe_positions_item:
            self.notify_observers()
