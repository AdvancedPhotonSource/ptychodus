from __future__ import annotations
from abc import abstractmethod, ABC
import logging

from ptychodus.api.diffraction import Polarization
from ptychodus.api.product import ProductMetadata
from ptychodus.api.propagate import ExitWavePropagation
from ptychodus.api.scattering.geometry import ScatteringGeometry

from ..parameters import Parameter, ParameterGroup
from .settings import ProductSettings

logger = logging.getLogger(__name__)


class UniqueNameFactory(ABC):
    @abstractmethod
    def create_unique_name(self, candidate_name: str) -> str:
        pass


class UniqueStringParameter(Parameter[str]):
    def __init__(
        self, value: str | None, name_factory: UniqueNameFactory, parent: Parameter[str]
    ) -> None:
        super().__init__(parent)
        self._value = name_factory.create_unique_name(value or parent.get_value())
        self._name_factory = name_factory

    def get_value(self) -> str:
        return self._value

    def set_value(self, value: str, *, notify: bool = True) -> None:
        if value:
            if self._value != value:
                self._value = self._name_factory.create_unique_name(value)

                if notify:
                    self.notify_observers()
        else:
            self.notify_observers()

    def get_value_as_string(self) -> str:
        return str(self._value)

    def set_value_from_string(self, value: str) -> None:
        self.set_value(str(value))

    def copy(self) -> UniqueStringParameter:
        return UniqueStringParameter(self.get_value(), self._name_factory, self)


class MetadataRepositoryItem(ParameterGroup):
    def __init__(
        self,
        settings: ProductSettings,
        name_factory: UniqueNameFactory,
        *,
        name: str = '',
        comments: str = '',
        detector_distance_m: float | None = None,
        photon_energy_eV: float | None = None,  # noqa: N803
        probe_photon_count: float | None = None,
        exposure_time_s: float | None = None,
        mass_attenuation_m2_per_kg: float | None = None,
        tomography_angle_deg: float | None = None,
        focus_object_distance_m: float | None = None,
        tilt_angle_deg: float | None = None,
        polarization: Polarization | None = None,
        exit_wave_propagation: ExitWavePropagation | None = None,
        i0_photons_per_count: float | None = None,
        scattering_geometry: ScatteringGeometry | None = None,
    ) -> None:
        super().__init__()
        self._settings = settings

        self.name = UniqueStringParameter(name, name_factory, settings.name.copy())
        self._add_parameter('name', self.name)

        self.comments = self.create_string_parameter('comments', comments)

        self.detector_distance_m = settings.detector_distance_m.copy()

        if detector_distance_m is not None:
            self.detector_distance_m.set_value(detector_distance_m)

        self._add_parameter('detector_distance_m', self.detector_distance_m)

        self.focus_object_distance_m = settings.focus_object_distance_m.copy()

        if focus_object_distance_m is not None:
            self.focus_object_distance_m.set_value(focus_object_distance_m)

        self._add_parameter('focus_object_distance_m', self.focus_object_distance_m)

        self.photon_energy_eV = settings.photon_energy_eV.copy()

        if photon_energy_eV is not None:
            self.photon_energy_eV.set_value(photon_energy_eV)

        self._add_parameter('photon_energy_eV', self.photon_energy_eV)

        self.probe_photon_count = settings.probe_photon_count.copy()

        if probe_photon_count is not None:
            self.probe_photon_count.set_value(probe_photon_count)

        self._add_parameter('probe_photon_count', self.probe_photon_count)

        self.exposure_time_s = settings.exposure_time_s.copy()

        if exposure_time_s is not None:
            self.exposure_time_s.set_value(exposure_time_s)

        self._add_parameter('exposure_time_s', self.exposure_time_s)

        self.mass_attenuation_m2_per_kg = settings.mass_attenuation_m2_per_kg.copy()

        if mass_attenuation_m2_per_kg is not None:
            self.mass_attenuation_m2_per_kg.set_value(mass_attenuation_m2_per_kg)

        self._add_parameter('mass_attenuation_m2_per_kg', self.mass_attenuation_m2_per_kg)

        self.tomography_angle_deg = settings.tomography_angle_deg.copy()

        if tomography_angle_deg is not None:
            self.tomography_angle_deg.set_value(tomography_angle_deg)

        self._add_parameter('tomography_angle_deg', self.tomography_angle_deg)

        self.tilt_angle_deg = settings.tilt_angle_deg.copy()

        if tilt_angle_deg is not None:
            self.tilt_angle_deg.set_value(tilt_angle_deg)

        self._add_parameter('tilt_angle_deg', self.tilt_angle_deg)

        # Polarization is stored as a string parameter for INI round-trip;
        # empty string means "unset" (i.e. None on the ProductMetadata side).
        self.polarization = settings.polarization.copy()

        if polarization is not None:
            self.polarization.set_value(polarization.value)

        self._add_parameter('polarization', self.polarization)

        # Stored as its string value for INI round-trip, like the polarization.
        self.exit_wave_propagation = settings.exit_wave_propagation.copy()

        if exit_wave_propagation is not None:
            self.exit_wave_propagation.set_value(exit_wave_propagation.value)

        self._add_parameter('exit_wave_propagation', self.exit_wave_propagation)

        self.i0_photons_per_count = settings.i0_photons_per_count.copy()

        if i0_photons_per_count is not None:
            self.i0_photons_per_count.set_value(i0_photons_per_count)

        self._add_parameter('i0_photons_per_count', self.i0_photons_per_count)

        self.two_theta_deg = settings.two_theta_deg.copy()
        self.detector_gamma_deg = settings.detector_gamma_deg.copy()
        self.incidence_angle_deg = settings.incidence_angle_deg.copy()

        if scattering_geometry is not None:
            self.two_theta_deg.set_value(scattering_geometry.two_theta_deg)
            self.detector_gamma_deg.set_value(scattering_geometry.detector_gamma_deg)
            self.incidence_angle_deg.set_value(scattering_geometry.incidence_angle_deg)

        self._add_parameter('two_theta_deg', self.two_theta_deg)
        self._add_parameter('detector_gamma_deg', self.detector_gamma_deg)
        self._add_parameter('incidence_angle_deg', self.incidence_angle_deg)

    def assign(self, metadata: ProductMetadata) -> None:
        self.name.set_value(metadata.name)
        self.comments.set_value(metadata.comments)
        self.detector_distance_m.set_value(metadata.detector_distance_m)
        self.photon_energy_eV.set_value(metadata.photon_energy_eV)
        self.probe_photon_count.set_value(metadata.probe_photon_count)
        self.exposure_time_s.set_value(metadata.exposure_time_s)
        self.mass_attenuation_m2_per_kg.set_value(metadata.mass_attenuation_m2_per_kg)
        self.tomography_angle_deg.set_value(metadata.tomography_angle_deg)
        self.focus_object_distance_m.set_value(metadata.focus_object_distance_m)
        self.tilt_angle_deg.set_value(metadata.tilt_angle_deg)
        self.polarization.set_value(
            metadata.polarization.value if metadata.polarization is not None else ''
        )
        self.exit_wave_propagation.set_value(metadata.exit_wave_propagation.value)
        self.i0_photons_per_count.set_value(metadata.i0_photons_per_count)
        self.two_theta_deg.set_value(metadata.scattering_geometry.two_theta_deg)
        self.detector_gamma_deg.set_value(metadata.scattering_geometry.detector_gamma_deg)
        self.incidence_angle_deg.set_value(metadata.scattering_geometry.incidence_angle_deg)

    def sync_to_settings(self) -> None:
        for parameter in self.parameters().values():
            parameter.sync_value_to_parent()

    def get_metadata(self) -> ProductMetadata:
        return ProductMetadata(
            name=self.name.get_value(),
            comments=self.comments.get_value(),
            detector_distance_m=self.detector_distance_m.get_value(),
            photon_energy_eV=self.photon_energy_eV.get_value(),
            probe_photon_count=self.probe_photon_count.get_value(),
            exposure_time_s=self.exposure_time_s.get_value(),
            mass_attenuation_m2_per_kg=self.mass_attenuation_m2_per_kg.get_value(),
            tomography_angle_deg=self.tomography_angle_deg.get_value(),
            focus_object_distance_m=self.focus_object_distance_m.get_value(),
            tilt_angle_deg=self.tilt_angle_deg.get_value(),
            polarization=self._parse_polarization(self.polarization.get_value()),
            exit_wave_propagation=self.get_exit_wave_propagation(),
            i0_photons_per_count=self.i0_photons_per_count.get_value(),
            scattering_geometry=self.get_scattering_geometry(),
        )

    def get_exit_wave_propagation(self) -> ExitWavePropagation:
        return self._parse_exit_wave_propagation(self.exit_wave_propagation.get_value())

    def set_exit_wave_propagation(self, value: ExitWavePropagation) -> None:
        self.exit_wave_propagation.set_value(value.value)

    def get_scattering_geometry(self) -> ScatteringGeometry:
        return ScatteringGeometry(
            two_theta_deg=self.two_theta_deg.get_value(),
            detector_gamma_deg=self.detector_gamma_deg.get_value(),
            incidence_angle_deg=self.incidence_angle_deg.get_value(),
        )

    @staticmethod
    def _parse_polarization(raw: str) -> Polarization | None:
        if not raw:
            return None
        try:
            return Polarization(raw)
        except ValueError:
            logger.warning('Unknown polarization value in settings: %r; treating as None.', raw)
            return None

    @staticmethod
    def _parse_exit_wave_propagation(raw: str) -> ExitWavePropagation:
        try:
            return ExitWavePropagation(raw)
        except ValueError:
            logger.warning(
                'Unknown exit-wave propagation value in settings: %r; treating as %s.',
                raw,
                ExitWavePropagation.FRAUNHOFER.value,
            )
            return ExitWavePropagation.FRAUNHOFER
