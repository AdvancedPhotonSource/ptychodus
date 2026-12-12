from pathlib import Path

from ..observer import Observable, Observer
from ..settings import SettingsRegistry


class ProductSettings(Observable, Observer):
    def __init__(self, registry: SettingsRegistry) -> None:
        super().__init__()
        self._group = registry.create_group('Products')
        self._group.add_observer(self)

        self.name = self._group.create_string_parameter('Name', 'Unnamed')
        self.file_path = self._group.create_path_parameter('FilePath', Path('/path/to/product.h5'))
        self.file_type = self._group.create_string_parameter('FileType', 'HDF5')
        self.detector_distance_m = self._group.create_real_parameter(
            'DetectorDistanceInMeters', 1.0, minimum=0.0
        )
        # Signed beamline coordinate, so deliberately unbounded below: a negative
        # value places the focus upstream of the object. See compute_magnification.
        self.focus_object_distance_m = self._group.create_real_parameter(
            'FocusObjectDistanceInMeters', 0.0
        )
        self.photon_energy_eV = self._group.create_real_parameter(
            'PhotonEnergyInElectronVolts', 10000.0, minimum=0.0
        )
        self.probe_photon_count = self._group.create_real_parameter(
            'ProbePhotonCount', 0.0, minimum=0.0
        )
        self.exposure_time_s = self._group.create_real_parameter(
            'ExposureTimeInSeconds', 0.0, minimum=0.0
        )
        self.mass_attenuation_m2_per_kg = self._group.create_real_parameter(
            'MassAttenuationSquareMetersPerKilogram', 0.0, minimum=0.0
        )
        self.tomography_angle_deg = self._group.create_real_parameter(
            'TomographyAngleInDegrees', 0.0
        )
        # The APS 4-ID POLAR XMCD sample tilt: stored and persisted, read by no computation,
        # and unrelated to the scattering geometry below.
        self.tilt_angle_deg = self._group.create_real_parameter('TiltAngleInDegrees', 0.0)
        self.polarization = self._group.create_string_parameter('Polarization', '')
        # An ExitWavePropagation value; an unknown one reads as Fraunhofer.
        self.exit_wave_propagation = self._group.create_string_parameter(
            'ExitWavePropagation', 'fraunhofer'
        )
        # Zero means the I0 the probe positions carry is uncalibrated.
        self.i0_photons_per_count = self._group.create_real_parameter(
            'I0PhotonsPerCount', 0.0, minimum=0.0
        )
        # ScatteringGeometry. Forward by default; off axis, positions and model probes are
        # carried into the exit frame where they enter a product.
        self.two_theta_deg = self._group.create_real_parameter(
            'TwoThetaInDegrees', 0.0, minimum=-180.0, maximum=180.0
        )
        self.detector_gamma_deg = self._group.create_real_parameter(
            'DetectorGammaInDegrees', 0.0, minimum=-90.0, maximum=90.0
        )
        self.incidence_angle_deg = self._group.create_real_parameter(
            'IncidenceAngleInDegrees', 90.0, minimum=-180.0, maximum=180.0
        )

        # Estimate the defocus from the data when a new product that is not near field
        # states no focus, which sets focus_object_distance_m above, the one statement of the
        # defocus: the parallax between bright-field images where it resolves, else the
        # defocus at which the probe fills half its window, floored so the probe spans the
        # step between probe positions. On by default, because the defocus is a guess no
        # instrument knows in advance; it costs one binned pass over the patterns.
        self.estimate_defocus_from_parallax = self._group.create_boolean_parameter(
            'EstimateDefocusFromParallax', True
        )
        self.parallax_bin_size_px = self._group.create_integer_parameter(
            'ParallaxBinSizeInPixels', 4, minimum=1
        )
        self.parallax_min_significance = self._group.create_real_parameter(
            'ParallaxMinSignificance', 3.0, minimum=0.0
        )
        self.parallax_min_defocus_dof = self._group.create_real_parameter(
            'ParallaxMinDefocusDof', 1.0, minimum=0.0
        )
        self.parallax_rtol = self._group.create_real_parameter('ParallaxRtol', 0.5, minimum=0.0)
        # Refine a resolved parallax defocus to the one whose average-pattern probe best
        # explains the patterns; it keeps the parallax value near focus. Off by default:
        # it costs a minute or more, and the reconstruction refines the probe regardless.
        self.refine_defocus_by_autofocus = self._group.create_boolean_parameter(
            'RefineDefocusByAutofocus', False
        )

    def _update(self, observable: Observable) -> None:
        if observable is self._group:
            self.notify_observers()
