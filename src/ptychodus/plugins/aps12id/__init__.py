from ptychodus.api.plugins import PluginRegistry

from .scan_file import APS12IDScanDiffractionFileReader, APS12IDScanPositionFileReader


def register_plugins(registry: PluginRegistry) -> None:
    registry.diffraction_file_readers.register_plugin(
        APS12IDScanDiffractionFileReader(),
        simple_name='APS_PtychoSAXS',
    )
    registry.probe_position_file_readers.register_plugin(
        APS12IDScanPositionFileReader(),
        simple_name='APS_PtychoSAXS',
    )
