"""ptychodus's own PyTorch reconstructors, discovered as a plugin rather than named in a composition root."""

from ptychodus.api.plugins import PluginRegistry

from .core import PtychodusTorchReconstructorLibrary

__all__ = [
    'PtychodusTorchReconstructorLibrary',
]


def register_plugins(registry: PluginRegistry) -> None:
    registry.reconstructor_libraries.register_plugin(
        PtychodusTorchReconstructorLibrary(),
        simple_name='ptychodus-torch',
        display_name='ptychodus-torch',
    )
