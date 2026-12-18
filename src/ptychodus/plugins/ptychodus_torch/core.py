from __future__ import annotations

from ...api.reconstruct import Reconstructor, ReconstructorLibrary


class PtychodusTorchReconstructorLibrary(ReconstructorLibrary):
    """ptychodus's own algorithms on PyTorch, holding nothing but the names it is built from.

    Only the spectral object refinement, :func:`ptychodus.api.simulate.object.generate_spectral_object`
    on a CUDA device when PyTorch sees one, else the CPU. It needs PyTorch alone, so it is
    available wherever a ``ptychi`` or ``ptychi-cuda*`` extra is installed, whose index
    pinning chooses the PyTorch build.
    """

    def __init__(self) -> None:
        # Named for this package rather than for ptychodus: a logger called "ptychodus"
        # is the parent of every module logger in the package.
        super().__init__('ptychodus.plugins.ptychodus_torch', 'torch', requires=('torch',))

    def _build(self) -> list[Reconstructor]:
        # Deferred so that importing this module costs nothing: the reconstructor's
        # reconstruct reaches for torch.
        from .reconstructor import SpectralReconstructor

        return [SpectralReconstructor()]
