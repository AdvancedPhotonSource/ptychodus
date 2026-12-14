#!/usr/bin/env python
"""Reconstruct one APS 2-ID-D Bionanoprobe ptychography dataset through the ptychodus api.

The Bionanoprobe writes one detector HDF5 per scan line beside an EPICS MDA file: named
``scanNNN_NNN.h5`` and counted from 1 until 2021, ``bnp_flyNNNN_NNNNNN.h5`` and counted from 0
since. Its positions are in micrometers, where the 2-ID-E microprobe uses millimeters, and its
frames carry enough invalid-pixel markers that the beam center cannot be estimated without
cutting them first.

Patterns and positions pair line-major, so a line's patterns pair only with its own row. Line
files that record a different line, files past the scan's last row, and lines shorter than a
full line are left out, as the beamline's own preprocessing leaves them; the log names them.
I0 is the upstream ion chamber over the elapsed time, from the MDA.

Patterns whose detector sums lie more than 7.4 median absolute deviations from the median
(a robust 5 sigma, the beamline's threshold) are dropped by default. When the Eiger exposes
for as long as the scaler counts, the first points of every line, where the stage
accelerates, are overexposed, and left in they collapse the reconstructed probe; with a
fixed exposure the filter drops nothing. ``--drop-line-leading-patterns 10`` drops those
columns outright, as the 2026-3 beamline scripts do.

Scope and limitations
---------------------

- One scan, stock LSQML unless ``--options`` names something else.
- Output is a ptychodus product HDF5. Feeding it back as ``--probe-file`` on the next
  scan is the intended warm start.
- No GPU selection or thread-count side effects. Choose a device with
  ``CUDA_VISIBLE_DEVICES`` in the environment.
- Positions carry their file-provided index, so patterns and positions pair through
  :func:`prepare_reconstruct_input` rather than by array order.
- Geometry resolves in one order -- command line, then the file, then a built-in
  fallback -- and the source of each value is logged.
"""

from __future__ import annotations

import sys

from ptychodus.api.exit_codes import ExitCode
from ptychodus.cli._reconstruct_standard import (
    InstrumentProfile,
    run_standard_reconstruction,
)

PROFILE = InstrumentProfile(
    logger_name='reconstruct_bnp',
    description='APS 2-ID-D Bionanoprobe ptychography reconstruction via the ptychodus api.',
    product_name='bnp-reconstruct',
    diffraction_reader='APS_BNP',
    position_reader='APS_BNP',
    diffraction_file_help=(
        'Any member of the bnp_flyNNNN_NNNNNN.h5 (or older scanNNN_NNN.h5) series; the rest are '
        'globbed.'
    ),
    position_file_help=(
        'EPICS MDA file, normally mda/bnp_flyNNNN.mda, or for a pre-APS-U scan its XRF map, '
        'img.dat/bnp_flyNNNN.mda.h5.'
    ),
    fzp_preset_help=(
        'Zone-plate preset to generate the initial probe from. None is verified for this '
        'instrument. Empty by default, so the initial probe is generated from the mean pattern. '
        'Ignored with --probe-file.'
    ),
    default_detector_distance_m=2.06,
    offers_pattern_filters=True,
    default_dp_mad_k=7.4,
)


def main() -> ExitCode:
    return run_standard_reconstruction(PROFILE)


if __name__ == '__main__':
    sys.exit(main())
