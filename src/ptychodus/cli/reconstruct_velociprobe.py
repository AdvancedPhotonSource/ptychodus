#!/usr/bin/env python
"""Reconstruct one APS VelociProbe ptychography dataset through the ptychodus api.

The VelociProbe was at 2-ID-D before APS-U and is at 33-ID-C since; both eras' files are read.
The master file records its own detector distance, energy, pixel pitch and beam center, so the
built-in fallbacks below are rarely reached. A distance recorded in millimeters is read as such,
and one recorded as 0 is left unknown, to be given with ``--detector-distance-m``. It is the one
instrument here with a verified zone-plate preset.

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
    logger_name='reconstruct_velociprobe',
    description='APS VelociProbe (2-ID-D, 33-ID-C) ptychography reconstruction via the ptychodus api.',
    product_name='velociprobe-reconstruct',
    diffraction_reader='APS_Velociprobe',
    position_reader='APS_Velociprobe_PE',
    diffraction_file_help='VelociProbe master HDF5 file (fly###_master.h5).',
    position_file_help='Position-encoder text file (fly###_0.txt).',
    fzp_preset_help=(
        'Zone-plate preset to generate the initial probe from, e.g. "APS 33-ID-C VelociProbe". '
        'Empty by default, so the initial probe is generated from the mean pattern. Ignored with '
        '--probe-file.'
    ),
)


def main() -> ExitCode:
    return run_standard_reconstruction(PROFILE)


if __name__ == '__main__':
    sys.exit(main())
