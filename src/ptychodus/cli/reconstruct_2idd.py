#!/usr/bin/env python
"""Reconstruct one APS 2-ID-D microprobe ptychography dataset through the ptychodus api.

The 2-ID-D microprobe wrote three layouts before APS-U, all read by the ``APS_2IDD`` readers:

- Step and spiral scans (2018--2019): an Eiger master, ``scanNNN_master.h5`` or
  ``spiralNNN_master.h5``, with the scan's EPICS MDA, ``mda/2idd_NNNN.mda``. One frame per
  trigger, paired by running count; I0 is the upstream ion chamber's count at each point.
- Per-line fly scans (2021): one HDF5 per line, ``scanNNN_NNNNNN.h5``, with the scan's MDA,
  paired line-major. I0 is the upstream ion chamber over the elapsed time.
- VelociProbe fly scans (2021--2022), from the VelociProbe's years at 2-ID-D: its master,
  ``flyNNN_master.h5``, with the position-encoder file ``positions/flyNNN_0.txt``. Nothing
  records I0 for them.

The 2018--2019 masters record no detector distance, and the driver assumes none: give
``--detector-distance-m`` when the log reports it unknown.

Scope and limitations
---------------------

- One scan, stock LSQML unless ``--options`` names something else.
- Output is a ptychodus product HDF5. Feeding it back as ``--probe-file`` on the next
  scan is the intended warm start.
- No GPU selection or thread-count side effects. Choose a device with
  ``CUDA_VISIBLE_DEVICES`` in the environment.
- Positions carry their file-provided index, so patterns and positions pair through
  :func:`prepare_reconstruct_input` rather than by array order.
- Geometry resolves in one order -- command line, then the file -- and the source of each
  value is logged.
"""

from __future__ import annotations

import sys

from ptychodus.api.exit_codes import ExitCode
from ptychodus.cli._reconstruct_standard import (
    InstrumentProfile,
    run_standard_reconstruction,
)

PROFILE = InstrumentProfile(
    logger_name='reconstruct_2idd',
    description='APS 2-ID-D Microprobe ptychography reconstruction via the ptychodus api.',
    product_name='2idd-reconstruct',
    diffraction_reader='APS_2IDD',
    position_reader='APS_2IDD',
    diffraction_file_help=(
        'An Eiger master (scanNNN_master.h5, spiralNNN_master.h5 or flyNNN_master.h5) or one of '
        'its data files, or any member of a per-line scanNNN_NNNNNN.h5 series.'
    ),
    position_file_help=(
        "The scan's EPICS MDA file, mda/2idd_NNNN.mda, or for a VelociProbe fly scan its "
        'position-encoder file, positions/flyNNN_0.txt.'
    ),
    fzp_preset_help=(
        'Zone-plate preset to generate the initial probe from, e.g. "APS 2-ID-D". Empty by '
        'default, so the initial probe is generated from the mean pattern. Ignored with '
        '--probe-file.'
    ),
    offers_pattern_filters=True,
)


def main() -> ExitCode:
    return run_standard_reconstruction(PROFILE)


if __name__ == '__main__':
    sys.exit(main())
