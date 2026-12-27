# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the isolated sanitizer fixtures, including both allocation failures and hostile snapshot paths: those the
build made, named as arguments (quality_regressions names every case of its MODELS), else every one."""
from pathlib import Path
import subprocess
import sys
import tempfile

PROGRAMS = Path('build/debug/check_cases/quality')
CASES = ('snapshot_size', 'tp_load_null', 'tp_load_callback', 'exl3_allocation',
         'engine_descriptor', 'router_failure', 'replica_receipt_binding', 'replica_lag_choice',
         'oracle_child_files', 'format_without_cut', 'codebook_made_up')
PATH_CASES = ('fifo_read', 'fifo_load', 'symlink_read', 'symlink_load',
              'nonregular_read', 'nonregular_match', 'partial_regular', 'partial_symlink',
              'memory_read', 'memory_load', 'directory_safe', 'directory_group', 'directory_other', 'directory_owner',
              'directory_symlink', 'directory_version_group', 'directory_version_other',
              'directory_version_owner', 'directory_version_symlink')
TIMEOUT_SECONDS = 30
BUILT = set(sys.argv[1:]) or set(CASES) | {'snapshot_paths'}


def run(name, *arguments):
    print('QUALITY_REGRESSION', name, *arguments, flush=True)
    subprocess.run([str(PROGRAMS / name), *arguments], check=True, timeout=TIMEOUT_SECONDS)


for case in CASES:
    if case in BUILT:
        run(case)
if 'exl3_allocation' in BUILT:
    run('exl3_allocation', '2')
for case in PATH_CASES if 'snapshot_paths' in BUILT else ():
    with tempfile.TemporaryDirectory(prefix='anemone_snapshot_paths_') as directory:
        run('snapshot_paths', case, directory)
