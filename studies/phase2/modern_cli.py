"""Run the unchanged modern training CLI and record its actual subprocess exit.

Only the parent writes *_external_exit.json, after wait() returns. A producer's
finally receipt is not evidence that manifest publication or CLI printing worked.
Missing/failed observer evidence forbids public retention of the entire run.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import modern_train as modern

MODULE = Path(__file__).resolve()
SCHEMA = 'phase2_modern_external_cli_exit/1'


def run(config, *, resume=False, stop_after=None):
    path = Path(config).resolve(strict=True)
    config_binding = modern._file(path)
    cfg = modern.preflight(modern._json(path))
    observer = modern._file(MODULE)
    command = [sys.executable, str(modern.MODULE), 'train', '--config', str(path)]
    if resume:
        command.append('--resume')
    if stop_after is not None:
        command.extend(['--stop-after', str(stop_after)])
    started = time.time()
    process = subprocess.Popen(command)
    code = process.wait()
    exited = time.time()
    launches = []
    for candidate in (modern.SCRATCH / 'launches').glob(cfg['run_id'] + '_*.json'):
        if re.fullmatch(re.escape(cfg['run_id']) + r'_\d+\.json', candidate.name):
            launch = modern._json(candidate)
            if launch['pid'] == process.pid and started <= launch['started_unix'] <= exited:
                launches.append(candidate)
    if len(launches) != 1:
        raise RuntimeError(f'Exited CLI {process.pid} code {code} has no unique authenticated launch; no retention permission')
    launch = launches[0]
    receipt = launch.with_name(launch.stem + '_external_exit.json')
    value = {'schema': SCHEMA, 'observer': observer, 'observer_pid': os.getpid(),
             'launch': modern._file(launch), 'config': config_binding,
             'child_pid': process.pid, 'command': command, 'exit_code': code,
             'started_unix': started, 'exited_unix': exited}
    with receipt.open('x') as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    modern._sync_directory(receipt.parent)
    return {'exit_code': code, 'external_exit': modern._file(receipt)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--stop-after', type=int)
    args = parser.parse_args()
    result = run(args.config, resume=args.resume, stop_after=args.stop_after)
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)
    return 0 if result['exit_code'] == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
