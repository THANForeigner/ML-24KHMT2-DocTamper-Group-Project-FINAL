#!/usr/bin/env python3
"""Restore and resume the paused Drive-backed CAT-Net run on local CUDA."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / 'results/retraining_logs/catnet_local_resume_20261211'
RUN = 'run_02_full_learning_curves'


def write_status(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps({**value, 'updated_utc': datetime.now(timezone.utc).isoformat()}, indent=2) + '\n')
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, required=True,
                        help='extracted Drive export containing results/ and checkpoints/')
    args = parser.parse_args()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    status_path = LOG_DIR / 'launcher_status.json'
    restore_command = [sys.executable, str(ROOT / 'scripts/restore_catnet_checkpoint.py'),
                       '--source-root', str(args.source_root.resolve()), '--install']
    env = {**os.environ, 'PYTHONPATH': str(ROOT / 'src'), 'PYTHONUNBUFFERED': '1',
           'PYTORCH_ALLOC_CONF': 'expandable_segments:True', 'MPLBACKEND': 'Agg'}

    write_status(status_path, {'state': 'restoring_checkpoint', 'pid': os.getpid(),
                               'run_id': RUN, 'command': restore_command})
    with (LOG_DIR / 'restore.log').open('w') as log:
        restored = subprocess.run(restore_command, cwd=ROOT, env=env, stdout=log,
                                  stderr=subprocess.STDOUT, check=False)
    if restored.returncode:
        write_status(status_path, {'state': 'restore_failed', 'pid': os.getpid(),
                                   'run_id': RUN, 'exit_code': restored.returncode})
        raise SystemExit(restored.returncode)

    training_command = [sys.executable, '-m', 'doctamper.training.retrain',
                        '--model', 'catnet', '--run-id', RUN, '--epochs', '30',
                        '--batch', '4', '--workers', '2']
    write_status(status_path, {'state': 'starting_local_resume', 'pid': os.getpid(),
                               'run_id': RUN, 'command': training_command,
                               'restore_log': str(LOG_DIR / 'restore.log')})
    log_path = LOG_DIR / 'training_catnet.log'
    with log_path.open('a', buffering=1) as log:
        process = subprocess.Popen(training_command, cwd=ROOT, env=env,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, bufsize=1)
        write_status(status_path, {'state': 'running', 'pid': os.getpid(),
                                   'training_pid': process.pid, 'run_id': RUN,
                                   'command': training_command,
                                   'log': str(log_path.relative_to(ROOT)),
                                   'restored_from_epoch': json.loads(
                                       (ROOT / 'results/vietnam/catnet' / RUN / 'hardware_transition.json').read_text()
                                   )['source_epoch']})
        for line in process.stdout:
            log.write(line)
            print(line, end='', flush=True)
            stripped = line.strip()
            if stripped.startswith('{'):
                try:
                    item = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
                if item.get('state') == 'training':
                    write_status(status_path, {'state': 'running', 'pid': os.getpid(),
                                               'training_pid': process.pid, 'run_id': RUN,
                                               'restored_from_epoch': json.loads(
                                                   (ROOT / 'results/vietnam/catnet' / RUN / 'hardware_transition.json').read_text()
                                               )['source_epoch'], **item,
                                               'log': str(log_path.relative_to(ROOT))})
                elif item.get('epoch_complete'):
                    row = item['epoch_complete']
                    write_status(status_path, {'state': 'running', 'pid': os.getpid(),
                                               'training_pid': process.pid, 'run_id': RUN,
                                               'restored_from_epoch': json.loads(
                                                   (ROOT / 'results/vietnam/catnet' / RUN / 'hardware_transition.json').read_text()
                                               )['source_epoch'],
                                               'completed_epoch': row['epoch'],
                                               'epoch_duration_sec': row['epoch_duration_sec'],
                                               'peak_vram_mb': row['peak_vram_mb'],
                                               'best_epoch': item.get('best_epoch'),
                                               'log': str(log_path.relative_to(ROOT))})
        return_code = process.wait()

    if return_code:
        write_status(status_path, {'state': 'training_failed', 'pid': os.getpid(),
                                   'training_pid': process.pid, 'run_id': RUN,
                                   'exit_code': return_code, 'log': str(log_path.relative_to(ROOT))})
        raise SystemExit(return_code)
    final = json.loads((ROOT / 'results/vietnam/catnet' / RUN / 'status.json').read_text())
    if final.get('state') != 'completed' or final.get('smoke') is not False:
        write_status(status_path, {'state': 'training_finished_without_completed_artifacts',
                                   'pid': os.getpid(), 'run_id': RUN, 'run_status': final})
        raise SystemExit('Training exited zero but run status is not completed')
    write_status(status_path, {'state': 'completed', 'pid': os.getpid(),
                               'run_id': RUN, 'epochs_completed': final['epochs_completed'],
                               'best_epoch': final['best_epoch'],
                               'checkpoint_sha256': final['checkpoint_sha256'],
                               'log': str(log_path.relative_to(ROOT))})


if __name__ == '__main__':
    main()
