#!/usr/bin/env python3
"""Download only CAT-Net resume checkpoints and their run metadata from Colab Drive.

Requires the parent-authentication marker created after Colab CLI reauthentication.
The script does not execute remote training code or change the Colab runtime.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
DRIVE_ROOT = '/content/drive/MyDrive/DocTamper_Group6_CATNetV2_20261211/workspace'
RUN = 'run_02_full_learning_curves'

FILES = [
    f'results/vietnam/catnet/{RUN}/model_config.json',
    f'results/vietnam/catnet/{RUN}/environment.json',
    f'results/vietnam/catnet/{RUN}/status.json',
    f'results/vietnam/catnet/{RUN}/metrics/train_history.csv',
    f'results/vietnam/catnet/{RUN}/figures/training_curves.png',
    f'checkpoints/catnet/{RUN}/last.pth.sha256',
    f'checkpoints/catnet/{RUN}/best.pth.sha256',
    f'checkpoints/catnet/{RUN}/last.pth',
    f'checkpoints/catnet/{RUN}/best.pth',
]


def sha(path: Path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', help='defaults to the session in the parent auth marker')
    args = parser.parse_args()
    marker = ROOT / 'results/retraining_logs/catnet_colab_20261211/auth_ready.json'
    if not marker.is_file():
        raise SystemExit(f'Waiting for parent auth marker: {marker}')
    auth = json.loads(marker.read_text())
    if auth.get('state') != 'ready':
        raise SystemExit(f'Colab auth marker is not ready: {auth}')
    session = args.session or auth.get('session')
    if not session:
        raise SystemExit('Auth marker lacks the authenticated Colab session name')
    executable = shutil.which('colab')
    if not executable:
        raise SystemExit('colab CLI is not available on PATH after auth marker')

    base = ROOT / 'results/retraining_logs/catnet_local_resume_20261211/staging'
    export_root = base / 'drive_export'
    log_path = base / 'download.log'
    base.mkdir(parents=True, exist_ok=True)
    status_path = base / 'download_status.json'
    audit = {'state': 'downloading', 'session': session, 'drive_root': DRIVE_ROOT,
             'run_id': RUN, 'auth_marker': str(marker.relative_to(ROOT)), 'files': {},
             'started_utc': datetime.now(timezone.utc).isoformat()}
    atomic_json(status_path, audit)
    with log_path.open('a', buffering=1) as log:
        for relative in FILES:
            destination = export_root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            remote = DRIVE_ROOT + '/' + relative
            command = [executable, 'download', '-s', session, remote, str(destination) + '.partial']
            last_error = None
            for attempt in range(1, 4):
                log.write(f'{datetime.now(timezone.utc).isoformat()} attempt={attempt} {command!r}\n')
                proc = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                      timeout=3600, check=False)
                candidate = Path(str(destination) + '.partial')
                if proc.returncode == 0 and candidate.is_file():
                    candidate.replace(destination)
                    last_error = None
                    break
                last_error = f'colab download exit={proc.returncode}, output={candidate.exists()}'
                candidate.unlink(missing_ok=True)
                time.sleep(5 * attempt)
            if last_error:
                audit.update(state='download_failed', failed_file=relative, error=last_error,
                             updated_utc=datetime.now(timezone.utc).isoformat())
                atomic_json(status_path, audit)
                raise RuntimeError(last_error)
            audit['files'][relative] = {'size': destination.stat().st_size, 'sha256': sha(destination)}
            if relative.endswith('.pth'):
                sidecar = destination.with_name(destination.name + '.sha256')
                expected = sidecar.read_text().strip().split()[0]
                actual = audit['files'][relative]['sha256']
                if expected != actual:
                    audit.update(state='hash_mismatch', failed_file=relative,
                                 expected_sha256=expected, actual_sha256=actual,
                                 updated_utc=datetime.now(timezone.utc).isoformat())
                    atomic_json(status_path, audit)
                    raise ValueError(f'SHA-256 mismatch for {relative}')
            audit.update(last_downloaded=relative, updated_utc=datetime.now(timezone.utc).isoformat())
            atomic_json(status_path, audit)

    audit.update(state='downloaded_and_hash_verified', completed_utc=datetime.now(timezone.utc).isoformat(),
                 staging_root=str(export_root))
    atomic_json(status_path, audit)
    print(json.dumps({'state': audit['state'], 'staging_root': str(export_root),
                      'last_sha256': audit['files'][f'checkpoints/catnet/{RUN}/last.pth']['sha256'],
                      'best_sha256': audit['files'][f'checkpoints/catnet/{RUN}/best.pth']['sha256']}, indent=2))


if __name__ == '__main__':
    main()
