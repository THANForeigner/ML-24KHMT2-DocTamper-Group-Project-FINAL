#!/usr/bin/env python3
"""Refresh Kaggle checkpoint backup status; never starts transfers or handles run03."""
import csv
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/retraining_logs/swin_backup_20261211'
EPOCHS = ROOT / 'checkpoints/swin_uper/run_01_swin_uper_tuned/epochs'
MANIFEST = ROOT / 'docs/audits/swin_kaggle_v5/checkpoint_manifest.csv'
EXPECTED_BYTES = 242478283


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


rows = list(csv.DictReader(MANIFEST.open(newline='')))
previous = json.loads((OUT / 'backup_status.json').read_text()) if (OUT / 'backup_status.json').exists() else {}
started = previous.get('started_utc', datetime.now(timezone.utc).isoformat())
verified, pending = [], []
for row in rows:
    p = EPOCHS / row['filename']
    digest = sha(p) if p.is_file() and p.stat().st_size == EXPECTED_BYTES else None
    if digest == row['sha256']:
        verified.append({'filename': p.name, 'epoch': int(row['epoch']), 'bytes': p.stat().st_size,
                         'sha256': digest, 'verified': True})
    else:
        pending.append(row['filename'])
downloaders = []
for pid in Path('/proc').iterdir():
    if pid.name.isdigit():
        try:
            args = [x.decode(errors='replace') for x in (pid / 'cmdline').read_bytes().split(b'\0') if x]
            if int(pid.name) != os.getpid() and any(x.endswith('/python') or x.endswith('/python3') for x in args[:1]) and 'scripts/download_swin_epoch_checkpoints.py' in args:
                downloaders.append(int(pid.name))
        except (OSError, PermissionError):
            pass
value = {
    'started_utc': started,
    'updated_utc': datetime.now(timezone.utc).isoformat(),
    'run03': {'state': 'not_requested', 'files_pending': [],
              'reason': 'User requested Kaggle epoch checkpoints only; Colab run03 transfer was canceled.'},
    'kaggle_run01': {
        'source_url': 'https://www.kaggle.com/code/fazeisfaze/swin-uper?scriptVersionId=379844596',
        'expected_epochs': len(rows), 'expected_bytes_per_file': EXPECTED_BYTES,
        'local_verified_epochs': len(verified), 'verified_files': verified,
        'files_pending': pending,
        'partial_files': [{'filename': p.name, 'bytes': p.stat().st_size} for p in sorted(EPOCHS.glob('*.part'))],
        'downloader_running': bool(downloaders), 'downloader_pids': downloaders,
        'completed_utc': datetime.now(timezone.utc).isoformat() if not pending else None
    }
}
tmp = OUT / 'backup_status.tmp'
tmp.write_text(json.dumps(value, indent=2) + '\n')
os.replace(tmp, OUT / 'backup_status.json')
print(f"Kaggle run01: {len(verified)}/{len(rows)} SHA-256 verified; pending={len(pending)}; downloader_pids={downloaders}")
