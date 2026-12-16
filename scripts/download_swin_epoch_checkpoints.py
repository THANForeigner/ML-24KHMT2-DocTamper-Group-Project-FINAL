#!/usr/bin/env python3
"""Resume and SHA-256 verify Kaggle Swin epoch checkpoints."""
import csv
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
OUT = ROOT / 'results/retraining_logs/swin_backup_20261211'
EPOCHS = ROOT / 'checkpoints/swin_uper/run_01_swin_uper_tuned/epochs'
MANIFEST = ROOT / 'docs/audits/swin_kaggle_v5/checkpoint_manifest.csv'
SOURCE = 'https://www.kaggle.com/code/fazeisfaze/swin-uper?scriptVersionId=379844596'
URL = 'https://www.kaggle.com/api/v1/kernels/output/download/fazeisfaze/swin-uper/swin_uper_workspace/checkpoints/run_01_swin_uper_tuned/epochs/{name}?versionNumber=5'
EXPECTED_BYTES = 242478283


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    os.replace(tmp, path)


def make_status(rows, started, active=None, attempt=None, error=None, last_rate=0):
    verified, pending = [], []
    for row in rows:
        p = EPOCHS / row['filename']
        if p.exists() and p.stat().st_size == EXPECTED_BYTES and sha(p) == row['sha256']:
            verified.append({'filename': p.name, 'epoch': int(row['epoch']), 'bytes': p.stat().st_size,
                             'sha256': row['sha256'], 'verified': True})
        else:
            pending.append(row['filename'])
    parts = [{'filename': p.name, 'bytes': p.stat().st_size} for p in sorted(EPOCHS.glob('*.part'))]
    value = {
        'started_utc': started, 'updated_utc': now(),
        'run03': {'state': 'not_requested', 'files_pending': [],
                  'reason': 'User requested Kaggle epoch checkpoints only; Colab run03 transfer was canceled.'},
        'kaggle_run01': {'source_url': SOURCE, 'expected_epochs': len(rows),
                         'expected_bytes_per_file': EXPECTED_BYTES,
                         'local_verified_epochs': len(verified), 'verified_files': verified,
                         'files_pending': pending, 'partial_files': parts,
                         'downloader_running': True, 'active_file': active,
                         'attempt': attempt, 'last_error': error,
                         'last_observed_bytes_per_second': round(last_rate, 1),
                         'completed_utc': now() if not pending else None}
    }
    write_json(OUT / 'backup_status.json', value)
    return len(verified), pending, parts


def download(row, session):
    name = row['filename']
    final = EPOCHS / name
    part = EPOCHS / (name + '.part')
    if final.exists() and final.stat().st_size == EXPECTED_BYTES and sha(final) == row['sha256']:
        return
    if final.exists():
        # Preserve unexpected data for inspection; only the .part file is resumed.
        final.rename(final.with_name(final.name + '.unverified'))
    failures = 0
    while True:
        offset = part.stat().st_size if part.exists() else 0
        if offset > EXPECTED_BYTES:
            part.rename(part.with_name(part.name + '.oversize'))
            offset = 0
        headers = {'Range': f'bytes={offset}-'} if offset else {}
        started = time.monotonic()
        received = 0
        try:
            with session.get(URL.format(name=name), headers=headers, stream=True,
                             timeout=(25, 90), allow_redirects=True) as response:
                if offset:
                    cr = response.headers.get('Content-Range', '')
                    if response.status_code != 206 or not cr.startswith(f'bytes {offset}-') or not cr.endswith(f'/{EXPECTED_BYTES}'):
                        # A 200 means Range was ignored: restart safely by replacing, never append.
                        if response.status_code == 200:
                            offset = 0
                        else:
                            raise RuntimeError(f'Invalid resume response: HTTP {response.status_code}, Content-Range={cr!r}')
                else:
                    response.raise_for_status()
                    if response.status_code == 206:
                        cr = response.headers.get('Content-Range', '')
                        if not cr.startswith('bytes 0-') or not cr.endswith(f'/{EXPECTED_BYTES}'):
                            raise RuntimeError(f'Invalid initial Content-Range: {cr!r}')
                    elif response.status_code != 200:
                        raise RuntimeError(f'Unexpected HTTP {response.status_code}')
                mode = 'ab' if offset else 'wb'
                with part.open(mode) as f:
                    # Small yields make useful progress durable even when Kaggle
                    # closes a response before its advertised range completes.
                    for block in response.iter_content(128 * 1024):
                        if not block:
                            continue
                        f.write(block)
                        received += len(block)
                        if received % (16 * 1024 * 1024) < len(block):
                            f.flush()
                            rate = received / max(time.monotonic() - started, .001)
                            make_status(rows_all, started_utc, name, failures + 1, None, rate)
                    f.flush()
                    os.fsync(f.fileno())
            size = part.stat().st_size
            if size != EXPECTED_BYTES:
                raise RuntimeError(f'Incomplete response: {size}/{EXPECTED_BYTES} bytes')
            actual = sha(part)
            if actual != row['sha256']:
                raise RuntimeError(f'SHA-256 mismatch: {actual}')
            os.replace(part, final)
            print(f'VERIFIED {row["epoch"]}/21 {name} bytes={size} sha256={actual}', flush=True)
            return
        except Exception as exc:
            failures += 1
            rate = received / max(time.monotonic() - started, .001)
            print(f'RETRY {name} attempt={failures} bytes_received={received} partial={part.stat().st_size if part.exists() else 0} rate_Bps={rate:.1f}: {exc}', flush=True)
            make_status(rows_all, started_utc, name, failures, repr(exc), rate)
            time.sleep(min(60, 3 * failures))


rows_all = list(csv.DictReader(MANIFEST.open(newline='')))
started_utc = now()
EPOCHS.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
print('Manifest epochs:', len(rows_all), flush=True)
with requests.Session() as session:
    session.headers.update({'User-Agent': 'Mozilla/5.0 SwinCheckpointBackup/1.0'})
    for row in rows_all:
        download(row, session)
verified, pending, parts = make_status(rows_all, started_utc, active=None)
if pending:
    raise RuntimeError(f'Pending files remain: {pending}')
print(f'COMPLETE {verified}/21 checkpoints SHA-256 verified', flush=True)
