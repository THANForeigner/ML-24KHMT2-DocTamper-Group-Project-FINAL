#!/usr/bin/env python3
"""Validate and install an existing CAT-Net run for a local checkpoint resume.

The source tree must preserve the repository-relative paths under an extracted
Drive export (results/vietnam/catnet/<RUN_ID>, checkpoints/catnet/<RUN_ID>).
This script never rewrites a pre-existing local run.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
RUN = 'run_02_full_learning_curves'
EXPECTED_TRAINER = 'fc1bfa105170d3d5d429992d9784ffaeec11227927393d1f0edfb28f2daa5ab9'
EXPECTED_PRETRAINED = 'f82aaafdd1142775231feedcea0bb7027f7370561d9e8d107465454001865989'


def sha(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text())


def verify(source: Path):
    result = source / 'results/vietnam/catnet' / RUN
    checkpoints = source / 'checkpoints/catnet' / RUN
    required = [result / 'model_config.json', result / 'environment.json',
                result / 'metrics/train_history.csv', checkpoints / 'last.pth',
                checkpoints / 'best.pth', checkpoints / 'last.pth.sha256',
                checkpoints / 'best.pth.sha256']
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError('CAT resume export is incomplete: ' + ', '.join(missing))

    config = read_json(result / 'model_config.json')
    training = config['training']
    expected = {'model': 'catnet', 'seed': 42, 'max_epochs': 30,
                'physical_batch': 4, 'effective_batch': 8, 'workers': 2,
                'patience': 6, 'lr': 1e-5, 'smoke': False, 'optimizer': 'AdamW'}
    mismatches = {key: (training.get(key), value) for key, value in expected.items()
                  if training.get(key) != value}
    if mismatches:
        raise ValueError(f'Colab training config does not match authorized run: {mismatches}')
    if config.get('trainer_sha256') != EXPECTED_TRAINER:
        raise ValueError(f"Trainer hash mismatch: {config.get('trainer_sha256')}")
    if config.get('manifest_sha256') != sha(ROOT / 'data/vietnam_v02_manifest.csv'):
        raise ValueError('Manifest hash mismatch')
    if config.get('initialization', {}).get('sha256') != EXPECTED_PRETRAINED:
        raise ValueError('CAT pretrained initialization hash mismatch')

    local_models = ROOT / 'src/doctamper/models'
    stale = {}
    for relative, digest in config.get('source_hashes', {}).items():
        if '/catnet/' not in relative:
            continue
        path = ROOT / relative
        if not path.is_file() or sha(path) != digest:
            stale[relative] = digest
    if stale:
        raise ValueError(f'CAT model source differs from checkpoint run: {stale}')
    if sha(ROOT / 'src/doctamper/training/retrain.py') != EXPECTED_TRAINER:
        raise ValueError('Local immutable trainer does not match Colab checkpoint trainer')

    import torch
    checkpoint = torch.load(checkpoints / 'last.pth', map_location='cpu', weights_only=False)
    needed = {'state_dict', 'optimizer', 'scheduler', 'scaler', 'history', 'best',
              'best_epoch', 'bad', 'updates', 'rng', 'run_config', 'epoch'}
    absent = needed - checkpoint.keys()
    if absent:
        raise ValueError(f'Checkpoint lacks resume state: {sorted(absent)}')
    epoch = int(checkpoint['epoch'])
    history = checkpoint['history']
    if epoch < 1 or len(history) != epoch:
        raise ValueError(f'Checkpoint/history epoch mismatch: epoch={epoch}, rows={len(history)}')
    if checkpoint['run_config'] != training:
        raise ValueError('Checkpoint run_config differs from model_config.json')
    if any(int(row['epoch']) != index for index, row in enumerate(history, 1)):
        raise ValueError('Checkpoint history epochs are non-consecutive')

    with (result / 'metrics/train_history.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != epoch or [int(row['epoch']) for row in rows] != list(range(1, epoch + 1)):
        raise ValueError('CSV history does not match checkpoint history')
    for checkpoint_row, csv_row in zip(history, rows):
        for key, value in checkpoint_row.items():
            if key not in csv_row or abs(float(csv_row[key]) - float(value)) > 1e-10:
                raise ValueError(f'CSV/checkpoint history differs at epoch {checkpoint_row["epoch"]}, {key}')

    files = {}
    for path in sorted([*result.rglob('*'), *checkpoints.rglob('*')]):
        if path.is_file() and not path.name.endswith('.tmp') and not path.name.endswith('.uploading'):
            files[str(path.relative_to(source))] = {'size': path.stat().st_size, 'sha256': sha(path)}
    for name in ['last.pth', 'best.pth']:
        sidecar_digest = (checkpoints / f'{name}.sha256').read_text().strip().split()[0]
        if sidecar_digest != files[str((checkpoints / name).relative_to(source))]['sha256']:
            raise ValueError(f'Drive {name} SHA-256 sidecar mismatch')

    return {'source_run_id': RUN, 'source_epoch': epoch, 'best_epoch': checkpoint['best_epoch'],
            'bad_epochs': checkpoint['bad'], 'updates': checkpoint['updates'],
            'last_sha256': files[str((checkpoints / 'last.pth').relative_to(source))]['sha256'],
            'best_sha256': sha(checkpoints / 'best.pth') if (checkpoints / 'best.pth').is_file() else None,
            'files': files, 'source_config': config, 'source_environment': read_json(result / 'environment.json')}


def install(source: Path, verified: dict):
    result_source = source / 'results/vietnam/catnet' / RUN
    checkpoint_source = source / 'checkpoints/catnet' / RUN
    result_target = ROOT / 'results/vietnam/catnet' / RUN
    checkpoint_target = ROOT / 'checkpoints/catnet' / RUN
    if result_target.exists() or checkpoint_target.exists():
        raise FileExistsError('Local run_02 already exists; refusing to overwrite existing history or checkpoints')

    result_target.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_target.parent.mkdir(parents=True, exist_ok=True)
    result_tmp = result_target.with_name(result_target.name + '.restoring')
    checkpoint_tmp = checkpoint_target.with_name(checkpoint_target.name + '.restoring')
    if result_tmp.exists() or checkpoint_tmp.exists():
        raise FileExistsError('A prior interrupted restore staging directory exists; inspect it before retrying')
    try:
        shutil.copytree(result_source, result_tmp)
        shutil.copytree(checkpoint_source, checkpoint_tmp)
        os.replace(result_tmp, result_target)
        os.replace(checkpoint_tmp, checkpoint_target)
    except BaseException:
        shutil.rmtree(result_tmp, ignore_errors=True)
        shutil.rmtree(checkpoint_tmp, ignore_errors=True)
        # If the first rename succeeded but the second failed, keep the installed
        # data for inspection and fail closed rather than deleting user data.
        raise

    session_dir = result_target / 'environment_sessions'
    session_dir.mkdir(exist_ok=True)
    colab_environment = session_dir / 'colab_t4_before_local_resume.json'
    colab_environment.write_text(json.dumps(verified['source_environment'], indent=2) + '\n')
    transition = {
        'state': 'checkpoint_restored_local_resume_ready',
        'run_id': RUN,
        'recorded_utc': datetime.now(timezone.utc).isoformat(),
        'source': 'Google Drive export from paused Colab CAT-Net v2 run',
        'source_environment_file': str(colab_environment.relative_to(ROOT)),
        'source_epoch': verified['source_epoch'],
        'best_epoch': verified['best_epoch'],
        'source_bad_epochs': verified['bad_epochs'],
        'source_last_sha256': verified['last_sha256'],
        'source_best_sha256': verified['best_sha256'],
        'hardware_transition': {'from': verified['source_environment'],
                                'to': 'NVIDIA GeForce RTX 4060 Laptop GPU'},
        'training_config': verified['source_config']['training'],
        'trainer_sha256': EXPECTED_TRAINER,
        'manifest_sha256': verified['source_config']['manifest_sha256'],
        'resume_command': '.venv/bin/python -m doctamper.training.retrain --model catnet --run-id run_02_full_learning_curves --epochs 30 --batch 4 --workers 2',
        'note': 'Restored the same run ID and full optimizer/scheduler/scaler/RNG/history state from the Drive last checkpoint.'
    }
    (result_target / 'hardware_transition.json').write_text(json.dumps(transition, indent=2) + '\n')
    return transition


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--install', action='store_true', help='copy the fully verified run into this repository')
    args = parser.parse_args()
    source = args.source_root.resolve()
    verified = verify(source)
    report = {'verified_utc': datetime.now(timezone.utc).isoformat(), **verified}
    output = ROOT / 'results/retraining_logs/catnet_local_resume_20261211/checkpoint_verification.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'state': 'verified', 'epoch': verified['source_epoch'],
                      'last_sha256': verified['last_sha256'], 'report': str(output)}, indent=2))
    if args.install:
        transition = install(source, verified)
        print(json.dumps({'state': transition['state'], 'run_id': RUN,
                          'source_epoch': verified['source_epoch'],
                          'hardware_transition': transition['hardware_transition']}, indent=2))


if __name__ == '__main__':
    main()
