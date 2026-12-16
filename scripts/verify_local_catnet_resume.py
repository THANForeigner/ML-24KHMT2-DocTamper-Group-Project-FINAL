#!/usr/bin/env python3
"""Audit a locally resumed CAT-Net run and refresh checkpoint hash sidecars."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
RUN = 'run_02_full_learning_curves'
OUT = ROOT / 'results/vietnam/catnet' / RUN
CK = ROOT / 'checkpoints/catnet' / RUN
SOURCE = ROOT / 'results/retraining_logs/catnet_local_resume_20261211/staging/drive_export/results/vietnam/catnet' / RUN
REPORT = ROOT / 'results/retraining_logs/catnet_local_resume_20261211/final_verification.json'
COUNTS = ('tp', 'fp', 'fn', 'tn')
TYPES = ('Generation', 'CopyMove', 'Splicing')


def read_json(path):
    return json.loads(path.read_text())


def read_csv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def metrics(rows):
    totals = {key: sum(int(row[key]) for row in rows) for key in COUNTS}
    tp, fp, fn, tn = (totals[key] for key in COUNTS)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    iou = tp / max(tp + fp + fn, 1)
    accuracy = (tp + tn) / max(tp + fp + fn + tn, 1)
    return {'IoU': iou, 'Precision': precision, 'Recall': recall,
            'F1-score': f1, 'Accuracy': accuracy, 'counts': totals}


def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-10)


def main():
    errors = []
    status = read_json(OUT / 'status.json')
    config = read_json(OUT / 'model_config.json')
    lock = read_json(OUT / 'metrics/test_lock.json')
    transition = read_json(OUT / 'hardware_transition.json')
    source_rows = read_csv(SOURCE / 'metrics/train_history.csv')
    history = read_csv(OUT / 'metrics/train_history.csv')
    manifest_hash = sha(ROOT / 'data/vietnam_v02_manifest.csv')

    expected_training = {'model': 'catnet', 'seed': 42, 'max_epochs': 30,
                         'physical_batch': 4, 'effective_batch': 8, 'workers': 2,
                         'patience': 6, 'smoke': False}
    if status.get('state') != 'completed' or status.get('smoke') is not False:
        errors.append('Run status is not completed full training.')
    if status.get('epochs_completed') != len(history) or len(history) != 21:
        errors.append('Expected 21 continuous completed epochs.')
    if [int(row['epoch']) for row in history] != list(range(1, len(history) + 1)):
        errors.append('Training history epoch numbers are not continuous.')
    preserved = len(source_rows) == 10 and len(history) >= 10
    if preserved:
        for old, resumed in zip(source_rows, history[:10]):
            if old.keys() != resumed.keys() or any(not close(old[key], resumed[key]) for key in old):
                preserved = False
                break
    if not preserved:
        errors.append('The ten imported Drive history rows changed during resume.')
    if any(config['training'].get(key) != value for key, value in expected_training.items()):
        errors.append('Final training config differs from the authorized resume config.')
    if config['trainer_sha256'] != 'fc1bfa105170d3d5d429992d9784ffaeec11227927393d1f0edfb28f2daa5ab9':
        errors.append('Immutable trainer hash differs from the verified source run.')
    if config['manifest_sha256'] != manifest_hash or lock['manifest_sha256'] != manifest_hash:
        errors.append('Manifest hash mismatch.')
    if transition.get('source_epoch') != 10 or transition.get('run_id') != RUN:
        errors.append('Hardware transition does not identify the imported epoch-10 run.')

    for row in history:
        for value in row.values():
            try:
                if not math.isfinite(float(value)):
                    errors.append(f"Non-finite training history value at epoch {row['epoch']}.")
                    break
            except (TypeError, ValueError):
                errors.append(f"Invalid training history value at epoch {row['epoch']}.")
                break
        for split, samples in [('train', 2973), ('val', 819)]:
            if sum(int(row[f'{split}_{key}']) for key in COUNTS) != samples * 512 * 512:
                errors.append(f"{split} pixel counts do not match the manifest at epoch {row['epoch']}.")

    test_manifest = [r for r in read_csv(ROOT / 'data/vietnam_v02_manifest.csv') if r['split'] == 'test']
    expected_keys = {row['sample_key'] for row in test_manifest}
    if len(expected_keys) != 815:
        errors.append('Local manifest does not contain 815 unique test samples.')
    expected_by_key = {row['sample_key']: row['tamper_type'] for row in test_manifest}
    test_files = {'Original': 'test_per_sample_iou.csv', 'QF=90': 'test_Q90_per_sample.csv',
                  'QF=80': 'test_Q80_per_sample.csv', 'QF=75': 'test_Q75_per_sample.csv'}
    summary_by_condition = {}
    for condition, filename in test_files.items():
        rows = read_csv(OUT / 'metrics' / filename)
        keys = [row['sample_key'] for row in rows]
        if len(rows) != 815 or len(set(keys)) != 815 or set(keys) != expected_keys:
            errors.append(f'{condition}: test rows do not exactly match the 815 manifest samples.')
        if any(expected_by_key.get(row['sample_key']) != row['tamper_type'] for row in rows):
            errors.append(f'{condition}: sample type differs from the test manifest.')
        if any(sum(int(row[key]) for key in COUNTS) != 512 * 512 for row in rows):
            errors.append(f'{condition}: a sample pixel count is not 512x512.')
        summary_by_condition[condition] = metrics(rows)

    metric_table = read_csv(OUT / 'metrics/exp2_finetuned_metrics.csv')
    table_by_category = {row['Category']: row for row in metric_table}
    for category in ('All', *TYPES):
        selected = read_csv(OUT / 'metrics/test_per_sample_iou.csv')
        if category != 'All':
            selected = [row for row in selected if row['tamper_type'] == category]
        derived = metrics(selected)
        observed = table_by_category.get(category)
        if observed is None:
            errors.append(f'Missing test summary category {category}.')
            continue
        for name in ('IoU', 'Precision', 'Recall', 'F1-score', 'Accuracy'):
            if not close(observed[name], derived[name]):
                errors.append(f'{category} test summary {name} differs from per-image counts.')

    robustness = read_csv(OUT / 'metrics/robustness_jpeg.csv')
    if [row['JPEG_Quality'] for row in robustness] != list(test_files):
        errors.append('Robustness table is missing or misordering a JPEG condition.')
    for row in robustness:
        condition = row['JPEG_Quality']
        if condition not in summary_by_condition:
            errors.append(f'Unexpected robustness condition {condition}.')
            continue
        for name in ('IoU', 'Precision', 'Recall', 'F1-score'):
            if not close(row[name], summary_by_condition[condition][name]):
                errors.append(f'{condition} robustness {name} differs from per-image counts.')

    best_hash = sha(CK / 'best.pth')
    last_hash = sha(CK / 'last.pth')
    if best_hash != lock['checkpoint_sha256'] or best_hash != status['checkpoint_sha256']:
        errors.append('Best checkpoint hash differs from test lock or run status.')
    if lock.get('best_epoch') != status.get('best_epoch'):
        errors.append('Best epoch differs between run status and test lock.')
    import torch
    last = torch.load(CK / 'last.pth', map_location='cpu', weights_only=False)
    if int(last.get('epoch', -1)) != len(history) or len(last.get('history', [])) != len(history):
        errors.append('Final last checkpoint epoch/history differs from CSV history.')
    if int(last.get('best_epoch', -1)) != lock['best_epoch'] or int(last.get('bad', -1)) != 6:
        errors.append('Final checkpoint early-stopping state is inconsistent.')
    if last.get('run_config') != config['training']:
        errors.append('Final checkpoint training config differs from model_config.json.')

    # The imported Drive sidecars describe epoch 10. Refresh them for the local
    # epoch-21 last checkpoint and unchanged final best checkpoint.
    (CK / 'best.pth.sha256').write_text(best_hash + '\n')
    (CK / 'last.pth.sha256').write_text(last_hash + '\n')
    curves = OUT / 'figures/training_curves.png'
    if not curves.is_file() or curves.stat().st_size == 0:
        errors.append('Training curve figure is missing or empty.')

    report = {
        'state': 'PASS' if not errors else 'FAIL',
        'verified_utc': datetime.now(timezone.utc).isoformat(),
        'run_id': RUN,
        'resume_from_drive_epoch': 10,
        'epochs_completed': len(history),
        'best_epoch': lock['best_epoch'],
        'best_val_f1': lock['val_f1'],
        'best_checkpoint_sha256': best_hash,
        'last_checkpoint_sha256': last_hash,
        'last_checkpoint_epoch': last.get('epoch'),
        'test_conditions': summary_by_condition,
        'training_curve': str(curves.relative_to(ROOT)),
        'errors': errors,
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2) + '\n')
    if not errors:
        transition['source_bad_epochs'] = transition.pop('bad_epochs', transition.get('source_bad_epochs'))
        transition['source_last_sha256'] = transition.pop('last_sha256', transition.get('source_last_sha256'))
        transition['source_best_sha256'] = transition.pop('best_sha256', transition.get('source_best_sha256'))
        transition.pop('warning', None)
        transition.update({
            'state': 'completed',
            'completed_utc': report['verified_utc'],
            'epochs_completed': len(history),
            'best_epoch': lock['best_epoch'],
            'bad_epochs': last.get('bad'),
            'best_val_f1': lock['val_f1'],
            'best_sha256': best_hash,
            'last_sha256': last_hash,
            'best_checkpoint_sha256': best_hash,
            'last_checkpoint_sha256': last_hash,
            'final_verification': str(REPORT.relative_to(ROOT)),
            'note': 'Run completed locally with the imported optimizer/scheduler/scaler/RNG/history state and early stopping.'
        })
        (OUT / 'hardware_transition.json').write_text(json.dumps(transition, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
