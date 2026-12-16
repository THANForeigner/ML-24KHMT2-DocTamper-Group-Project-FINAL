#!/usr/bin/env python3
"""Monitor the authorized local MVSS run and release the GPU to the waiting Swin queue."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'results/vietnam/mvss_net/run_02_full_learning_curves'
LOG = ROOT / 'results/retraining_logs/run_02_full_learning_curves/training_mvss_net.log'
LAUNCHER = ROOT / 'results/retraining_logs/run_02_full_learning_curves/mvss_stable_eval_launcher.json'
OUT = ROOT / 'results/retraining_logs/local_monitor_20261211'
MARKER = ROOT / 'results/retraining_logs/gpu_available_for_swin_eval.json'
INTERVAL = 90
_CHECKPOINT_CACHE = {'key': None, 'value': None}


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    os.replace(tmp, path)


def sha(path: Path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def process_state(pid):
    try:
        raw = Path(f'/proc/{pid}/stat').read_text()
        # comm may contain spaces and parentheses; the state follows the final ')'.
        state = raw[raw.rfind(')') + 2:].split()[0]
        return {'pid': pid, 'state': state, 'alive': state != 'Z'}
    except FileNotFoundError:
        return {'pid': pid, 'state': 'missing', 'alive': False}


def mvss_processes():
    out = subprocess.run(['ps', '-eo', 'pid=,stat=,args='], capture_output=True, text=True, check=True).stdout
    found = []
    for line in out.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) != 3:
            continue
        pid, state, cmd = parts
        if pid == str(os.getpid()) or state.startswith('Z'):
            continue
        if 'resume_mvss_stable_eval.py' in cmd or ('retrain_all.py' in cmd and 'mvss' in cmd):
            found.append({'pid': int(pid), 'state': state, 'command': cmd})
    return found


def checkpoint_bad_epochs(path):
    # Checkpoint saves are atomic. Avoid repeatedly reading the multi-GB file while
    # training is in progress; load metadata only after its inode/size/mtime changes.
    stat = path.stat()
    key = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
    if _CHECKPOINT_CACHE['key'] == key:
        return _CHECKPOINT_CACHE['value']
    # Read checkpoint metadata; weights are mapped to CPU and never modified.
    import torch
    ck = torch.load(path, map_location='cpu', weights_only=False)
    result = {'epoch': ck.get('epoch'), 'best_epoch': ck.get('best_epoch'),
              'best_val_f1': ck.get('best'), 'bad_epochs': ck.get('bad')}
    _CHECKPOINT_CACHE.update(key=key, value=result)
    return result


def validate_completed():
    checks = {}
    errors = []
    status = json.loads((RUN / 'status.json').read_text())
    hist_path = RUN / 'metrics/train_history.csv'
    with hist_path.open(newline='') as f:
        rows = list(csv.DictReader(f))
    checks['history_rows'] = len(rows)
    checks['history_consecutive'] = [int(r['epoch']) for r in rows] == list(range(1, len(rows) + 1))
    checks['history_finite'] = True
    for row in rows:
        for k, value in row.items():
            if k == 'epoch':
                continue
            try:
                if not math.isfinite(float(value)):
                    checks['history_finite'] = False
            except (TypeError, ValueError):
                checks['history_finite'] = False
    checks['train_pixel_counts'] = all(sum(int(r[f'train_{k}']) for k in ('tp','fp','fn','tn')) == 2973 * 512 * 512 for r in rows)
    checks['val_pixel_counts'] = all(sum(int(r[f'val_{k}']) for k in ('tp','fp','fn','tn')) == 819 * 512 * 512 for r in rows)
    metrics = ('precision','recall','iou','f1','accuracy')
    checks['aggregate_metrics'] = True
    for r in rows:
        for split in ('train','val'):
            tp, fp, fn, tn = (int(r[f'{split}_{k}']) for k in ('tp','fp','fn','tn'))
            total = tp + fp + fn + tn
            expected = {'precision': tp/(tp+fp) if tp+fp else 0,
                        'recall': tp/(tp+fn) if tp+fn else 0,
                        'iou': tp/(tp+fp+fn) if tp+fp+fn else 0,
                        'f1': 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,
                        'accuracy': (tp+tn)/total if total else 0}
            if total != (2973 if split == 'train' else 819) * 512 * 512:
                checks['aggregate_metrics'] = False
            if any(not math.isclose(float(r[f'{split}_{k}']), v, rel_tol=1e-8, abs_tol=1e-10) for k,v in expected.items()):
                checks['aggregate_metrics'] = False
    best = ROOT / 'checkpoints/mvss_net/run_02_full_learning_curves/best.pth'
    last = ROOT / 'checkpoints/mvss_net/run_02_full_learning_curves/last.pth'
    lock_path = RUN / 'metrics/test_lock.json'
    checks['best_and_last_present'] = best.is_file() and last.is_file()
    if checks['best_and_last_present']:
        checks['best_sha256'] = sha(best)
        lock = json.loads(lock_path.read_text())
        checks['test_lock_matches_best'] = lock.get('checkpoint_sha256') == checks['best_sha256']
        checks['best_epoch_matches_lock'] = int(lock.get('best_epoch', -1)) == int(status.get('best_epoch', -2))
        checks['best_epoch_in_history'] = 1 <= int(lock.get('best_epoch', -1)) <= len(rows)
    else:
        checks['test_lock_matches_best'] = False
        checks['best_epoch_matches_lock'] = False
        errors.append('best/last checkpoint missing')
    per_path = RUN / 'metrics/test_per_sample_iou.csv'
    checks['test_samples_815_unique'] = False
    if per_path.is_file():
        with per_path.open(newline='') as f:
            per = list(csv.DictReader(f))
        keys = [r.get('sample_key') for r in per]
        checks['test_samples_815_unique'] = len(per) == 815 and len(set(keys)) == 815 and None not in keys
        checks['test_metric_counts'] = all(sum(int(r[k]) for k in ('tp','fp','fn','tn')) == 512*512 for r in per)
        aggregate_path = RUN / 'metrics/exp2_finetuned_metrics.csv'
        checks['test_aggregate_metrics'] = aggregate_path.is_file()
        if aggregate_path.is_file():
            with aggregate_path.open(newline='') as f:
                aggregate = list(csv.DictReader(f))
            all_rows = [r for r in aggregate if r.get('Category') == 'All']
            if len(all_rows) != 1:
                checks['test_aggregate_metrics'] = False
            elif checks.get('test_metric_counts'):
                sums = {k: sum(int(r[k]) for r in per) for k in ('tp','fp','fn','tn')}
                tp,fp,fn,tn = (sums[k] for k in ('tp','fp','fn','tn'))
                exp = {'IoU':tp/(tp+fp+fn),'Precision':tp/(tp+fp),'Recall':tp/(tp+fn),'F1-score':2*tp/(2*tp+fp+fn)}
                if any(not math.isclose(float(all_rows[0][k]),v,rel_tol=1e-8,abs_tol=1e-10) for k,v in exp.items()):
                    checks['test_aggregate_metrics'] = False
    else:
        checks['test_metric_counts'] = False
        checks['test_aggregate_metrics'] = False
    jpeg_files = [RUN / f'metrics/test_Q{q}_per_sample.csv' for q in (90,80,75)]
    checks['test_jpeg_artifacts'] = {str(p): p.is_file() for p in jpeg_files}
    required = ('history_consecutive','history_finite','train_pixel_counts','val_pixel_counts','aggregate_metrics',
                'best_and_last_present','test_lock_matches_best','best_epoch_matches_lock','best_epoch_in_history',
                'test_samples_815_unique','test_metric_counts','test_aggregate_metrics')
    for key in required:
        if not checks.get(key): errors.append(key + ' failed')
    return {'status': status, 'checks': checks, 'errors': errors, 'valid': not errors}


def snapshot():
    OUT.mkdir(parents=True, exist_ok=True)
    launcher = json.loads(LAUNCHER.read_text())
    pid = int(launcher['pid'])
    ps = process_state(pid)
    status_path = RUN / 'status.json'
    status = json.loads(status_path.read_text()) if status_path.exists() else {'state':'missing'}
    hist = RUN / 'metrics/train_history.csv'
    with hist.open(newline='') as f:
        rows = list(csv.DictReader(f))
    best = max(rows, key=lambda r: float(r['val_f1'])) if rows else None
    last_ckpt = ROOT / 'checkpoints/mvss_net/run_02_full_learning_curves/last.pth'
    try:
        ckpt = checkpoint_bad_epochs(last_ckpt) if last_ckpt.is_file() else None
        ckpt_error = None
    except Exception as exc:
        ckpt, ckpt_error = None, repr(exc)
    procs = mvss_processes()
    gpu = subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],capture_output=True,text=True)
    gpu_procs = subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],capture_output=True,text=True)
    record = {'observed_utc':now(),'monitor_pid':os.getpid(),'training_pid':ps,'mvss_processes':procs,
              'status':status,'history_saved_epochs':len(rows),'history_mtime':hist.stat().st_mtime if hist.exists() else None,
              'best_history_epoch':int(best['epoch']) if best else None,'best_history_val_f1':float(best['val_f1']) if best else None,
              'checkpoint_state':ckpt,'checkpoint_error':ckpt_error,
              'status_mtime':status_path.stat().st_mtime if status_path.exists() else None,
              'training_log_mtime':LOG.stat().st_mtime if LOG.exists() else None,
              'log_tail':subprocess.run(['tail','-12',str(LOG)],capture_output=True,text=True).stdout if LOG.exists() else '',
              'gpu_query':gpu.stdout.strip(),'gpu_processes':gpu_procs.stdout.strip()}
    state_path = OUT / 'last_state.json'
    atomic_json(state_path, record)
    with (OUT / 'monitor.jsonl').open('a') as f:
        f.write(json.dumps(record, sort_keys=True) + '\n')
    return record


def release_if_ready(record):
    if record['status'].get('state') != 'completed':
        return None
    validation = validate_completed()
    atomic_json(OUT / 'validation_report.json', {'verified_utc':now(), **validation})
    if not validation['valid']:
        return {'handoff':'blocked_artifact_validation','errors':validation['errors']}
    if record['mvss_processes'] or record['training_pid']['alive']:
        return {'handoff':'waiting_for_mvss_process_exit'}
    # No process holding compute memory other than the display process is permitted.
    gpu_pids = []
    for line in record['gpu_processes'].splitlines():
        try: gpu_pids.append(int(line.split(',')[0].strip()))
        except ValueError: pass
    if any(p != os.getpid() for p in gpu_pids):
        return {'handoff':'waiting_for_gpu_compute_processes','gpu_pids':gpu_pids}
    lock_path = OUT / 'gpu_handoff.lock'
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        return {'handoff':'another_monitor_or_queue_agent_holds_lock'}
    try:
        try:
            existing = json.loads(MARKER.read_text())
        except (OSError, ValueError):
            existing = {}
        if existing.get('allow_gpu') is True:
            return {'handoff':'already_allowed','marker':existing}
        marker = {'allow_gpu':True,'reason':'MVSS completed; full artifact validation passed; MVSS launcher and compute processes exited',
                  'updated_utc':now(),'source':'local MVSS monitor','validation_report':str(OUT/'validation_report.json'),
                  'mvss_best_sha256':validation['checks'].get('best_sha256')}
        atomic_json(MARKER, marker)
        return {'handoff':'released','marker':marker}
    finally:
        os.close(fd)
        try: lock_path.unlink()
        except FileNotFoundError: pass


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            record = snapshot()
            action = release_if_ready(record)
            if action:
                record['handoff'] = action
                atomic_json(OUT/'last_state.json', record)
                with (OUT/'monitor.jsonl').open('a') as f:
                    f.write(json.dumps({'observed_utc':now(),'handoff':action}, sort_keys=True)+'\n')
            if record['status'].get('state') in ('failed','error'):
                with (OUT/'failure.json').open('w') as f:
                    json.dump({'observed_utc':now(),'status':record['status'],'log_tail':record['log_tail']},f,indent=2)
                return 2
            if record['status'].get('state') == 'completed' and action and action.get('handoff') in ('released','already_allowed'):
                return 0
            if not record['training_pid']['alive'] and not record['mvss_processes'] and record['status'].get('state') not in ('completed','failed','error'):
                failure={'observed_utc':now(),'error':'MVSS launcher exited before completed/failed status','status':record['status'],'log_tail':record['log_tail']}
                atomic_json(OUT/'failure.json',failure)
                return 2
        except Exception as exc:
            failure={'observed_utc':now(),'monitor_error':repr(exc)}
            atomic_json(OUT/'failure.json',failure)
            with (OUT/'monitor.jsonl').open('a') as f: f.write(json.dumps(failure)+'\n')
        time.sleep(INTERVAL)


if __name__ == '__main__':
    raise SystemExit(main())
