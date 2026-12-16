#!/usr/bin/env python3
"""Resume the saved Group 6 Swin run on Colab; retain runtime on errors.

Run remotely with its recorded source snapshot, setup complete, and transferred
best/last checkpoints plus a SHA-256 manifest. This script never provisions or
releases a runtime, and never uses CLI connectivity as evidence of job failure.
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
import sys

ROOT = Path(__file__).resolve().parents[1]
RUN = 'run_03_t4_full_learning_curves'


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--drive-root', required=True)
    parser.add_argument('--checkpoint-manifest', required=True)
    args = parser.parse_args()
    drive = Path(args.drive_root)
    assert (Path('/content/drive/MyDrive')).is_dir(), 'Google Drive is not mounted'
    assert drive.is_dir()
    sys.path.insert(0, str(ROOT/'scripts'))
    from colab_a100_worker import copy_atomic
    import torch
    import pandas as pd
    import numpy as np

    def state(phase, **extra):
        target = drive/'resume_job_status.json'
        tmp = target.with_suffix('.tmp')
        tmp.write_text(json.dumps({'state': phase, 'run_id': RUN, 'pid': os.getpid(),
                                  'updated_utc': datetime.now(timezone.utc).isoformat(), **extra}, indent=2)+'\n')
        tmp.replace(target)
        print(phase, extra, flush=True)

    try:
        state('verifying_resume')
        setup = json.loads((drive/'resume_setup_status.json').read_text())
        assert setup['state'] == 'ready', setup
        result = ROOT/'results/vietnam/swin_uper'/RUN
        cfg = json.loads((result/'model_config.json').read_text())
        assert sha(ROOT/'src/doctamper/training/retrain.py') == cfg['trainer_sha256']
        assert all(sha(ROOT/name) == digest for name, digest in cfg['source_hashes'].items())
        assert torch.__version__ == '2.9.1+cu128', torch.__version__
        assert 'T4' in torch.cuda.get_device_name(0), torch.cuda.get_device_name(0)
        manifest = json.loads(Path(args.checkpoint_manifest).read_text())
        checkpoint_dir = ROOT/'checkpoints/swin_uper'/RUN
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        for name in ['best.pth', 'last.pth']:
            source = Path('/content/swin_resume_'+name)
            destination = checkpoint_dir/name
            actual = source if source.exists() else destination
            assert actual.stat().st_size == manifest[name]['size']
            assert sha(actual) == manifest[name]['sha256'], name
            if source.exists():shutil.move(source, destination)
        saved = torch.load(checkpoint_dir/'last.pth', map_location='cpu', weights_only=False)
        history = pd.read_csv(result/'metrics/train_history.csv')
        assert saved['run_config'] == cfg['training'], 'Checkpoint config differs'
        assert saved['epoch'] == 13 and len(saved['history']) == 13
        assert saved['best_epoch'] == 9 and saved['bad'] == 4
        assert history.epoch.tolist() == list(range(1, 14))
        restored_history = pd.DataFrame(saved['history'])
        assert list(history.columns) == list(restored_history.columns)
        assert np.allclose(history.to_numpy(), restored_history.to_numpy())
        assert np.isclose(saved['best'], history.val_f1.max())
        selected = torch.load(checkpoint_dir/'best.pth', map_location='cpu', weights_only=False)
        assert selected['epoch'] == saved['best_epoch']
        assert np.isclose(selected['val_f1'], saved['best'])
        assert selected['run_config'] == cfg['training']
        del selected
        lineage = {'resume_epoch': 14, 'saved_epochs': 13, 'best_epoch': saved['best_epoch'],
                   'bad_epochs': saved['bad'], 'patience': cfg['training']['patience'],
                   'trainer_sha256': cfg['trainer_sha256'], 'checkpoint_manifest': manifest,
                   'original_environment': json.loads((result/'environment.json').read_text())}
        del saved
        copy_atomic(result/'metrics/train_history.csv', drive/'resume_history_before.csv')
        copy_atomic(result/'model_config.json', drive/'resume_model_config_before.json')
        copy_atomic(Path(args.checkpoint_manifest), drive/'resume_checkpoint_manifest.json')
        copy_atomic(Path('/content/swin_resume_source.tar.gz'), drive/'resume_source_snapshot.tar.gz')
        (drive/'resume_lineage.json').write_text(json.dumps(lineage, indent=2)+'\n')
        state('saving_baseline_to_drive', **{k: lineage[k] for k in ['resume_epoch', 'bad_epochs']})
        # Preserve the verified epoch-13 baseline before any new optimizer update.
        for directory in [result, checkpoint_dir]:
            for source in sorted(directory.rglob('*')):
                if source.is_file() and source.suffix != '.tmp':
                    target = drive/'workspace'/source.relative_to(ROOT)
                    copy_atomic(source, target)
                    if source.suffix == '.pth':
                        assert sha(target) == manifest[source.name]['sha256']
                        Path(str(target)+'.sha256').write_text(manifest[source.name]['sha256']+'\n')
        env = {**os.environ, 'PYTHONPATH': str(ROOT/'src'), 'PYTHONUNBUFFERED': '1',
               'MPLBACKEND': 'Agg', 'PYTORCH_ALLOC_CONF': 'expandable_segments:True',
               'HF_HUB_DISABLE_XET': '1'}
        env.pop('DOCTAMPER_LOCAL_MIRROR', None)
        smoke = 'smoke_swin_resume_20261211'
        smoke_status = ROOT/'results/vietnam/swin_uper'/smoke/'status.json'
        if not smoke_status.exists() or json.loads(smoke_status.read_text()).get('state') != 'completed':
            state('smoke_test')
            with (drive/'resume_smoke.log').open('a') as log:
                subprocess.run([sys.executable, '-m', 'doctamper.training.retrain', '--model', 'swin_uper',
                                '--run-id', smoke, '--batch', '2', '--workers', '2', '--smoke'],
                               cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        assert json.loads(smoke_status.read_text())['smoke']
        state('resuming_training', resume_epoch=14, bad_epochs=4, patience=7)
        command = [sys.executable, str(ROOT/'scripts/colab_a100_worker.py'), '--model', 'swin_uper',
                   '--run-id', RUN, '--drive-root', str(drive), '--epochs', '30', '--batch', '4', '--workers', '2']
        with (drive/'resume_training.log').open('a') as log:
            child = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT)
            state('resuming_training', training_pid=child.pid, resume_epoch=14, bad_epochs=4, patience=7)
            rc = child.wait()
        if rc:
            raise RuntimeError(f'Training worker exited {rc}; runtime and saved checkpoints retained')
        final = json.loads((result/'status.json').read_text())
        assert final['state'] == 'completed' and not final['smoke'], final
        durable = drive/'workspace/results/vietnam/swin_uper'/RUN
        assert json.loads((durable/'status.json').read_text())['state'] == 'completed'
        state('completed', epochs_completed=final['epochs_completed'], best_epoch=final['best_epoch'],
              artifacts=str(durable), runtime_retained_for_collection=True)
    except BaseException as exc:
        state('failed_runtime_retained', error=repr(exc))
        raise


if __name__ == '__main__':
    main()
