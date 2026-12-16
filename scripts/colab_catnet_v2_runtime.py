#!/usr/bin/env python3
"""Switch the existing authorized T4 from Swin to a full CAT-Net v2 rerun.

Swin must first have received SIGINT so its worker can finish backup. This job
never allocates/releases a runtime, and persists checkpoints/logs on Drive.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
RUN = 'run_02_full_learning_curves'
SWIN_RUN = 'run_03_t4_full_learning_curves'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--drive-root', required=True)
    args = parser.parse_args()
    drive = Path(args.drive_root); drive.mkdir(parents=True, exist_ok=True)
    assert Path('/content/drive/MyDrive').is_dir(), 'Drive must already be mounted'
    sys.path.insert(0, str(ROOT/'scripts'))
    from colab_a100_worker import copy_atomic
    import torch
    import pandas as pd

    def sha(path):
        with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

    def state(phase, **extra):
        target = drive/'catnet_job_status.json'; temp = target.with_suffix('.tmp')
        data = {'state':phase, 'model':'catnet', 'run_id':RUN, 'pid':os.getpid(),
                'updated_utc':datetime.now(timezone.utc).isoformat(), **extra}
        temp.write_text(json.dumps(data,indent=2)+'\n');temp.replace(target)
        print(json.dumps(data),flush=True)

    def run(command, logfile):
        with (drive/logfile).open('a') as log:
            child = subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,
                                     stdout=log,stderr=subprocess.STDOUT)
            state('running_stage',log=logfile,child_pid=child.pid)
            rc=child.wait()
        if rc:raise RuntimeError(f'{logfile} exited {rc}; checkpoint/runtime retained')

    env = {**os.environ,'PYTHONPATH':str(ROOT/'src'),'PYTHONUNBUFFERED':'1',
           'MPLBACKEND':'Agg','PYTORCH_ALLOC_CONF':'expandable_segments:True','HF_HUB_DISABLE_XET':'1'}
    env.pop('DOCTAMPER_LOCAL_MIRROR',None)
    try:
        state('waiting_for_swin_to_stop')
        old = Path('/content/drive/MyDrive/DocTamper_Group6_Swin_Resume_20261211')
        record = json.loads((old/'pause_requested.json').read_text())
        pid = record['pid']
        for _ in range(60):
            stat = Path(f'/proc/{pid}/stat')
            if not stat.exists() or stat.read_text().split(') ',1)[1].split()[0]=='Z':break
            time.sleep(2)
        else:raise RuntimeError('Swin worker still alive; will not overlap GPU training')
        state('verifying_swin_backup')
        checkpoints=ROOT/'checkpoints/swin_uper'/SWIN_RUN
        saved=torch.load(checkpoints/'last.pth',map_location='cpu',weights_only=False)
        epochs=len(saved['history']);best=saved['best_epoch'];bad=saved['bad']
        assert saved['epoch']==epochs
        result=ROOT/'results/vietnam/swin_uper'/SWIN_RUN
        pd.DataFrame(saved['history']).to_csv(old/'history_at_user_switch.csv',index=False)
        for name in ['best.pth','last.pth']:
            source=checkpoints/name;target=old/'workspace/checkpoints/swin_uper'/SWIN_RUN/name
            expected=sha(source)
            if not target.exists() or sha(target)!=expected:copy_atomic(source,target)
            assert sha(target)==expected
            Path(str(target)+'.sha256').write_text(expected+'\n')
        paused={'state':'paused_user_switch_to_catnet','epochs_completed':epochs,'best_epoch':best,
                'bad_epochs':bad,'patience':7,'partial_epoch_discarded':True,
                'updated_utc':datetime.now(timezone.utc).isoformat()}
        (old/'user_switch_status.json').write_text(json.dumps(paused,indent=2)+'\n')
        # Preserve status/history as observed; the explicit user-switch record
        # supersedes a stale training or interrupted controller status.
        for p in result.rglob('*'):
            if p.is_file() and p.suffix!='.tmp':copy_atomic(p,old/'workspace'/p.relative_to(ROOT))
        del saved
        state('preparing_catnet',swin_preserved_epochs=epochs)
        run([sys.executable,str(ROOT/'scripts/colab_a100_prepare.py'),'--drive-root',str(drive),
             '--models','catnet'],'catnet_setup.log')
        smoke='smoke_catnet_v2_t4_20261211'
        run([sys.executable,'-m','doctamper.training.retrain','--model','catnet','--run-id',smoke,
             '--batch','2','--workers','2','--smoke'],'catnet_smoke.log')
        status=ROOT/'results/vietnam/catnet'/smoke/'status.json'
        assert json.loads(status.read_text())['state']=='completed'
        state('training_catnet',swin_preserved_epochs=epochs,physical_batch=4,effective_batch=8)
        command=[sys.executable,str(ROOT/'scripts/colab_a100_worker.py'),'--model','catnet',
                 '--run-id',RUN,'--drive-root',str(drive),'--batch','4','--workers','2','--epochs','30']
        run(command,'catnet_training.log')
        result=ROOT/'results/vietnam/catnet'/RUN
        final=json.loads((result/'status.json').read_text())
        assert final['state']=='completed' and not final['smoke']
        durable=drive/'workspace/results/vietnam/catnet'/RUN
        assert json.loads((durable/'status.json').read_text())['state']=='completed'
        state('completed',epochs_completed=final['epochs_completed'],best_epoch=final['best_epoch'],
              artifacts=str(durable),runtime_retained_for_collection=True)
    except BaseException as exc:
        state('failed_runtime_retained',error=repr(exc));raise


if __name__=='__main__':main()
