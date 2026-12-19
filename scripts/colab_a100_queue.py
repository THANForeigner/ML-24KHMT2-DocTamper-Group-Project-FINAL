#!/usr/bin/env python3
"""A100 sequential queue with per-epoch Drive backups and bounded retries."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
BATCH={'dtd':8,'swin_uper':8,'catnet':8,'mvss_net':8,'pscc_net':6}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--drive-root',required=True)
    p.add_argument('--run-id',default='run_03_a100_full_learning_curves')
    p.add_argument('--models', default=','.join(BATCH), help='Comma-separated assigned models; defaults to all five')
    p.add_argument('--phase',choices=['smoke','train','report','all'],default='all')
    args=p.parse_args();drive=Path(args.drive_root)
    assigned=args.models.split(',')
    if len(assigned)!=len(set(assigned)) or any(m not in BATCH for m in assigned):p.error('Invalid --models list')
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True)
    batches=BATCH if 'A100' in gpu else {'dtd':4,'swin_uper':4,'catnet':4,'mvss_net':4,'pscc_net':2}
    sys.path.insert(0,str(ROOT/'scripts'))
    from colab_a100_worker import copy_atomic, export_model
    logs=ROOT/'results/retraining_logs'/args.run_id;logs.mkdir(parents=True,exist_ok=True)
    backup_logs=drive/'workspace/results/retraining_logs'/args.run_id;backup_logs.mkdir(parents=True,exist_ok=True)
    env={**os.environ,'PYTHONPATH':str(ROOT/'src'),'PYTHONUNBUFFERED':'1','MPLBACKEND':'Agg','PYTORCH_ALLOC_CONF':'expandable_segments:True'}
    status={}
    status_path=backup_logs/'queue_status.json'
    if status_path.exists():status=json.loads(status_path.read_text())
    completed=status.get('completed',[])
    failures=status.get('failures',{})
    def update(**values):
        state={**values,'run_id':args.run_id,'completed':completed,'failures':failures,
               'updated_utc':datetime.now(timezone.utc).isoformat()}
        path=logs/'queue_status.json';path.write_text(json.dumps(state,indent=2)+'\n')
        copy_atomic(path,status_path)
    def execute(command,path):
        # Read a regular log file instead of blocking readline on a quiet subprocess.
        offset=path.stat().st_size if path.exists() else 0
        with path.open('a') as log:
            child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        last_heartbeat=0
        try:
            while True:
                with path.open('r') as log:
                    log.seek(offset);new=log.read();offset=log.tell()
                if new:print(new,end='',flush=True)
                now=time.time()
                if now-last_heartbeat>=30:
                    print('HEARTBEAT',datetime.now(timezone.utc).isoformat(),path.name,flush=True)
                    copy_atomic(path,backup_logs/path.name);last_heartbeat=now
                if child.poll() is not None:break
                time.sleep(2)
        except BaseException:
            child.terminate()
            try:child.wait(timeout=30)
            except subprocess.TimeoutExpired:child.kill();child.wait()
            raise
        with path.open('r') as log:
            log.seek(offset);print(log.read(),end='',flush=True)
        copy_atomic(path,backup_logs/path.name)
        return child.returncode
    # Restore only the actual A100 run, never a local or historical checkpoint.
    if args.phase in ['train','all']:
        for model in assigned:
            for prefix in ['results/vietnam','checkpoints']:
                source=drive/'workspace'/prefix/model/args.run_id
                target=ROOT/prefix/model/args.run_id
                if source.exists():
                    for checksum in source.glob('*.pth.sha256'):
                        checkpoint=source/checksum.name.removesuffix('.sha256')
                        with checkpoint.open('rb') as stream:actual=hashlib.file_digest(stream,'sha256').hexdigest()
                        if actual!=checksum.read_text().strip():raise RuntimeError(f'Drive checkpoint hash mismatch: {checkpoint}')
                    shutil.copytree(source,target,dirs_exist_ok=True,ignore=shutil.ignore_patterns('*.uploading','*.tmp'))
    phases=['smoke','train'] if args.phase=='all' else [args.phase] if args.phase!='report' else []
    for phase in phases:
        for model in assigned:
            batch=batches[model]
            key=phase+'/'+model
            model_status=ROOT/'results/vietnam'/model/args.run_id/'status.json'
            if phase=='train' and model_status.exists() and json.loads(model_status.read_text()).get('state')=='completed':
                if key not in completed:completed.append(key)
                export_model(model,args.run_id)
                continue
            run_id=('smoke_'+args.run_id+'_'+hashlib.sha256((ROOT/'src/doctamper/training/retrain.py').read_bytes()).hexdigest()[:8]) if phase=='smoke' else args.run_id
            command=[sys.executable,str(ROOT/'scripts/colab_a100_worker.py'),'--model',model,'--run-id',run_id,
                     '--drive-root',str(drive),'--batch',str(batch)]
            if phase=='smoke':
                # Need at least one full physical batch to exercise backward/optimizer.
                # The actual A100 training batches are larger; smoke validates model correctness.
                command[command.index('--batch')+1]='2'
                command+=['--smoke']
            success=False
            for attempt in range(1,4):
                update(state='running',phase=phase,model=model,attempt=attempt)
                print(f'===== {phase.upper()} {model} (attempt {attempt}/3) =====',flush=True)
                rc=execute(command,logs/f'{phase}_{model}.log')
                if rc==0:success=True;break
                print(f'{model} exit {rc}; checkpoint retained. Retrying same config.',flush=True)
                if attempt<3:time.sleep(10*attempt)
            if success:
                failures.pop(key,None)
                if key not in completed:completed.append(key)
            else:
                failures[key]={'exit_code':rc,'log':f'{phase}_{model}.log'}
                if phase=='smoke':
                    update(state='smoke_failed',phase=phase,model=model)
                    raise SystemExit('Smoke failed after 3 attempts; training not started.')
                # Attempt every model even if another full run fails; never label partial results complete.
                update(state='model_failed_continuing',phase=phase,model=model)
    if args.phase in ['all','train','report']:
        missing=[m for m in assigned if 'train/'+m not in completed]
        if missing:
            update(state='partial_failure',missing_models=missing)
            raise SystemExit('Some full runs failed; inspect the saved Drive logs and rerun to resume.')
        if set(assigned)!=set(BATCH):
            update(state='assigned_models_completed',assigned_models=assigned)
            print('ASSIGNED MODELS COMPLETED. Artifacts are saved on Drive.',flush=True)
            return
        update(state='building_report')
        rc=execute([sys.executable,str(ROOT/'scripts/finalize_retraining_report.py'),'--run-id',args.run_id],logs/'report.log')
        if rc:
            update(state='report_failed',exit_code=rc)
            raise SystemExit('Training complete; report build failed. Logs/weights are on Drive.')
        for file in (ROOT/'report/retraining').rglob('*'):
            if file.is_file() and file.suffix in ['.pdf','.png','.tex','.bib','.sty','.json','.csv']:
                copy_atomic(file,drive/'workspace'/file.relative_to(ROOT))
        update(state='completed',report='workspace/report/retraining/main.pdf')
        print('ALL FIVE MODELS AND PDF COMPLETED. Everything is saved on Drive.',flush=True)
    else:update(state='smoke_completed')


if __name__=='__main__':main()
