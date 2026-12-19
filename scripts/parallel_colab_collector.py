#!/usr/bin/env python3
"""Execute the three-model notebook, collect exports with Colab CLI, then merge local results."""
from datetime import datetime,timezone
import json
import hashlib
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time

ROOT=Path(__file__).resolve().parents[1]
SESSION='doctamper-group6-t4'
CLOUD_RUN='run_03_t4_full_learning_curves'
LOCAL_RUN='run_02_full_learning_curves'
MODELS=['swin_uper','catnet','mvss_net']
LOGS=ROOT/'results/retraining_logs/parallel_colab'
LOGS.mkdir(parents=True,exist_ok=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--entry',default=str(ROOT/'notebooks/Group6_Parallel_Colab3_AutoSave.ipynb'));args=parser.parse_args()
    state_file=LOGS/'status.json'
    collected=[]
    for model in MODELS:
        base=ROOT/'results/vietnam'/model/CLOUD_RUN
        checkpoint=ROOT/'checkpoints'/model/CLOUD_RUN/'best.pth'
        if (base/'status.json').exists() and checkpoint.exists() and json.loads((base/'status.json').read_text()).get('state')=='completed':
            expected=json.loads((base/'metrics/test_lock.json').read_text())['checkpoint_sha256']
            with checkpoint.open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
            if actual==expected:collected.append(model)
    def write(**kw):
        temp=state_file.with_suffix('.tmp');temp.write_text(json.dumps({**kw,'cloud_models':MODELS,'local_models':['dtd','pscc_net'],
              'collected':collected,'updated_utc':datetime.now(timezone.utc).isoformat()},indent=2)+'\n');temp.replace(state_file)
    with (LOGS/'execution.log').open('a') as log:
        child=subprocess.Popen(['colab','exec','-s',SESSION,'--timeout','0','-f',args.entry],
                               cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    write(state='colab_notebook_running',cli_pid=child.pid)
    mirrored={}
    def extract_archive(archive):
        with tarfile.open(archive) as tar:
            for member in tar.getmembers():
                if not (ROOT/member.name).resolve().is_relative_to(ROOT) or member.issym() or member.islnk():raise ValueError('Unsafe export')
            tar.extractall(ROOT,filter='data')
    def mirror_epoch(model):
        metadata=LOGS/(model+'_epoch.json')
        with (LOGS/'collection.log').open('a') as log:
            rc=subprocess.run(['colab','download','-s',SESSION,'/content/doctamper_epoch_exports/'+model+'.json',str(metadata)],stdout=log,stderr=subprocess.STDOUT).returncode
        if rc:return
        info=json.loads(metadata.read_text())
        if mirrored.get(model)==info['epoch']:return
        archive=LOGS/(model+'_epoch.tar.gz')
        if info.get('parts'):
            def fetch(part):
                destination=LOGS/part
                with (LOGS/'collection.log').open('a') as log:
                    rc=subprocess.run(['colab','download','-s',SESSION,'/content/doctamper_epoch_exports/'+part,str(destination)],stdout=log,stderr=subprocess.STDOUT).returncode
                return destination if rc==0 else None
            with ThreadPoolExecutor(max_workers=4) as pool:pieces=list(pool.map(fetch,info['parts']))
            if any(piece is None for piece in pieces):return
            with archive.open('wb') as output:
                for piece in pieces:
                    with piece.open('rb') as stream:
                        import shutil
                        shutil.copyfileobj(stream,output,8<<20)
                    piece.unlink(missing_ok=True)
        else:return
        with archive.open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
        if actual!=info['sha256']:
            archive.unlink(missing_ok=True);return
        extract_archive(archive);archive.unlink();mirrored[model]=info['epoch']
        write(state='colab_notebook_running',mirrored_epochs=mirrored)
    def collect(model):
        archive=LOGS/(model+'.tar.gz')
        with (LOGS/'collection.log').open('a') as log:
            rc=subprocess.run(['colab','download','-s',SESSION,'/content/doctamper_exports/'+model+'.tar.gz',str(archive)],
                              cwd=ROOT,stdout=log,stderr=subprocess.STDOUT).returncode
        if rc:return False
        with tarfile.open(archive) as tar:
            for member in tar.getmembers():
                if not (ROOT/member.name).resolve().is_relative_to(ROOT) or member.issym() or member.islnk():raise ValueError('Unsafe export')
            tar.extractall(ROOT,filter='data')
        archive.unlink()
        collected.append(model);write(state='colab_notebook_running',cli_pid=child.pid)
        return True
    try:
        while True:
            for model in MODELS:
                if model not in collected:
                    mirror_epoch(model)
                    collect(model)
            if child.poll() is not None:
                # Last export appears just before the notebook finishes.
                for model in MODELS:
                    if model not in collected:collect(model)
                break
            time.sleep(45)
        if child.returncode or len(collected)!=3:
            write(state='cloud_failed',exit_code=child.returncode)
            raise SystemExit('Colab did not finish all assigned models; inspect saved logs and checkpoint backups')
        write(state='cloud_completed_waiting_local')
    finally:
        if child.returncode == 0 and len(collected) == 3:
            with (LOGS/'stop.log').open('a') as log:
                subprocess.run(['colab','stop','-s',SESSION],stdout=log,stderr=subprocess.STDOUT)
        else:
            # Preserve the live runtime for an explicit repair; status/logs identify failure.
            write(state='cloud_failed_runtime_preserved',exit_code=child.returncode)
            stamp=json.loads(state_file.read_text())['updated_utc']
            subprocess.Popen([sys.executable,str(ROOT/'scripts/colab_failure_watchdog.py'),
                              '--status',str(state_file),'--session',SESSION,'--stamp',stamp],
                             stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
    while True:
        finished=[]
        for model in ['dtd','pscc_net']:
            file=ROOT/'results/vietnam'/model/LOCAL_RUN/'status.json'
            if file.exists():
                current=json.loads(file.read_text())
                if current.get('state')=='completed':finished.append(model)
                if current.get('state')=='failed':
                    write(state='local_failed',model=model);raise SystemExit('Local model failed')
        if len(finished)==2:break
        write(state='cloud_completed_waiting_local',local_completed=finished)
        time.sleep(45)
    mapping={m:CLOUD_RUN for m in MODELS};mapping.update(dtd=LOCAL_RUN,pscc_net=LOCAL_RUN)
    map_file=LOGS/'run_map.json';map_file.write_text(json.dumps(mapping,indent=2)+'\n')
    write(state='building_combined_report')
    with (LOGS/'combined_report.log').open('a') as log:
        rc=subprocess.run([str(ROOT/'.venv/bin/python'),str(ROOT/'scripts/finalize_retraining_report.py'),
            '--run-id','parallel_local_colab_20261211','--run-map',str(map_file)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT).returncode
    write(state='completed' if rc==0 else 'report_failed',report=str(ROOT/'report/retraining/main.pdf'),exit_code=rc)
    if rc:raise SystemExit(rc)


if __name__=='__main__':main()
