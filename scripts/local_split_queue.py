#!/usr/bin/env python3
"""Continue the existing DTD process, then PSCC only. Other three belong to Colab."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
RUN='run_02_full_learning_curves'


def main():
    p=argparse.ArgumentParser();p.add_argument('--existing-dtd-pid',type=int,required=True);args=p.parse_args()
    logs=ROOT/'results/retraining_logs'/RUN
    status=logs/'local_split_status.json'
    env={**os.environ,'PYTHONPATH':str(ROOT/'src'),'PYTHONUNBUFFERED':'1','PYTORCH_ALLOC_CONF':'expandable_segments:True'}
    def update(**kw):
        temp=status.with_suffix('.tmp');temp.write_text(json.dumps({**kw,'local_models':['dtd','pscc_net'],
            'cloud_models':['swin_uper','catnet','mvss_net'],'updated_utc':datetime.now(timezone.utc).isoformat()},indent=2)+'\n');temp.replace(status)
    while True:
        path=ROOT/'results/vietnam/dtd'/RUN/'status.json'
        current=json.loads(path.read_text()) if path.exists() else {}
        if current.get('state')=='completed':break
        proc=Path(f'/proc/{args.existing_dtd_pid}/stat')
        alive=proc.exists() and proc.read_text().split(') ',1)[1].split()[0]!='Z'
        if not alive or current.get('state')=='failed':
            update(state='dtd_interrupted',detail=current)
            raise SystemExit('Existing DTD interrupted; resume DTD explicitly before PSCC')
        update(state='running',model='dtd',detail=current)
        time.sleep(20)
    update(state='running',model='pscc_net',completed=['dtd'])
    for attempt in range(1,4):
        with (logs/'training_pscc_net.log').open('a') as log:
            rc=subprocess.run([sys.executable,'-m','doctamper.training.retrain','--model','pscc_net','--run-id',RUN],
                              cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
        if rc==0:
            update(state='assigned_models_completed',completed=['dtd','pscc_net']);return
        update(state='retrying',model='pscc_net',attempt=attempt,exit_code=rc)
        if attempt<3:time.sleep(10)
    update(state='failed',model='pscc_net',exit_code=rc)
    raise SystemExit(rc)


if __name__=='__main__':main()
