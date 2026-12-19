#!/usr/bin/env python3
"""Sequential GPU queue. Smoke all five first; fail closed before any full training."""
import argparse
import hashlib
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
MODELS = ['dtd', 'swin_uper', 'catnet', 'mvss_net', 'pscc_net']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-id', default='run_02_full_learning_curves')
    p.add_argument('--smoke-only', action='store_true')
    p.add_argument('--skip-smoke', action='store_true')
    args = p.parse_args()
    env = {**os.environ, 'PYTHONPATH': str(ROOT/'src'), 'PYTHONUNBUFFERED': '1',
           'PYTORCH_ALLOC_CONF': 'expandable_segments:True'}
    logs = ROOT/'results/retraining_logs'/args.run_id
    logs.mkdir(parents=True, exist_ok=True)
    def write_status(status):
        tmp = logs/'queue_status.json.tmp'
        tmp.write_text(json.dumps({**status,'updated_utc':datetime.now(timezone.utc).isoformat()},indent=2)+'\n')
        tmp.replace(logs/'queue_status.json')
    completed = []
    for smoke in ([False] if args.skip_smoke else [True] if args.smoke_only else [True, False]):
        for model in MODELS:
            phase = 'smoke' if smoke else 'training'
            trainer_hash = hashlib.sha256((ROOT/'src/doctamper/training/retrain.py').read_bytes()).hexdigest()[:8]
            run_id = 'smoke_'+args.run_id+'_'+trainer_hash if smoke else args.run_id
            command = [sys.executable,'-m','doctamper.training.retrain','--model',model,'--run-id',run_id]
            if smoke:
                command += ['--smoke']
            write_status({'state':'running','phase':phase,'model':model,'completed':completed,'pid':os.getpid()})
            print('START',phase,model,flush=True)
            with (logs/f'{phase}_{model}.log').open('a') as log:
                result = subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            if result.returncode:
                write_status({'state':'failed','phase':phase,'model':model,'completed':completed,'exit_code':result.returncode})
                raise SystemExit(f'{phase} {model} failed; see {logs}/{phase}_{model}.log')
            completed.append(phase+'/'+model)
            print('DONE',phase,model,flush=True)
    if not args.smoke_only:
        write_status({'state':'building_report','completed':completed})
        with (logs/'report.log').open('a') as log:
            report = subprocess.run([sys.executable,str(ROOT/'scripts/finalize_retraining_report.py'),
                                     '--run-id',args.run_id],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        if report.returncode:
            write_status({'state':'report_failed','completed':completed,'exit_code':report.returncode})
            raise SystemExit('All models trained, but report generation failed; see report.log')
    write_status({'state':'completed','completed':completed,'report':str(ROOT/'report/retraining/main.pdf') if not args.smoke_only else None})


if __name__=='__main__':
    main()
