#!/usr/bin/env python3
"""Release an unrepaired failed runtime after ten minutes; never stop a resumed run."""
import argparse
import json
from pathlib import Path
import subprocess
import time


def main():
    p=argparse.ArgumentParser();p.add_argument('--status',required=True);p.add_argument('--session',required=True);p.add_argument('--stamp',required=True);args=p.parse_args()
    time.sleep(600)
    path=Path(args.status)
    if not path.exists():return
    current=json.loads(path.read_text())
    if current.get('state')!='cloud_failed_runtime_preserved' or current.get('updated_utc')!=args.stamp:return
    subprocess.run(['colab','stop','-s',args.session],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    current['state']='cloud_failed_runtime_released';path.write_text(json.dumps(current,indent=2)+'\n')


if __name__=='__main__':main()
