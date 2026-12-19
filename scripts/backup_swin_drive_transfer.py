#!/usr/bin/env python3
"""Resume a read-only stream of the paused Swin checkpoint from Colab Drive."""
from pathlib import Path as _SwinGuardPath
if _SwinGuardPath('results/retraining_logs/swin_backup_20261211/run03_not_requested.json').exists():
    raise SystemExit('Swin Colab backup was canceled by the user; Kaggle only.')
import os, subprocess, time
from pathlib import Path

root = Path(__file__).resolve().parents[1]
os.chdir(root)
out = root/'results/retraining_logs/swin_backup_20261211/staging/workspace/checkpoints/swin_uper/run_03_t4_full_learning_curves'
out.mkdir(parents=True, exist_ok=True)
last = out/'last.pth'
remote = '/content/drive/MyDrive/DocTamper_Group6_Swin_Resume_20261211/workspace/checkpoints/swin_uper/run_03_t4_full_learning_curves/last.pth'
code = '''import os,sys
p=sys.argv[1]; offset=int(sys.argv[2]); size=os.path.getsize(p)
sys.stdout.buffer.write((str(size)+"\\n").encode()); sys.stdout.buffer.flush()
with open(p,"rb") as f:
 f.seek(offset)
 while True:
  b=f.read(1048576)
  if not b: break
  sys.stdout.buffer.write(b); sys.stdout.buffer.flush()
'''
while True:
    offset = last.stat().st_size if last.exists() else 0
    print('starting at', offset, flush=True)
    try:
        proc = subprocess.Popen(['colab','ssh','-s','group6-swin-resume-t4-20261211','--','python','-c',code,remote,str(offset)],stdout=subprocess.PIPE)
        header = proc.stdout.readline()
        total = int(header.strip())
        if offset > total: raise ValueError('partial exceeds source size')
        with last.open('ab') as f:
            while True:
                data = proc.stdout.read(1024*1024)
                if not data: break
                f.write(data)
        rc = proc.wait()
        current = last.stat().st_size
        print('stream exit',rc,'bytes',current,'of',total,flush=True)
        if rc == 0 and current == total:
            (out/'last.pth.sha256').write_text('948a6d1e3da7da0baa32844dde98fc2eaf143a1927410754a171fd9d8e62962a\n')
            (out/'best.pth.sha256').write_text('b31a2eed1893fe9c888e97667744befa75d0e0db37c56a8c7a5662b01d1624de\n')
            print('Transfer complete; monitor will verify SHA before collection.',flush=True)
            break
    except Exception as e:
        print('transfer error:',repr(e),flush=True)
        if 'proc' in locals() and proc.poll() is None:
            proc.terminate(); proc.wait()
    time.sleep(60)
