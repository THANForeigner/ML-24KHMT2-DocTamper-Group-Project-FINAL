import os,subprocess,time,json
from pathlib import Path
root=Path('/content/doctamper_group6')
python=str(root/'.venv/bin/python')
backup=Path('/content/checkpoint_backup');backup.mkdir(exist_ok=True)
run_id='run_03_t4_full_learning_curves'
models='swin_uper,catnet,mvss_net'
env={**os.environ,'PYTHONPATH':str(root/'src'),'PYTHONUNBUFFERED':'1','MPLBACKEND':'Agg',
     'PYTORCH_ALLOC_CONF':'expandable_segments:True','DOCTAMPER_LOCAL_MIRROR':'1'}
if not (root/'.git').exists():
    subprocess.run(['git','init','-q',str(root)],check=True)
    subprocess.run(['git','-C',str(root),'add','.'],check=True)
    subprocess.run(['git','-C',str(root),'-c','user.name=DocTamper snapshot','-c','user.email=snapshot@localhost','commit','-qm','Colab parallel snapshot'],check=True)
state=root/'results/retraining_logs/backup_mode.json';state.parent.mkdir(parents=True,exist_ok=True)
state.write_text(json.dumps({'backup_mode':'per_epoch_local_mirror','drive_pending':not Path('/content/drive/MyDrive').is_dir()},indent=2)+'\n')
commands=[
    [python,str(root/'scripts/colab_a100_prepare.py'),'--drive-root',str(backup),'--models',models,'--data-path','/content/vietnam_v02.tar.gz'],
    [python,str(root/'scripts/colab_a100_queue.py'),'--drive-root',str(backup),'--run-id',run_id,'--models',models]]
for index,command in enumerate(commands):
    log_path=root/('parallel_stage_'+str(index)+'.log')
    with log_path.open('a') as log:child=subprocess.Popen(command,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT)
    offset=0
    while True:
        with log_path.open() as log:
            log.seek(offset);text=log.read();offset=log.tell()
        if text:print(text[-20000:],end='',flush=True)
        if child.poll() is not None:break
        print('COLAB JOB HEARTBEAT',time.strftime('%H:%M:%S'),'stage',index,flush=True)
        time.sleep(15)
    if child.returncode:raise RuntimeError(f'Colab stage {index} failed; log {log_path}')
print('CLOUD THREE MODELS COMPLETED; artifacts ready for local collector.',flush=True)
