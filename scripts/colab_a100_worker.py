#!/usr/bin/env python3
"""Run one model and synchronously back up every complete epoch to mounted Drive."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import tarfile

os.environ['MPLBACKEND'] = 'Agg'  # Colab's inline backend is unavailable in the isolated venv.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def copy_atomic(source, target):
    target.parent.mkdir(parents=True,exist_ok=True)
    temp = target.with_name(target.name+'.uploading')
    for attempt in range(4):
        try:
            with source.open('rb') as src, temp.open('wb') as dst:
                shutil.copyfileobj(src,dst,length=8<<20)
                dst.flush()
                try:os.fsync(dst.fileno())
                except OSError:pass
            if source.stat().st_size != temp.stat().st_size:
                raise IOError('Drive copy size mismatch')
            temp.replace(target)
            return
        except Exception:
            temp.unlink(missing_ok=True)
            if attempt==3:raise
            time.sleep(5*(attempt+1))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True)
    p.add_argument('--run-id',required=True)
    p.add_argument('--drive-root',required=True)
    p.add_argument('--batch',type=int,required=True)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--epochs',type=int,default=30)
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    import doctamper.training.retrain as training
    drive=Path(args.drive_root)
    copied={}
    def backup():
        mounted=Path('/content/drive/MyDrive/DocTamper_Group6_Colab_20261211')
        destination_root=mounted if os.environ.get('DOCTAMPER_LOCAL_MIRROR')=='1' and mounted.parent.is_dir() else drive
        for prefix in ['results/vietnam','checkpoints']:
            directory=ROOT/prefix/args.model/args.run_id
            if not directory.exists():continue
            # CSV/config first, then best and last. Never back up an unfinished write.
            paths=sorted((f for f in directory.rglob('*') if f.is_file() and f.suffix!='.tmp'),
                         key=lambda f:(f.suffix=='.pth',f.name=='last.pth',str(f)))
            for source in paths:
                rel=source.relative_to(ROOT)
                fingerprint=(source.stat().st_mtime_ns,source.stat().st_size)
                key=str(destination_root)+'/'+str(rel)
                if copied.get(key)==fingerprint:continue
                copy_atomic(source,destination_root/'workspace'/rel)
                copied[key]=fingerprint
                if source.suffix=='.pth':
                    with source.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
                    sidecar=destination_root/'workspace'/Path(str(rel)+'.sha256')
                    sidecar.write_text(digest+'\n')
        print('CHECKPOINT_BACKUP_COMPLETE',args.model,args.run_id,str(destination_root),flush=True)
    original_save=training.save_torch
    def save_and_backup(path,value):
        original_save(path,value)
        if path.name=='last.pth' and not args.smoke:
            backup() # block the next epoch until last/best, history and figures are copied
            if os.environ.get('DOCTAMPER_LOCAL_MIRROR') == '1':
                export_epoch(args.model,args.run_id,value['epoch'])
    training.save_torch=save_and_backup
    try:
        training.run(argparse.Namespace(model=args.model,run_id=args.run_id,epochs=args.epochs,
                                        batch=args.batch,workers=args.workers,smoke=args.smoke))
    finally:
        if not args.smoke:backup()
    if not args.smoke:
        export_model(args.model,args.run_id)


def export_epoch(model,run_id,epoch):
    exports=Path('/content/doctamper_epoch_exports');exports.mkdir(exist_ok=True)
    destination=exports/(model+'.tar.gz');temp=exports/(model+'.tar.gz.partial')
    with tarfile.open(temp,'w:gz',compresslevel=1) as archive:
        result=ROOT/'results/vietnam'/model/run_id
        archive.add(result,arcname=str(result.relative_to(ROOT)))
        for name in ['best.pth','last.pth']:
            path=ROOT/'checkpoints'/model/run_id/name
            archive.add(path,arcname=str(path.relative_to(ROOT)))
    temp.replace(destination)
    with destination.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
    pieces=[]
    with destination.open('rb') as stream:
        index=0
        while chunk:=stream.read(24<<20):
            piece=exports/f'{model}.e{epoch:03d}.part{index:03d}'
            piece.write_bytes(chunk);pieces.append(piece.name);index+=1
    metadata=exports/(model+'.json');temporary=metadata.with_suffix('.tmp')
    temporary.write_text(json.dumps({'model':model,'run_id':run_id,'epoch':epoch,'sha256':digest,'parts':pieces})+'\n');temporary.replace(metadata)
    # Keep two generations, so a download started just before the next epoch can finish.
    for previous in exports.glob(model+'.e*.part*'):
        try:old_epoch=int(previous.name.split('.e',1)[1].split('.',1)[0])
        except ValueError:continue
        if old_epoch<epoch-1:previous.unlink(missing_ok=True)
    print('EPOCH_EXPORT_READY',model,epoch,flush=True)


def export_model(model,run_id):
    exports=Path('/content/doctamper_exports');exports.mkdir(exist_ok=True)
    destination=exports/(model+'.tar.gz');temp=exports/(model+'.tar.gz.partial')
    with tarfile.open(temp,'w:gz',compresslevel=1) as archive:
        result=ROOT/'results/vietnam'/model/run_id
        archive.add(result,arcname=str(result.relative_to(ROOT)))
        best=ROOT/'checkpoints'/model/run_id/'best.pth'
        archive.add(best,arcname=str(best.relative_to(ROOT)))
    temp.replace(destination)
    print('LOCAL_COLLECTION_EXPORT_READY',destination,flush=True)
    (Path('/content/doctamper_epoch_exports')/(model+'.json')).unlink(missing_ok=True)
    (Path('/content/doctamper_epoch_exports')/(model+'.tar.gz')).unlink(missing_ok=True)

if __name__=='__main__':main()
