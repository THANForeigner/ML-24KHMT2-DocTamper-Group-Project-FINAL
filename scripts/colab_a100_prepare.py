#!/usr/bin/env python3
"""Resolve inputs from mounted Drive or public sources, then verify every hash."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import zipfile

ROOT=Path(__file__).resolve().parents[1]


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def extract(archive,target):
    target=Path(target).resolve();target.mkdir(parents=True,exist_ok=True)
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():
                if not (target/name).resolve().is_relative_to(target):raise ValueError('Unsafe ZIP path')
            z.extractall(target)
    else:
        with tarfile.open(archive) as t:
            for m in t.getmembers():
                if not (target/m.name).resolve().is_relative_to(target) or m.issym() or m.islnk():raise ValueError('Unsafe TAR path')
            t.extractall(target,filter='data')


def dataset_root(parent):
    parent=Path(parent)
    if all((parent/s).is_dir() for s in ['train','val','test']):return parent
    import os
    for current,dirs,_ in os.walk(parent):
        root=Path(current)
        if len(root.relative_to(parent).parts)>5:
            dirs[:]=[];continue
        if all(s in dirs for s in ['train','val','test']):return root
    return None


def obtain(path,expected,drive_candidates,url=None,gdrive_id=None):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and sha(path)==expected:return
    for candidate in drive_candidates:
        if candidate.is_file() and sha(candidate)==expected:
            shutil.copy2(candidate,path);return
    import gdown
    temp=path.with_name(path.name+'.part')
    if gdrive_id:gdown.download(id=gdrive_id,output=str(temp),quiet=False)
    else:
        import requests
        with requests.get(url,stream=True,timeout=120) as r,temp.open('wb') as f:
            r.raise_for_status()
            for chunk in r.iter_content(8<<20):f.write(chunk)
    if not temp.exists() or sha(temp)!=expected:raise RuntimeError(f'Pretrained hash mismatch: {path.name}')
    temp.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--drive-root',required=True)
    p.add_argument('--data-path',default='')
    p.add_argument('--models',default='dtd,swin_uper,catnet,mvss_net,pscc_net')
    args=p.parse_args();drive=Path(args.drive_root);mydrive=drive.parent
    assigned=set(args.models.split(','))
    inputs=drive/'inputs';inputs.mkdir(parents=True,exist_ok=True)
    target=ROOT/'local_data';target.mkdir(exist_ok=True)
    data=dataset_root(target)
    if data is None:
        candidates=[]
        if args.data_path:candidates.append(Path(args.data_path))
        candidates += [inputs/'vietnam_v02.zip',inputs/'vietnam_v02.tar.gz']
        for folder in [mydrive/'DTD_VN_Project/data',mydrive/'DocTamper/data',mydrive/'PSCC_VN_Project/data']:
            if folder.exists():candidates+=sorted(folder.glob('*.zip'))
        for path in candidates:
            if path.is_dir():data=dataset_root(path)
            elif path.is_file():extract(path,target);data=dataset_root(target)
            if data:break
        if data is None:
            import requests
            archive=target/'kaggle.zip'
            print('Downloading public Vietnam V02 dataset from Kaggle',flush=True)
            with requests.get('https://www.kaggle.com/api/v1/datasets/download/thaihon39/vietnam-document-forgery-v02',stream=True,timeout=120) as r,archive.open('wb') as out:
                r.raise_for_status()
                for chunk in r.iter_content(8<<20):out.write(chunk)
            if not zipfile.is_zipfile(archive):raise RuntimeError('Kaggle did not return a ZIP; set DATA_PATH in notebook to the existing Drive dataset ZIP')
            copy=inputs/'vietnam_v02.zip'
            if not copy.exists():shutil.copy2(archive,copy)
            extract(archive,target);data=dataset_root(target)
        if data is None:raise RuntimeError('Dataset archive has no train/val/test directory')
    # Use local SSD for per-image random access, even when source is a Drive directory.
    if str(data).startswith('/content/drive/'):
        local=target/'vietnam_v02'
        shutil.copytree(data,local,dirs_exist_ok=True);data=local
    assets=ROOT/'assets';assets.mkdir(exist_ok=True)
    specs=[
        ('vph_imagenet.pt','f4e99cbcbd5f17a0004278a57e3ff199a0de7189345d7e6924e104710d602898','1t1dzZvIZSHk9lQo0pEl87CZk7gdOfSXN'),
        ('swin_imagenet.pt','1436a2d793dbbb74c9578a68e52d0e7deaa3f305560a34d287a8e4edc866b245','11RFruGlabokfgqteNleKotNLwopnt-GE'),
        ('dtd_doctamper.pth','81291d19e0c92fd56a8e76f422114a9c6bc6f67f4ac03a0facc18a045894a8c1','1xfnkjdxtUwP_tpfALcLSIVqXNaLjwX3m'),
        ('mvssnet_casia.pt','080bc6c3aae59f748b547dbf090786fe9d31a6e50749daaa40871e298d6a7e50','1MHoe91a24GiBMG2JYoghPRDd4Ro6RIVq')]
    sources=[inputs,inputs/'assets',mydrive/'DTD_VN_Project/weights',mydrive/'DocTamper/assets',mydrive/'MVSSNet_VN_Project/weights']
    for name,expected,identifier in specs:
        if name=='mvssnet_casia.pt' and 'mvss_net' not in assigned:continue
        if name!='mvssnet_casia.pt' and 'dtd' not in assigned:continue
        obtain(assets/name,expected,[d/name for d in sources],gdrive_id=identifier)
    cat='CAT_full_v2.pth.tar'
    if 'catnet' in assigned:obtain(assets/cat,'f82aaafdd1142775231feedcea0bb7027f7370561d9e8d107465454001865989',[d/cat for d in sources],url='https://huggingface.co/jtz18/CAT-NET/resolve/2ced5df408b6e74ee83aa7f95c0792045fae4efc/CAT_full_v2.pth.tar')
    pscc=ROOT/'external/PSCC-Net/checkpoint'
    for name,expected in ([] if 'pscc_net' not in assigned else [('HRNet_checkpoint/HRNet.pth','d3b21edc4930187a6801cc818bd7b999fb5d8078d8f2e2193572e91ea5160096'),('NLCDetection_checkpoint/NLCDetection.pth','11ea3461253cf059b299ad4b6b89008485f94a2d2b2da83ec28c2282a095b00b')]):
        obtain(pscc/name,expected,[inputs/'pscc'/name],url='https://raw.githubusercontent.com/proteus1991/PSCC-Net/53e5ff77d8dc5feddda060cd085f9b765761f816/checkpoint/'+name)
    # Persist pretrained files once, so resume does not depend on public download quotas.
    for path in assets.iterdir():
        if path.is_file() and not path.name.endswith('.part'):
            destination=inputs/'assets'/path.name;destination.parent.mkdir(exist_ok=True)
            if not destination.exists() or destination.stat().st_size!=path.stat().st_size:shutil.copy2(path,destination)
    config={'data_root':str(data.resolve()),'dtd_assets':str(assets.resolve()),'catnet_weights':str((assets/cat).resolve()),'mvss_weights':str((assets/'mvssnet_casia.pt').resolve())}
    (ROOT/'configs/retrain_sources.local.json').write_text(json.dumps(config,indent=2)+'\n')
    subprocess.run([sys.executable,str(ROOT/'scripts/audit_retraining_inputs.py')],cwd=ROOT,check=True)
    print('All inputs verified; data and pretrained assets are ready.',flush=True)


if __name__=='__main__':main()
