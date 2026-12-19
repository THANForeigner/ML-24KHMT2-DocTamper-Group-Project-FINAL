#!/usr/bin/env python3
"""Re-evaluate Kaggle Swin FP16 snapshots on unaugmented fixed Train/Val splits."""
import csv, hashlib, json, math, os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
OUT = ROOT / 'results/vietnam/swin_uper/run_01_swin_uper_tuned/reconstructed_learning_curves'
CKPTS = ROOT / 'checkpoints/swin_uper/run_01_swin_uper_tuned/epochs'
MARKER = ROOT / 'results/retraining_logs/gpu_available_for_swin_eval.json'
MANIFEST = ROOT / 'data/vietnam_v02_manifest.csv'
EXPECTED = '9ee03b7ab70657ee20170a1d998bb314a82d48ef8292cd24aca9d6a021fe5f4f'

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024), b''): h.update(b)
    return h.hexdigest()

def atomic_json(path, data):
    tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(data, indent=2)+'\n'); os.replace(tmp,path)

def gpu_allowed():
    try: return json.loads(MARKER.read_text()).get('allow_gpu') is True
    except (FileNotFoundError, ValueError): return False

def maybe_release_gpu():
    # Only release automatically after the recorded training completed and all MVSS
    # processes exited. Failed, initializing and missing statuses always wait.
    import subprocess
    status=ROOT/'results/vietnam/mvss_net/run_02_full_learning_curves/status.json'
    try:
        if json.loads(status.read_text()).get('state') != 'completed': return
        ps=subprocess.check_output(['ps','-eo','pid=,stat=,args='],text=True)
        for line in ps.splitlines():
            parts=line.strip().split(None,2)
            if len(parts)==3 and not parts[1].startswith('Z') and ('resume_mvss_stable_eval.py' in parts[2] or ('retrain_all.py' in parts[2] and 'mvss' in parts[2])): return
        launcher=json.loads((ROOT/'results/retraining_logs/run_02_full_learning_curves/mvss_local_launcher.json').read_text())
        pid=launcher.get('pid')
        if pid and Path(f'/proc/{pid}/stat').exists() and Path(f'/proc/{pid}/stat').read_text().split()[2] != 'Z': return
        atomic_json(MARKER, {'allow_gpu':True,'reason':'MVSS status completed and launcher/MVSS processes exited','source':'swin evaluator queue','timestamp':time.time()})
    except (OSError, ValueError, KeyError, subprocess.SubprocessError): return

def main():
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from torch.utils.data import Dataset, DataLoader
    from doctamper.models.swin_uper.model import build_swin_uper_model
    from doctamper.models.swin_uper.preprocessing import normalize_rgb_chw
    OUT.mkdir(parents=True,exist_ok=True)
    if sha(MANIFEST)!=EXPECTED: raise RuntimeError('Unexpected dataset manifest SHA256')
    rows=list(csv.DictReader(MANIFEST.open()))
    data_root=Path(json.loads((ROOT/'configs/retrain_sources.local.json').read_text())['data_root'])
    class Data(Dataset):
        def __init__(self, split, expected):
            self.rows=[r for r in rows if r['split']==split]
            if len(self.rows)!=expected or len({r['sample_key'] for r in self.rows})!=expected: raise ValueError('Invalid split '+split)
        def __len__(self): return len(self.rows)
        def __getitem__(self,i):
            r=self.rows[i]
            with Image.open(data_root/r['tampered_path']) as im: rgb=np.asarray(im.convert('RGB'),dtype=np.uint8)
            with Image.open(data_root/r['mask_path']) as im: mask=np.asarray(im.convert('L'),dtype=np.uint8)
            if rgb.shape != (512,512,3) or mask.shape != (512,512): raise ValueError('Invalid image shape '+r['sample_key'])
            return torch.from_numpy(normalize_rgb_chw(rgb)),torch.from_numpy((mask>127).astype(np.float32)).unsqueeze(0)
    def loss(logits, target, name):
        logits=logits.float(); target=target.float()
        bce=F.binary_cross_entropy_with_logits(logits,target)
        if name=='bce_only': return bce
        if name in ('bce_dice','focal_dice'):
            p=torch.sigmoid(logits); inter=(p*target).sum((1,2,3)); den=p.sum((1,2,3))+target.sum((1,2,3))
            dice=(1-(2*inter+1)/(den+1)).mean()
            if name=='bce_dice': return bce+dice
            el=F.binary_cross_entropy_with_logits(logits,target,reduction='none'); pt=torch.exp(-el)
            return ((.75*target+.25*(1-target))*(1-pt)**2*el).mean()+dice
        if name=='bce_lovasz':
            losses=[]
            for log,lab in zip(logits[:,0],target[:,0]):
                lab=lab.flatten(); err=1-log.flatten()*(2*lab-1); err,perm=err.sort(descending=True); gt=lab[perm]; gts=gt.sum(); j=1-(gts-gt.cumsum(0))/(gts+(1-gt).cumsum(0)).clamp(min=1e-6); grad=torch.cat((j[:1],j[1:]-j[:-1])); losses.append(torch.dot(F.elu(err)+1,grad))
            return bce+torch.stack(losses).mean()
        raise ValueError('Unknown loss '+str(name))
    loaders={s:DataLoader(Data(s,n),batch_size=1,shuffle=False,num_workers=2,pin_memory=True) for s,n in [('train',2973),('val',819)]}
    checkpoints=list(csv.DictReader((ROOT/'docs/audits/swin_kaggle_v5/checkpoint_manifest.csv').open()))
    if len(checkpoints)!=21: raise ValueError('Expected 21 checkpoint hashes')
    while not gpu_allowed():
        maybe_release_gpu()
        if not gpu_allowed(): print('Waiting for GPU authorization / completed MVSS',flush=True);time.sleep(60)
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    for info in checkpoints:
        ep=int(info['epoch']); result=OUT/f'epoch_{ep:03d}.json'
        if result.exists():
            old=json.loads(result.read_text())
            if old['checkpoint_sha256']!=info['sha256'] or old['train_samples']!=2973 or old['val_samples']!=819: raise ValueError('Invalid existing epoch result')
            continue
        while not gpu_allowed(): print('GPU authorization revoked; waiting',flush=True);time.sleep(60)
        path=CKPTS/info['filename']
        while not path.exists(): print(f'Waiting for verified checkpoint {ep}',flush=True);time.sleep(60)
        if sha(path)!=info['sha256']: raise ValueError(f'Checkpoint {ep} hash mismatch')
        ck=torch.load(path,map_location='cpu',weights_only=False)
        if int(ck['epoch'])!=ep: raise ValueError('Wrong checkpoint epoch')
        arch=ck['arch_config'];cfg=ck['selected_config']; print('Epoch',ep,'config',cfg,flush=True)
        model=build_swin_uper_model(**{k:arch[k] for k in ('backbone_name','img_size','fpn_dim','num_classes','drop_path_rate','dropout','pool_scales','use_aux_head')},pretrained=False)
        model.load_state_dict(ck['model_state_dict'],strict=True);del ck
        model=model.cuda().eval();torch.cuda.reset_peak_memory_stats(); record={'epoch':ep,'checkpoint_sha256':info['sha256'],'loss_name':cfg['loss_name'],'historical_val_f1_fp32':float(info['val_f1']),'historical_val_loss_fp32':float(info['val_loss'])}
        with torch.inference_mode():
            for split,loader in loaders.items():
                tp=fp=fn=tn=0; total=0;ls=0.
                for i,(x,y) in enumerate(loader):
                    x=x.cuda(non_blocking=True);y=y.cuda(non_blocking=True);z=model(x,return_aux=False);v=loss(z,y,cfg['loss_name'])
                    if not torch.isfinite(v) or not torch.isfinite(z).all(): raise ValueError('Nonfinite inference')
                    pred=torch.sigmoid(z)>0.5;gt=y>0.5
                    tp+=int((pred & gt).sum());fp+=int((pred & ~gt).sum());fn+=int((~pred & gt).sum());tn+=int((~pred & ~gt).sum());total+=x.size(0);ls+=v.item()*x.size(0)
                    if i==0: print(f'Epoch {ep} {split} batch1 peak MiB {torch.cuda.max_memory_allocated()/2**20:.1f}',flush=True)
                    if (i+1)%500==0: print(f'Epoch {ep} {split} {i+1}/{len(loader)}',flush=True)
                if tp+fp+fn+tn!=total*512*512: raise ValueError('Pixel count mismatch')
                safe=lambda a,b:a/b if b else 0.0
                record.update({f'{split}_{k}':v for k,v in dict(samples=total,loss=ls/total,tp=tp,fp=fp,fn=fn,tn=tn,precision=safe(tp,tp+fp),recall=safe(tp,tp+fn),f1=safe(2*tp,2*tp+fp+fn),iou=safe(tp,tp+fp+fn),accuracy=safe(tp+tn,tp+fp+fn+tn)).items()})
        record['peak_vram_mib']=torch.cuda.max_memory_allocated()/2**20
        atomic_json(result,record);del model;torch.cuda.empty_cache();write_outputs()
        print('Completed epoch',ep,flush=True)
    write_outputs()

def write_outputs():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    records=[json.loads(p.read_text()) for p in sorted(OUT.glob('epoch_[0-9][0-9][0-9].json'))]
    if not records:return
    tmp=OUT/'history_eval.csv.tmp'
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    os.replace(tmp,OUT/'history_eval.csv')
    for metric in ('loss','f1','accuracy'):
        fig,ax=plt.subplots(figsize=(8,4.5))
        for split in ('train','val'): ax.plot([r['epoch'] for r in records],[r[f'{split}_{metric}'] for r in records],marker='o',label=split.title())
        ax.set(xlabel='Epoch',ylabel=metric.upper(),title=f'Swin-UPer: FP16 snapshot re-evaluation ({metric.upper()})');ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(OUT/f'{metric}_train_val.png',dpi=180);plt.close(fig)

if __name__=='__main__': main()
