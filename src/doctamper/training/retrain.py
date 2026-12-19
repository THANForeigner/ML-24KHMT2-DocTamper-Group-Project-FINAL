"""Five-model reruns with clean, full-split Train/Validation metrics each epoch.

Run one model per process: DTD and PSCC upstream both use a top-level `models` package.
No originals or test images are used for training/checkpoint selection.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import subprocess
import time

import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[3]
MODELS = ('dtd', 'swin_uper', 'catnet', 'mvss_net', 'pscc_net')
TYPES = ('Generation', 'CopyMove', 'Splicing')
DEFAULTS = {
    'dtd': dict(lr=1e-4, wd=1e-4, effective_batch=8, patience=7),
    'swin_uper': dict(lr=3e-5, decoder_lr=3e-4, wd=.01, effective_batch=16, patience=7),
    'catnet': dict(lr=1e-5, wd=1e-4, effective_batch=8, patience=6),
    'mvss_net': dict(lr=1e-4, wd=1e-4, effective_batch=8, patience=7),
    'pscc_net': dict(lr=1e-4, wd=0., effective_batch=6, patience=7),
}


def sha256(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def save_torch(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, temp)
    temp.replace(path)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(_):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)
    cv2.setNumThreads(0)


class VNDataset(Dataset):
    def __init__(self, rows, data, model, augment=False, quality=None):
        self.rows = rows.reset_index(drop=True)
        self.data, self.model = Path(data), model
        self.augment, self.quality, self.qmin = augment, quality, 100

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows.iloc[index]
        path = self.data / row.tampered_path
        image = cv2.imread(str(path))
        mask = cv2.imread(str(self.data / row.mask_path), cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None or image.shape[:2] != (512, 512):
            raise ValueError(f'Invalid input {row.sample_key}')
        mask = (mask > 127).astype(np.float32)
        quality = self.quality
        if self.augment and self.model != 'pscc_net' and random.random() < .5:
            low = self.qmin if self.model == 'dtd' else (70 if self.model == 'swin_uper' else 75)
            quality = random.randint(low, 100)
            if self.model == 'dtd':
                quality = random.randint(quality, 100)
        if quality is not None:
            ok, encoded = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, quality])
            if not ok:
                raise ValueError(f'JPEG encode failed {path}')
            raw = encoded.tobytes()
            image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        else:
            raw = path.read_bytes() if self.model in ('dtd', 'catnet') else None
        # Do not spatially transform DCT bins as if they were an RGB image.
        if self.augment and self.model in ('pscc_net', 'swin_uper', 'mvss_net'):
            if self.model in ('pscc_net', 'swin_uper'):
                k = random.randrange(4)
                image, mask = np.rot90(image, k), np.rot90(mask, k)
            if random.random() < .5:
                image, mask = np.flip(image, 1), np.flip(mask, 1)
            if self.model in ('swin_uper', 'mvss_net') and random.random() < .5:
                image, mask = np.flip(image, 0), np.flip(mask, 0)
            if self.model == 'swin_uper' and random.random() < .5:
                image = np.clip(image.astype(np.float32) * random.uniform(.9, 1.1)
                                + random.uniform(-10, 10), 0, 255).astype(np.uint8)
        rgb = cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_BGR2RGB)
        batch = {'mask': torch.from_numpy(np.ascontiguousarray(mask)),
                 'sample_key': row.sample_key, 'tamper_type': row.tamper_type}
        if self.model in ('dtd', 'catnet'):
            from doctamper.models.catnet.preprocessing import extract_features
            features = extract_features(raw)
            rgb = features.rgb  # RGB and frequency data decoded from the exact same JPEG.
            batch['dct'] = torch.from_numpy(features.bins.astype(np.int64))
            batch['qtb'] = torch.from_numpy(features.qtable.copy()).unsqueeze(0)
        x = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float() / 255.
        if self.model != 'pscc_net' and self.model != 'catnet':
            x = (x - torch.tensor([.485, .456, .406])[:, None, None]) / torch.tensor([.229, .224, .225])[:, None, None]
        batch['image'] = x
        if self.model == 'mvss_net':
            edge = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
            batch['edge'] = torch.from_numpy(cv2.resize(edge, (128, 128), interpolation=cv2.INTER_NEAREST).astype(np.float32))[None]
        return batch


def make_model(name, sources):
    provenance = {}
    if name == 'dtd':
        from doctamper.models.dtd.model import build_dtd_model
        assets = Path(sources['dtd_assets']).resolve()
        model = build_dtd_model(ROOT / 'external/DocTamper', assets)
        path = assets / 'dtd_doctamper.pth'
        state = torch.load(path, map_location='cpu', weights_only=False)
        state = state.get('state_dict', state)
        model.load_state_dict({k.removeprefix('module.'): v for k, v in state.items()}, strict=True)
        provenance = {'checkpoint': str(path), 'sha256': sha256(path)}
    elif name == 'swin_uper':
        from doctamper.models.swin_uper.model import build_swin_uper_model
        model = build_swin_uper_model(pretrained=True, grad_checkpointing=True)
        provenance = {'pretrained': 'timm ImageNet', 'pretrained_cfg': model.backbone.pretrained_cfg}
    elif name == 'catnet':
        from doctamper.models.catnet.bootstrap import prepare_source
        from doctamper.models.catnet.model import build_model, load_weights
        model = build_model(prepare_source(ROOT / 'external/CAT-Net'))
        path = Path(sources['catnet_weights'])
        load_weights(model, path)
        provenance = {'checkpoint': str(path), 'sha256': sha256(path)}
    elif name == 'mvss_net':
        from doctamper.models.mvss_net.model import build_mvss_net
        model = build_mvss_net(pretrained_base=False)
        path = Path(sources['mvss_weights'])
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        state = checkpoint.get('state_dict', checkpoint)
        model.load_state_dict({k.removeprefix('module.'): v for k, v in state.items()}, strict=True)
        provenance = {'checkpoint': str(path), 'sha256': sha256(path)}
    else:
        from doctamper.models.pscc_net.model import build_pscc_net, load_official_weights
        upstream = ROOT / 'external/PSCC-Net'
        model = build_pscc_net(upstream, crop_size=256)
        load_official_weights(model, upstream / 'checkpoint')
        provenance = {str(p.relative_to(upstream)): sha256(p) for p in [upstream/'checkpoint/HRNet_checkpoint/HRNet.pth', upstream/'checkpoint/NLCDetection_checkpoint/NLCDetection.pth']}
    return model, provenance


def dice(prob, target):
    dims = tuple(range(1, prob.ndim))
    return (1 - (2 * (prob * target).sum(dims) + 1e-6) /
            (prob.sum(dims) + target.sum(dims) + 1e-6)).mean()


def forward_loss(model, batch, name):
    image, target = batch['image'], batch['mask']
    with torch.autocast('cuda', dtype=torch.float16, enabled=name != 'pscc_net'):
        if name == 'dtd':
            logits = model(image, batch['dct'], batch['qtb'].long())
        elif name == 'catnet':
            from doctamper.models.catnet.preprocessing import model_inputs
            logits = model(model_inputs(image.permute(0, 2, 3, 1) * 255, batch['dct']), batch['qtb'])
        elif name == 'swin_uper':
            logits, aux = model(image, return_aux=True)
        elif name == 'mvss_net':
            edge, logits = model(image)
        else:
            preds = model(image)
    # Compute losses in FP32, in particular PSCC probabilities are already sigmoid.
    if name in ('dtd', 'catnet'):
        logits = F.interpolate(logits.float(), size=target.shape[-2:], mode='bilinear', align_corners=False)
        if name == 'dtd':
            from segmentation_models_pytorch.losses import LovaszLoss
            loss = F.cross_entropy(logits, target.long()) + LovaszLoss(mode='multiclass', from_logits=True)(logits, target.long())
        else:
            from doctamper.models.catnet.losses import segmentation_loss
            loss = segmentation_loss(logits, target.long())
        prob = logits.softmax(1)[:, 1]
    elif name == 'swin_uper':
        def bce_dice(x):
            x = x.float()[:, 0]
            return F.binary_cross_entropy_with_logits(x, target) + dice(x.sigmoid(), target)
        loss = bce_dice(logits) + .4 * bce_dice(aux)
        prob = logits.float()[:, 0].sigmoid()
    elif name == 'mvss_net':
        logits, edge = logits.float(), edge.float()
        edge_target = F.interpolate(batch['edge'], size=edge.shape[-2:], mode='nearest')
        loss = .8 * dice(logits.sigmoid(), target[:, None]) + .2 * dice(edge.sigmoid(), edge_target) + .5 * F.binary_cross_entropy_with_logits(logits[:, 0], target)
        prob = logits[:, 0].sigmoid()
    else:
        loss = target.new_zeros(())
        for pred in preds:
            pred = pred.float()[:, 0]
            if not torch.isfinite(pred).all():
                raise FloatingPointError('Nonfinite PSCC probability before BCE')
            if pred.min() < -1e-5 or pred.max() > 1 + 1e-5:
                raise FloatingPointError('PSCC probability outside [0,1]')
            pred = pred.clamp(0, 1)  # bilinear roundoff at sigmoid endpoints
            t = (F.interpolate(target[:, None], size=pred.shape[-2:], mode='bilinear', antialias=True)[:, 0] > .5).float()
            pos = t.mean().clamp(1e-6, 1 - 1e-6)
            weight = torch.where(t > 0, .5 / pos, .5 / (1 - pos))
            loss = loss + F.binary_cross_entropy(pred, t, weight=weight)
        prob = F.interpolate(preds[0].float(), size=target.shape[-2:], mode='bilinear', align_corners=True)[:, 0].clamp(0, 1)
    if not torch.isfinite(loss) or not torch.isfinite(prob).all():
        raise FloatingPointError(f'Nonfinite loss/probability for {name}')
    return loss, prob


def counts(prob, target):
    p, t = prob > .5, target > .5
    dims = tuple(range(1, p.ndim))
    return torch.stack(((p & t).sum(dims), (p & ~t).sum(dims), (~p & t).sum(dims), (~p & ~t).sum(dims)), 1).cpu().numpy()


def metrics(c):
    tp, fp, fn, tn = map(int, c)
    return dict(tp=tp, fp=fp, fn=fn, tn=tn,
                precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1),
                iou=tp / max(tp + fp + fn, 1), f1=2 * tp / max(2 * tp + fp + fn, 1),
                accuracy=(tp + tn) / max(tp + fp + fn + tn, 1))


def to_cuda(batch):
    return {k: v.cuda(non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}


@torch.inference_mode()
def evaluate(model, loader, name, label):
    model.eval()
    rows, total_loss, n = [], 0., 0
    started = time.time()
    for i, batch in enumerate(loader):
        batch = to_cuda(batch)
        loss, prob = forward_loss(model, batch, name)
        total_loss += loss.item() * len(prob)
        n += len(prob)
        for key, typ, c in zip(batch['sample_key'], batch['tamper_type'], counts(prob, batch['mask'])):
            rows.append(dict(sample_key=key, tamper_type=typ, **metrics(c)))
        if (i + 1) % 400 == 0:
            print(f'{label}: {n}/{len(loader.dataset)} images, {time.time()-started:.0f}s', flush=True)
    frame = pd.DataFrame(rows)
    return total_loss / n, metrics(frame[['tp', 'fp', 'fn', 'tn']].sum()), frame


def freeze_bn(model):
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()


def plot_history(path, history):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    h = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), layout='constrained')
    for ax, metric in zip(axes, ['loss', 'f1', 'accuracy']):
        for split in ['train', 'val']:
            ax.plot(h.epoch, h[f'{split}_{metric}'], 'o-', ms=3, label=split.capitalize())
        ax.set(xlabel='Epoch', ylabel=metric, title=metric)
        ax.legend(); ax.grid(alpha=.2)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def load_sources():
    return json.loads((ROOT / 'configs/retrain_sources.local.json').read_text())


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required; refusing to start long CPU training.')
    torch.set_num_threads(4)
    cv2.setNumThreads(0)
    seed_all(42)
    rows = pd.read_csv(ROOT / 'data/vietnam_v02_manifest.csv')
    sources = load_sources()
    cfg = {**DEFAULTS[args.model], 'model': args.model, 'seed': 42, 'max_epochs': args.epochs,
           'physical_batch': args.batch, 'workers': args.workers, 'pixel_threshold': .5,
           'train_eval': 'all unique 2973 clean tampered images, eval mode, no augmentation',
           'precision': 'FP32' if args.model == 'pscc_net' else 'autocast FP16 forward; FP32 losses/counts',
           'gradient_checkpointing': args.model == 'swin_uper',
           'freeze_bn_statistics': args.model == 'catnet' or args.batch == 1,
           'cltd_schedule': 'qmin=max(75,100-floor(completed effective updates/350)), synchronized once per epoch',
           'smoke': args.smoke, 'gradient_clip': 1.0,
           'objective': {'dtd':'CE + LovaszSoftmax', 'catnet':'CE + LovaszSoftmax per image',
                         'swin_uper':'BCE + per-image Dice + 0.4 auxiliary loss',
                         'mvss_net':'0.8 Dice(mask) + 0.2 Dice(edge) + 0.5 BCE(mask)',
                         'pscc_net':'four batch-balanced BCE scales'}[args.model],
           'optimizer': 'Adam' if args.model == 'pscc_net' else 'AdamW',
           'scheduler': 'StepLR(5,0.5)' if args.model == 'pscc_net' else 'cosine; Swin 2ep/CAT 1.5ep warmup',
           'sampling': 'WeightedRandomSampler by tamper_type, replacement, seed 42',
           'augmentation': {'dtd':'nested JPEG qmin..100 p=0.5', 'catnet':'JPEG 75..100 p=0.5',
                            'swin_uper':'H/V flip, Rot90, mild brightness/contrast, JPEG70..100 p=0.5',
                            'mvss_net':'H/V flip, JPEG75..100 p=0.5',
                            'pscc_net':'Rot90 and horizontal flip (8 transforms)'}[args.model]}
    if cfg['effective_batch'] % args.batch:
        raise ValueError('Physical batch must divide effective batch')
    output = ROOT / 'results/vietnam' / args.model / args.run_id
    checkpoint_dir = ROOT / 'checkpoints' / args.model / args.run_id
    for directory in [output / 'metrics', output / 'figures', checkpoint_dir]:
        directory.mkdir(parents=True, exist_ok=True)
    status_file = output / 'status.json'
    config_file = output / 'model_config.json'
    if config_file.exists() and json.loads(config_file.read_text())['training'] != cfg:
        raise ValueError('Run config changed: use a new run ID rather than mixing runs.')
    try:
        write_json(status_file, {'state': 'initializing', 'model': args.model})
        model, provenance = make_model(args.model, sources)
        model = model.cuda()
        init_provenance = {'training': cfg, 'initialization': provenance,
                           'parameters': sum(p.numel() for p in model.parameters()),
                           'manifest_sha256': sha256(ROOT / 'data/vietnam_v02_manifest.csv'),
                           'trainer_sha256': sha256(__file__),
                           'source_hashes': {str(p.relative_to(ROOT)): sha256(p) for p in (ROOT/'src/doctamper/models').rglob('*.py')},
                           'project_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()}
        if config_file.exists() and json.loads(config_file.read_text())['trainer_sha256'] != init_provenance['trainer_sha256']:
            raise ValueError('Trainer changed since this run started; use a new run ID.')
        write_json(config_file, init_provenance)
        write_json(output / 'environment.json', {'python': platform.python_version(), 'torch': torch.__version__,
                   'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0),
                   'vram_bytes': torch.cuda.get_device_properties(0).total_memory})
        split_rows = {s: rows[rows.split == s].copy() for s in ['train', 'val', 'test']}
        if args.smoke:
            split_rows = {s: pd.concat([d[d.tamper_type == t].head(2) for t in TYPES]) for s, d in split_rows.items()}
        train = VNDataset(split_rows['train'], sources['data_root'], args.model, augment=True)
        clean_train = VNDataset(split_rows['train'], sources['data_root'], args.model)
        val = VNDataset(split_rows['val'], sources['data_root'], args.model)
        generator = torch.Generator().manual_seed(42)
        frequency = train.rows.tamper_type.value_counts()
        weights = [1 / frequency[t] for t in train.rows.tamper_type]
        sampler = WeightedRandomSampler(weights, len(train), replacement=True, generator=generator)
        loader = DataLoader(train, batch_size=args.batch, sampler=sampler, num_workers=args.workers,
                            pin_memory=True, drop_last=True, worker_init_fn=seed_worker, generator=generator)
        # eval batch 1 makes the evaluation loss aggregation independent of VRAM-driven train batch.
        def eval_loader(data):
            return DataLoader(data, batch_size=1, shuffle=False, num_workers=args.workers,
                              pin_memory=True, worker_init_fn=seed_worker, generator=generator)
        train_eval_loader, val_loader = eval_loader(clean_train), eval_loader(val)
        groups = model.get_param_groups(cfg['lr'], cfg['decoder_lr'], cfg['wd']) if args.model == 'swin_uper' else model.parameters()
        Optimizer = torch.optim.Adam if args.model == 'pscc_net' else torch.optim.AdamW
        optimizer = Optimizer(groups, lr=cfg['lr'], weight_decay=cfg['wd'], foreach=False)
        if args.model == 'pscc_net':
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=.5)
        elif args.model in ('swin_uper', 'catnet'):
            def factor(epoch):
                warmup = 2 if args.model == 'swin_uper' else 1.5
                return (epoch + 1) / warmup if epoch + 1 < warmup else .1 + .9 * .5 * (1 + math.cos(math.pi * min(1., max(0., (epoch + 1 - warmup) / (args.epochs - warmup)))))
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
        else:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=1e-5)
        scaler = torch.amp.GradScaler('cuda', init_scale=1024., enabled=args.model != 'pscc_net')
        history, best, best_epoch, bad, updates = [], -1., 0, 0, 0
        last = checkpoint_dir / 'last.pth'
        if last.exists():
            saved = torch.load(last, map_location='cpu', weights_only=False)
            model.load_state_dict(saved['state_dict']); optimizer.load_state_dict(saved['optimizer'])
            scheduler.load_state_dict(saved['scheduler']); scaler.load_state_dict(saved['scaler'])
            history, best, best_epoch, bad, updates = [saved[k] for k in ['history', 'best', 'best_epoch', 'bad', 'updates']]
            random.setstate(saved['rng']['python']); np.random.set_state(saved['rng']['numpy'])
            torch.set_rng_state(saved['rng']['torch']); torch.cuda.set_rng_state_all(saved['rng']['cuda'])
            generator.set_state(saved['rng']['loader'])
            del saved
        accum = cfg['effective_batch'] // args.batch
        epochs = 1 if args.smoke else args.epochs
        for epoch in range(len(history) + 1, epochs + 1):
            if bad >= cfg['patience']:
                break
            started = time.time()
            torch.cuda.reset_peak_memory_stats()
            model.train()
            if cfg['freeze_bn_statistics']:
                freeze_bn(model)
            train.qmin = max(75, 100 - updates // 350)
            optimizer.zero_grad(set_to_none=True)
            optim_loss, seen = 0., 0
            for index, batch in enumerate(loader):
                batch = to_cuda(batch)
                loss, _ = forward_loss(model, batch, args.model)
                group_start = (index // accum) * accum
                group_samples = min(accum, len(loader) - group_start) * args.batch
                scaler.scale(loss * len(batch['mask']) / group_samples).backward()
                optim_loss += loss.item() * len(batch['mask']); seen += len(batch['mask'])
                if (index + 1) % accum == 0 or index + 1 == len(loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=not scaler.is_enabled())
                    old_scale = scaler.get_scale()
                    scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
                    if scaler.get_scale() >= old_scale:
                        updates += 1
                    else:
                        print(f'AMP skipped nonfinite gradients, scale={scaler.get_scale()}', flush=True)
                if (index + 1) % 100 == 0 or index + 1 == len(loader):
                    state = {'state': 'training', 'model': args.model, 'epoch': epoch, 'max_epochs': epochs,
                             'batch': index + 1, 'batches': len(loader), 'elapsed_sec': time.time() - started}
                    write_json(status_file, state)
                    print(json.dumps(state), flush=True)
            if updates == 0:
                raise FloatingPointError('No successful optimizer update; lower the AMP scale or disable AMP.')
            # Free last training activations before full deterministic evaluations.
            del batch, loss, _
            tr_loss, tr_metrics, _ = evaluate(model, train_eval_loader, args.model, f'Epoch {epoch} Train eval')
            val_loss, val_metrics, _ = evaluate(model, val_loader, args.model, f'Epoch {epoch} Validation')
            row = {'epoch': epoch, 'optimization_loss': optim_loss / seen,
                   'train_loss': tr_loss, 'val_loss': val_loss, 'learning_rate': optimizer.param_groups[0]['lr'],
                   'epoch_duration_sec': time.time() - started, 'cltd_q_min': train.qmin,
                   'peak_vram_mb': torch.cuda.max_memory_allocated() / 2**20,
                   **{'train_' + k: v for k, v in tr_metrics.items()}, **{'val_' + k: v for k, v in val_metrics.items()}}
            history.append(row)
            improved = val_metrics['f1'] > best
            if improved:
                best, best_epoch, bad = val_metrics['f1'], epoch, 0
            else:
                bad += 1
            pd.DataFrame(history).to_csv(output / 'metrics/train_history.csv', index=False)
            plot_history(output / 'figures/training_curves.png', history)
            arch = model.get_architecture_config() if args.model == 'swin_uper' else {}
            payload = {'state_dict': model.state_dict(), 'arch_config': arch, 'crop_size': 256,
                       'epoch': epoch, 'val_f1': val_metrics['f1'], 'run_config': cfg}
            if improved:
                save_torch(checkpoint_dir / 'best.pth', payload)
            scheduler.step()
            payload.update(optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), scaler=scaler.state_dict(),
                           history=history, best=best, best_epoch=best_epoch, bad=bad, updates=updates,
                           rng={'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(),
                                'cuda': torch.cuda.get_rng_state_all(), 'loader': generator.get_state()})
            save_torch(last, payload)
            del payload
            print(json.dumps({'epoch_complete': row, 'best_epoch': best_epoch}), flush=True)
        best_path = checkpoint_dir / 'best.pth'
        lock = {'checkpoint_sha256': sha256(best_path), 'best_epoch': best_epoch, 'val_f1': best,
                'pixel_threshold': .5, 'manifest_sha256': init_provenance['manifest_sha256']}
        lock_file = output / 'metrics/test_lock.json'
        if lock_file.exists() and json.loads(lock_file.read_text()) != lock:
            raise RuntimeError('Test lock differs; refusing to overwrite evaluation')
        write_json(lock_file, lock)
        state = torch.load(best_path, map_location='cpu', weights_only=False)
        model.load_state_dict(state['state_dict']); del state
        for quality in [None, 90, 80, 75]:
            test = VNDataset(split_rows['test'], sources['data_root'], args.model, quality=quality)
            _, _, per = evaluate(model, eval_loader(test), args.model, f'Test Q={quality}')
            per.to_csv(output / 'metrics' / ('test_per_sample_iou.csv' if quality is None else f'test_Q{quality}_per_sample.csv'), index=False)
            table = []
            for category in ('All', *TYPES):
                subset = per if category == 'All' else per[per.tamper_type == category]
                metric = metrics(subset[['tp', 'fp', 'fn', 'tn']].sum())
                table.append({'Category': category, 'IoU': metric['iou'], 'Precision': metric['precision'],
                              'Recall': metric['recall'], 'F1-score': metric['f1'], 'Accuracy': metric['accuracy']})
            if quality is None:
                pd.DataFrame(table).to_csv(output / 'metrics/exp2_finetuned_metrics.csv', index=False)
                robustness = []
            robustness.append({'JPEG_Quality': 'Original' if quality is None else f'QF={quality}', **{k: table[0][k] for k in ['IoU', 'Precision', 'Recall', 'F1-score']}})
            pd.DataFrame(robustness).to_csv(output / 'metrics/robustness_jpeg.csv', index=False)
        pd.DataFrame([{'Model': args.model, 'Best epoch': best_epoch, 'Epochs completed': len(history),
                       'Best val F1': best, 'Best val IoU': history[best_epoch-1]['val_iou'],
                       'Train time (s)': sum(r['epoch_duration_sec'] for r in history),
                       'Peak VRAM (MB)': max(r['peak_vram_mb'] for r in history)}]).to_csv(output / 'metrics/training_summary.csv', index=False)
        write_json(status_file, {'state': 'completed', **lock, 'epochs_completed': len(history), 'smoke': args.smoke})
        print('COMPLETED', args.model, args.run_id, flush=True)
    except Exception as exc:
        write_json(status_file, {'state': 'failed', 'model': args.model, 'error': repr(exc)})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=MODELS, required=True)
    parser.add_argument('--run-id', default='run_02_full_learning_curves')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch', type=int, default=2)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.batch < 1 or args.epochs < 3 or args.workers < 0:
        parser.error('batch >= 1, epochs >= 3, workers >= 0 required')
    run(args)


if __name__ == '__main__':
    main()
