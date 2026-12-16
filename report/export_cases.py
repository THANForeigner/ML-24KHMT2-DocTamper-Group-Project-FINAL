"""Render matched test cases using the four local best checkpoints, one process per model."""
from pathlib import Path
import json
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUN = 'run_02_full_learning_curves'
MODELS = {'dtd': 'DTD', 'mvss_net': 'MVSS-Net', 'catnet': 'CAT-Net', 'pscc_net': 'PSCC-Net'}
KEYS = ['test/Generation/1693_0a99640c_cut_02', 'test/CopyMove/1882_cut_01']
ROWS = pd.read_csv(ROOT/'data/vietnam_v02_manifest.csv').set_index('sample_key', drop=False).loc[KEYS]


def predict(name, folder):
    sys.path.insert(0, str(ROOT/'src'))
    import torch
    from doctamper.training import retrain as tr
    tr.seed_all(42)
    torch.set_num_threads(4)
    sources = tr.load_sources()
    base = ROOT/'results/vietnam'/name/RUN/'metrics'
    expected = pd.read_csv(base/'test_per_sample_iou.csv').set_index('sample_key')
    checkpoint = ROOT/'checkpoints'/name/RUN/'best.pth'
    if tr.sha256(checkpoint) != json.loads((base/'test_lock.json').read_text())['checkpoint_sha256']:
        raise ValueError(name)
    model, _ = tr.make_model(name, sources)
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=False)['state_dict'])
    model.cuda().eval()
    data = tr.VNDataset(ROWS, sources['data_root'], name)
    with torch.inference_mode():
        for i, batch in enumerate(tr.DataLoader(data, batch_size=1)):
            batch = tr.to_cuda(batch)
            _, prob = tr.forward_loss(model, batch, name)
            counts = tr.counts(prob, batch['mask'])[0]
            np.testing.assert_array_equal(counts, expected.loc[KEYS[i], ['tp','fp','fn','tn']].to_numpy())
            np.save(folder/f'{name}{i}', (prob[0] > .5).cpu().numpy())


def render(folder):
    from PIL import Image
    import matplotlib.pyplot as plt
    root = Path(json.loads((ROOT/'configs/retrain_sources.local.json').read_text())['data_root'])
    fig, axes = plt.subplots(2, 5, figsize=(13, 5.8), layout='constrained')
    for i, row in enumerate(ROWS.itertuples()):
        gt = np.asarray(Image.open(root/row.mask_path).convert('L')) > 127
        rgb = np.asarray(Image.open(root/row.tampered_path).convert('RGB'))
        for j, (model, label) in enumerate([('', 'Nhãn vùng sửa'), *MODELS.items()]):
            ax = axes[i,j]
            ax.imshow(rgb, alpha=.55)
            if model:
                pred = np.load(folder/f'{model}{i}.npy')
                label += f' • {np.sum(pred & gt)/np.sum(pred | gt):.3f}'.replace('.', ',')
                overlay = np.zeros((*gt.shape,4), dtype=np.uint8)
                overlay[gt & pred] = [0,124,96,240]
                overlay[gt & ~pred] = [213,80,0,240]
                overlay[~gt & pred] = [46,82,205,240]
                ax.imshow(overlay, interpolation='nearest')
            else:
                ax.contour(gt, levels=[.5], colors='#121631', linewidths=1.4)
                label = row.tamper_type + ' • nhãn'
            ax.set_title(label, fontsize=13)
            ax.axis('off')
    fig.savefig(ROOT/'report/figures/cases.png', dpi=205)


if __name__ == '__main__':
    if len(sys.argv) > 1:
        predict(sys.argv[1], Path(sys.argv[2]))
    else:
        with tempfile.TemporaryDirectory() as tmp:
            for name in MODELS:
                subprocess.run([sys.executable, __file__, name, tmp], cwd=ROOT, check=True)
            render(Path(tmp))
