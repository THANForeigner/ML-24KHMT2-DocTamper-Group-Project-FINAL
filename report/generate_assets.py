"""Validate the selected runs and rebuild the final report from recorded counts."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
MODELS = {'dtd':'DTD', 'swin_uper':'Swin-UPer', 'mvss_net':'MVSS-Net',
          'catnet':'CAT-Net', 'pscc_net':'PSCC-Net'}
CATEGORIES = ['Generation', 'CopyMove', 'Splicing']
sources = {}


def read(path):
    sources[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return json.loads(path.read_text()) if path.suffix == '.json' else pd.read_csv(path)


def table(name, caption, headers, rows, decimals=4, colspec=None, tabcolsep=None):
    if colspec is None:
        colspec = 'l' + 'r' * (len(headers) - 1)
    lines = [r'\begin{table}[H]\centering\small']
    if tabcolsep:
        lines.append(r'\setlength{\tabcolsep}{' + tabcolsep + '}')
    lines += [r'\caption{'+caption+r'}\label{tab:'+name+'}',
              r'\begin{tabular}{'+colspec+r'}\toprule',
              ' & '.join(headers)+r' \\\midrule']
    for row in rows:
        cells = []
        for x in row:
            if isinstance(x, tuple):
                val, fmt = x
                cells.append(format(val, fmt).replace('.', ','))
            elif isinstance(x, float):
                s = f'{abs(x):.{decimals}f}'.replace('.', ',')
                cells.append((r'$-$' + s) if x < 0 else s)
            else:
                cells.append(str(x))
        lines.append(' & '.join(cells)+r' \\')
    lines.append(r'\bottomrule\end{tabular}\end{table}')
    (OUT/'tables'/f'{name}.tex').write_text('\n'.join(lines)+'\n')


def verify_test(frame, expected, ids):
    assert set(frame.sample_key) == ids and len(frame) == len(ids)
    counts = frame[['tp','fp','fn','tn']]
    assert (counts >= 0).all().all() and (counts.sum(axis=1) == 512**2).all()
    tp, fp, fn, tn = counts.sum()
    np.testing.assert_allclose([tp/(tp+fp), tp/(tp+fn), 2*tp/(2*tp+fp+fn), tp/(tp+fp+fn)],
                               [expected[k] for k in ['Precision','Recall','F1-score','IoU']])
    return tn, fp, fn, tp


def main():
    manifest = read(ROOT/'data/vietnam_v02_manifest.csv')
    test = manifest[manifest.split == 'test']
    assert test.sample_key.nunique() == 815
    plt.rcParams.update({'font.size':11, 'axes.spines.top':False, 'axes.spines.right':False})
    cm, panels = plt.subplots(3,2,figsize=(9,6.6),layout='constrained')
    overall, types, jpeg, training, overfit, locks = [], [], [], [], [], {}
    sizes = []
    for i,(model,label) in enumerate(MODELS.items()):
        swin = model == 'swin_uper'
        run = 'run_01_swin_uper_tuned' if swin else 'run_02_full_learning_curves'
        base = ROOT/'results/vietnam'/model/run
        metrics = base/'metrics'
        lock = read(metrics/'test_lock.json')
        config = read(base/'model_config.json')
        locks[label] = dict(run=run, sha256=lock.get('best_checkpoint_sha256') or lock['checkpoint_sha256'])
        summary = read(metrics/'training_summary.csv').iloc[0]
        best = int(summary['Best epoch'])
        if swin:
            h = read(base/'reconstructed_learning_curves/history_eval.csv')
            snaps = read(metrics/'checkpoint_manifest.csv')
            assert h.checkpoint_sha256.tolist() == snaps.sha256.tolist()
            np.testing.assert_allclose(h.historical_val_f1_fp32, snaps.val_f1)
            score = h.historical_val_f1_fp32
        else:
            status = read(base/'status.json')
            assert status['state']=='completed' and not status['smoke']
            assert status['checkpoint_sha256']==lock['checkpoint_sha256']
            assert config['manifest_sha256']==lock['manifest_sha256']==sources['data/vietnam_v02_manifest.csv']
            h = read(metrics/'train_history.csv')
            score = h.val_f1
        assert h.epoch.tolist()==list(range(1,int(summary['Epochs completed'])+1))
        assert best == int(h.epoch[score.idxmax()])
        np.testing.assert_allclose(score.max(), summary['Best val F1'])
        fig, axes = plt.subplots(1,2,figsize=(9.3,2.15),layout='constrained')
        for split,size,color,title in [('train',2973,'#135d91','Train'),('val',819,'#be490e','Validation')]:
            tp,fp,fn,tn = (h[split+'_'+k] for k in ['tp','fp','fn','tn'])
            assert ((tp+fp+fn+tn)==size*512**2).all()
            np.testing.assert_allclose(h[split+'_f1'],2*tp/(2*tp+fp+fn))
            for ax,key in zip(axes,['loss','f1']):
                y = h[split+'_'+key]
                assert np.isfinite(y).all()
                ax.plot(h.epoch,y,'.-',color=color,label=title,lw=1.6)
        for ax,metric in zip(axes,['Loss','F1']):
            ax.axvline(best,ls='--',color='#505b63',lw=1,label='Epoch chọn')
            ax.set(xlabel='Epoch',ylabel=metric,xticks=np.unique(np.linspace(1,len(h),6).round()))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:.1f}'.replace('.', ',')))
            ax.grid(alpha=.18)
        axes[1].set_ylim(0,1)
        axes[0].legend(frameon=False,fontsize=8.5)
        fig.savefig(OUT/'figures'/f'{model}.pdf')
        plt.close(fig)
        per = read(metrics/'test_per_sample_iou.csv')
        result = read(metrics/'exp2_finetuned_metrics.csv').set_index('Category')
        a = result.loc['All']
        tn,fp,fn,tp = verify_test(per,a,set(test.sample_key))
        for cat in CATEGORIES:
            verify_test(per[per.tamper_type==cat],result.loc[cat],set(test[test.tamper_type==cat].sample_key))
        area = (per.tp + per.fn) / 512**2
        bins = [per[area < .005], per[(area >= .005) & (area < .01)], per[area >= .01]]
        assert [len(group) for group in bins] == [262,328,225]
        row = [label]
        for group in bins:
            hits = 2 * group.tp.sum()
            row.append(hits / (hits + group.fp.sum() + group.fn.sum()))
        sizes.append(row)
        rob = read(metrics/'robustness_jpeg.csv')
        assert rob.JPEG_Quality.tolist()==['Original','QF=90','QF=80','QF=75']
        np.testing.assert_allclose(rob['F1-score'].iloc[0], a['F1-score'])
        if not swin:
            for q in [90,80,75]:
                verify_test(read(metrics/f'test_Q{q}_per_sample.csv'),
                            rob.set_index('JPEG_Quality').loc[f'QF={q}'],set(test.sample_key))
        overall.append([label,a.Precision,a.Recall,a['F1-score'],a.IoU,(tp+tn)/(815*512**2)])
        types.append([label,*result.loc[CATEGORIES,'F1-score']])
        retention_pct = 100.0 * float(rob['F1-score'].iloc[-1]) / float(rob['F1-score'].iloc[0])
        jpeg.append([label,*rob['F1-score'],(retention_pct,'.2f')])
        tr_f1 = float(h.train_f1.iloc[best-1])
        val_f1 = float(score.max())
        te_f1 = float(a['F1-score'])
        training.append([label,best,len(h),tr_f1,val_f1,te_f1])
        train_hours = float(summary['Train time (s)']) / 3600.0
        peak_vram = int(round(float(summary['Peak VRAM (MB)'])))
        verdict = {
            'DTD': 'Quá khớp vừa (cuối)',
            'Swin-UPer': 'Quá khớp nhẹ + lệch tập',
            'MVSS-Net': 'Quá khớp sớm (sau ep 7)',
            'CAT-Net': 'Quá khớp mạnh',
            'PSCC-Net': 'Thiếu khớp + bất ổn',
        }[label]
        overfit.append([label, tr_f1 - val_f1, val_f1 - te_f1, (train_hours, '.2f'),
                        f'{peak_vram:,}'.replace(',', '.'), verdict])
        ax = panels.flat[i]
        matrix = np.array([[tn,fp],[fn,tp]])
        ratios = matrix / matrix.sum(axis=1,keepdims=True)
        ax.imshow(ratios,cmap='Blues',vmin=0,vmax=1,aspect='auto')
        ax.set(title=label,xticks=[0,1],yticks=[0,1],xticklabels=['Đoán sạch','Đoán sửa'],
               yticklabels=['Sạch','Sửa'])
        for (r,c),n in np.ndenumerate(matrix):
            ax.text(c,r,f'{n:,}'.replace(',','.')+f'\n{ratios[r,c]:.2%}'.replace('.',','),
                    ha='center',va='center',color='white' if ratios[r,c]>.55 else '#122846')
    panels.flat[-1].axis('off')
    panels.flat[-1].text(.1,.5,'Hàng   •   Nhãn thực tế\nCột      •   Dự đoán\n\nMỗi ô ghi số pixel và tỷ lệ\ntrong hàng tương ứng.',va='center',fontsize=13)
    cm.savefig(OUT/'figures/confusion.pdf')
    table('overall','Kết quả trên 815 ảnh test ở ngưỡng 0,5 (chỉ số không thứ nguyên trong $[0, 1]$).',
          ['Mô hình','Precision','Recall','F1','IoU','Accuracy'],overall)
    table('types','F1 theo từng nhóm thao tác trên tập test (thang $[0, 1]$).', ['Mô hình',*CATEGORIES],types)
    table('sizes','F1 theo tỷ lệ diện tích vùng sửa trên ảnh test (thang $[0, 1]$).',
          ['Mô hình',r'Dưới 0,5\%',r'Từ 0,5 đến dưới 1\%',r'Từ 1\% trở lên'],sizes)
    table('robustness',r'F1 theo mức chất lượng JPEG (thang $[0, 1]$) và tỷ lệ giữ hiệu năng $\mathrm{Retention}=F1_{Q75}/F1_{\text{Gốc}}$ (\%).',
          ['Mô hình','Chưa nén lại','Q90','Q80','Q75',r'Retention (\%)'],jpeg)
    table('training','Epoch được chọn, tổng số epoch đã chạy (đơn vị: epoch) và F1 tại epoch chọn (thang $[0, 1]$).',
          ['Mô hình','Chọn (ep)','Đã chạy (ep)','Train F1','Val F1','Test F1'],training)
    table('overfit','Chênh lệch F1 tại epoch chọn (thang $[0, 1]$), chi phí huấn luyện và kết luận trạng thái khớp của từng mô hình.',
          ['Mô hình',r'$\Delta_{\text{Tr--Val}}$',r'$\Delta_{\text{Val--Te}}$','Thời gian (giờ)','VRAM (MB)','Trạng thái'],
          overfit, colspec='lrrrrl', tabcolsep='4.5pt')
    (OUT/'asset_provenance.json').write_text(json.dumps(dict(checkpoints=locks,files=sources),indent=2)+'\n')


if __name__ == '__main__':
    main()
