#!/usr/bin/env python3
"""Validate all five finished runs, then build a separate report from NEW results only."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODELS = {'dtd':'DTD','swin_uper':'Swin-UPer','catnet':'CAT-Net','mvss_net':'MVSS-Net','pscc_net':'PSCC-Net'}


def tex_escape(s):
    return str(s).replace('_',r'\_').replace('%',r'\%').replace('&',r'\&')


def table(caption, headers, rows):
    return '\n'.join([r'\begin{table}[htbp]\centering\small',r'\caption{'+caption+'}',
                      r'\resizebox{\textwidth}{!}{\begin{tabular}{l'+'r'*(len(headers)-1)+'}',r'\toprule',
                      ' & '.join(tex_escape(v) for v in headers)+r'\\\midrule',
                      *[' & '.join(tex_escape(v) for v in row)+r'\\' for row in rows],
                      r'\bottomrule\end{tabular}}\end{table}'])


def figure(name, caption, width='.95'):
    return r'\begin{figure}[htbp]\centering\includegraphics[width='+width+r'\textwidth]{figures/'+name+r'}\caption{'+caption+r'}\end{figure}'


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-id',required=True);p.add_argument('--run-map');args=p.parse_args()
    run_map=json.loads(Path(args.run_map).read_text()) if args.run_map else {m:args.run_id for m in MODELS}
    out=ROOT/'report/retraining';(out/'figures').mkdir(parents=True,exist_ok=True)
    allrows=[];history={};configs={};environments={};per_sample={};rob=[];provenance=[]
    for key,label in MODELS.items():
        actual_run=run_map[key]
        base=ROOT/'results/vietnam'/key/actual_run
        status=json.loads((base/'status.json').read_text())
        if status['state']!='completed' or status['smoke']:
            raise ValueError(f'{key} not a completed full run')
        cfg=json.loads((base/'model_config.json').read_text());configs[key]=cfg
        environments[key]=json.loads((base/'environment.json').read_text())
        lock=json.loads((base/'metrics/test_lock.json').read_text())
        checkpoint=ROOT/'checkpoints'/key/actual_run/'best.pth'
        with checkpoint.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
        assert digest==lock['checkpoint_sha256']
        def read(name):
            path=base/'metrics'/name
            provenance.append({'path':str(path.relative_to(ROOT)), 'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
            return pd.read_csv(path)
        hist=read('train_history.csv');history[key]=hist
        assert hist.epoch.tolist()==list(range(1,len(hist)+1))
        assert np.isfinite(hist[['train_loss','val_loss','train_f1','val_f1','train_accuracy','val_accuracy']]).all().all()
        assert ((hist.train_tp+hist.train_fp+hist.train_fn+hist.train_tn)==2973*512*512).all()
        assert ((hist.val_tp+hist.val_fp+hist.val_fn+hist.val_tn)==819*512*512).all()
        per=read('test_per_sample_iou.csv');per_sample[key]=per
        assert len(per)==815 and per.sample_key.nunique()==815
        assert ((per.tp+per.fp+per.fn+per.tn)==512*512).all()
        result=read('exp2_finetuned_metrics.csv')
        for _,r in result.iterrows():
            subset=per if r.Category=='All' else per[per.tamper_type==r.Category]
            tp,fp,fn=subset[['tp','fp','fn']].sum()
            assert np.isclose(r['F1-score'],2*tp/(2*tp+fp+fn))
            allrows.append({'model':label,'model_id':key,'run_id':actual_run,**r.to_dict()})
        robustness=read('robustness_jpeg.csv');rob.append((label,robustness))
        fig,ax=plt.subplots(1,2,figsize=(10,3.4),layout='constrained')
        for split in ['train','val']:
            ax[0].plot(hist.epoch,hist[split+'_loss'],label=split)
            ax[1].plot(hist.epoch,hist[split+'_f1'],label=split)
        for a,metric in zip(ax,['Loss','Pixel micro-F1']):
            a.set(xlabel='Epoch',ylabel=metric,title=label);a.legend();a.grid(alpha=.2)
        fig.savefig(out/'figures'/f'{key}_learning.png',dpi=200);plt.close(fig)
    results=pd.DataFrame(allrows);results.to_csv(out/'overall_and_category_metrics.csv',index=False)
    overall=results[results.Category=='All'].sort_values('F1-score',ascending=False)
    best=overall.iloc[0]
    for file in ['fit_hcmus.sty','metadata.tex','references.bib']:
        shutil.copyfile(ROOT/'report'/file,out/file)
    shutil.copyfile(ROOT/'report/figures/hcmus_logo.png',out/'figures/hcmus_logo.png')
    shutil.copyfile(ROOT/'report/sections/03_models.tex',out/'models.tex')
    # The architecture chapter contains no historical test/training scores.
    tex=[r'''\documentclass[12pt,a4paper]{article}
\usepackage{lmodern,scrextend}\changefontsizes{13pt}
\usepackage{fit_hcmus}\usepackage{float,placeins,xurl}
\usetikzlibrary{arrows.meta,positioning,fit}
\setlength{\emergencystretch}{3em}
\hypersetup{hypertexnames=false}
\input{metadata}
\newcommand{\code}[1]{\texttt{\detokenize{#1}}}
\begin{document}\makecoverpage
\pagestyle{plain}\pagenumbering{roman}\tableofcontents\listoffigures\listoftables\clearpage
\pagestyle{fancy}\pagenumbering{arabic}
\section*{Tóm tắt}\addcontentsline{toc}{section}{Tóm tắt}
''',f'Báo cáo trình bày năm lần huấn luyện mới trên Vietnam Document Forgery V02, run \\code{{{args.run_id}}}. '
         f'Mỗi epoch đều đo loss và F1 trên toàn bộ Train và Validation ở chế độ eval. '
         f'Trong năm run, {best.model} đạt test pixel micro-F1 cao nhất {best["F1-score"]:.4f}, IoU {best.IoU:.4f}. '
         'Các số liệu dưới đây được đọc từ run mới; không ghép đường cong mới với test score lịch sử.',
         r'''\section{Giới thiệu bài toán và nghiên cứu liên quan}
Dự án định vị vùng bị chỉnh sửa trong ảnh tài liệu tiếng Việt. Đầu vào là ảnh RGB, bổ sung DCT và bảng lượng tử hóa JPEG với DTD/CAT-Net; đầu ra là bản đồ xác suất giả mạo từng pixel. Ba kiểu sửa Generation, CopyMove và Splicing chỉ dùng phân tích lỗi; mô hình dự đoán nhị phân vùng sạch/vùng sửa.
Nhóm kế thừa kiến trúc và pretrained gốc của DTD\cite{qu2023}, CAT-Net\cite{kwon2021}, PSCC-Net\cite{liu2022pscc}, MVSS-Net\cite{chen2021mvss}, Swin Transformer\cite{liu2021swin} và UPerNet\cite{xiao2018}. Đóng góp triển khai gồm audit dữ liệu, fine-tuning tiếng Việt, chuẩn hóa metric, logging đầy đủ và adapter/web kiểm tra tài liệu. Không coi kiến trúc gốc là phát minh của nhóm.
\section{Dữ liệu và tiền xử lý}
Vietnam Document Forgery V02\cite{vietnamv02} gồm 4.607 triplet ảnh gốc, ảnh giả và mask ROI hình chữ nhật, kích thước $512\times512$. Giữ split công bố 2.973/819/815 (64,53/17,78/17,69\%) để đối chiếu các mô hình trên cùng mẫu. Train có 1.227 Generation, 1.167 CopyMove và 579 Splicing; val có 282/269/268; test có 275/270/270. Tỷ lệ có sẵn được giữ nguyên, không chia lại sau khi xem test. Kiểm tra đủ 9.214 file tampered/mask và hash khớp manifest. Metadata donor chưa đầy đủ nên chưa loại trừ mọi hình thức rò rỉ theo nguồn; hai ảnh trùng hash nội bộ test được ghi nhận trong audit lịch sử.
Không dùng originals để train/validation. Nhị phân hóa mask bằng giá trị lớn hơn 127. DTD/Swin/MVSS chuẩn hóa ImageNet; PSCC RGB/255; CAT chuẩn hóa RGB về $[-1,1]$. DTD/CAT lấy RGB, DCT kênh Y chặn độ lớn 20 và Q-table từ cùng JPEG. Sau tái nén phải trích lại đồng bộ. Hình học ảnh và mask thay đổi cùng nhau; không biến đổi DCT bins như một ảnh RGB.
\input{models}
\section{Cấu hình huấn luyện}
Tất cả run khởi tạo từ pretrained gốc, seed 42, weighted sampling theo kiểu giả mạo và tối đa 30 epoch. Không khởi tạo từ checkpoint đã fine-tune trên Vietnam V02. Chọn best theo val micro-F1 ở ngưỡng $p>0{,}5$; patience 6 với CAT và 7 với các mô hình còn lại. Thiết bị và batch vật lý được ghi theo môi trường thực tế từng run; dùng tích lũy gradient để giữ batch hiệu dụng. Train bỏ batch cuối chưa đủ batch vật lý; đánh giá Train vẫn bao gồm đủ 2.973 ảnh duy nhất.
Các cấu hình cuối được chọn theo thí nghiệm validation lịch sử, không tìm siêu tham số bằng test. Đây là lần chạy lại các cấu hình đã chọn, không phải grid search mới. BCE/CE cung cấp giám sát pixel, Dice/Lovász tăng chú trọng chồng lấp vùng foreground thưa\cite{berman2018}.
''']
    rows=[]
    for key,label in MODELS.items():
        c=configs[key]['training']
        rows.append([label,c['physical_batch'],c['effective_batch'],c['lr'],c['objective'],c['optimizer']])
    tex.append(table('Batch vật lý/hiệu dụng, LR ban đầu, loss và optimizer của run mới.',['Mô hình','Vật lý','Hiệu dụng','LR','Loss','Optimizer'],rows))
    tex.append('GPU chạy DTD: '+tex_escape(environments['dtd']['gpu'])+'; GPU các mô hình khác ghi ở bảng provenance. Python của DTD '+environments['dtd']['python']+', PyTorch '+environments['dtd']['torch']+'.')
    tex.append(r'''DTD/CAT/MVSS dùng weight decay $10^{-4}$; Swin dùng 0,01 và LR decoder $3\cdot10^{-4}$. PSCC dùng Adam, StepLR giảm một nửa mỗi 5 epoch. Các mô hình còn lại dùng AdamW với cosine; Swin warmup 2 epoch, CAT 1,5 epoch trong runner local. CAT cố định thống kê BatchNorm; Swin dùng gradient checkpointing, drop-path 0,3. Gradient clipping norm 1,0. Forward dùng AMP FP16 và loss FP32, riêng PSCC dùng FP32 cả forward/backward do lỗi số học khi thử FP16.
DTD tăng cường JPEG CLTD với xác suất 0,5, cập nhật qmin đồng bộ mỗi epoch theo số bước optimizer ($T=350$, sàn 75). CAT dùng JPEG đều 75--100; Swin dùng JPEG 70--100, xoay/lật và sáng/tương phản nhẹ; MVSS dùng JPEG 75--100 và lật; PSCC dùng tám phép xoay/lật. Đây là cấu hình local được ghi rõ, không giả định giống hệt môi trường T4 của run cũ.
Sau mỗi epoch, chuyển model sang eval và đo toàn bộ Train không augmentation/sampling, rồi Validation; hai tập dùng cùng loss và chế độ suy luận. Optimization loss trong train mode lưu riêng, không thay thế train eval loss.
\section{Kết quả thực nghiệm}
\subsection{Learning curves và chọn checkpoint}''')
    summary=[]
    for key,label in MODELS.items():
        h=history[key];i=int(h.val_f1.idxmax());r=h.loc[i]
        summary.append([label,int(r.epoch),len(h),f'{r.train_f1:.4f}',f'{r.val_f1:.4f}',f'{h.epoch_duration_sec.sum()/3600:.2f}'])
        tex.append(figure(f'{key}_learning.png',f'Loss và F1 của {label} trên toàn bộ Train/Validation sau từng epoch. Run \\code{{{args.run_id}}}; cùng chế độ eval, không augmentation.'))
        final=h.iloc[-1]
        tex.append(f'{label}: train loss từ {h.iloc[0].train_loss:.4f} đến {final.train_loss:.4f}, val loss từ {h.iloc[0].val_loss:.4f} đến {final.val_loss:.4f}. '
                   f'Val F1 tốt nhất {r.val_f1:.4f} ở epoch {int(r.epoch)}, cuối run {final.val_f1:.4f}. '
                   'Đánh giá hội tụ dựa đồng thời vào loss và F1; không so trị số loss giữa các kiến trúc dùng hàm mục tiêu khác nhau.')
    tex.append(table('Epoch tốt nhất, số epoch thực chạy và thời gian gồm train/eval (giờ).',['Mô hình','Best','Đã chạy','Train F1','Val F1','Giờ'],summary))
    tex.append(r'\FloatBarrier\subsection{Kết quả test và confusion matrix}')
    tex.append(r'Các chỉ số là micro-average pixel: $P=TP/(TP+FP)$, $R=TP/(TP+FN)$, $F1=2TP/(2TP+FP+FN)$ và $IoU=TP/(TP+FP+FN)$. Accuracy pixel là $(TP+TN)/N$; do nền chiếm đa số, Accuracy cao chưa đồng nghĩa định vị tốt. Test chỉ chạy sau khi khóa checkpoint, manifest và ngưỡng 0,5.')
    tex.append(table('Test 815 ảnh, chỉ số pixel theo tỷ lệ 0--1.',['Mô hình','IoU','Precision','Recall','F1','Accuracy'],[[r.model]+[f'{r[c]:.4f}' for c in ['IoU','Precision','Recall','F1-score','Accuracy']] for _,r in overall.iterrows()]))
    fig,ax=plt.subplots(figsize=(8,3.5),layout='constrained');x=np.arange(5);ax.bar(x-.18,overall['F1-score'],.36,label='F1');ax.bar(x+.18,overall.IoU,.36,label='IoU');ax.set(xticks=x,xticklabels=overall.model,ylim=(0,1));ax.legend();fig.savefig(out/'figures/comparison.png',dpi=200);plt.close(fig)
    tex.append(figure('comparison.png','So sánh micro-F1 và IoU của năm run mới trên cùng tập test.'))
    type_rows=[];count_rows=[];error_rows=[]
    for key,label in MODELS.items():
        r=results[results.model_id==key].set_index('Category');type_rows.append([label]+[f'{r.loc[t,"F1-score"]:.4f}' for t in ['Generation','CopyMove','Splicing']])
        per=per_sample[key];c=per[['tn','fp','fn','tp']].sum();count_rows.append([label]+[f'{int(v):,}' for v in c])
        for typ in ['Generation','CopyMove','Splicing']:
            case=per[per.tamper_type==typ].sort_values(['iou','sample_key']).iloc[0]
            error_rows.append([label,typ,case.sample_key.split('/')[-1],f'{case.iou:.4f}',f'{100*(case.tp+case.fn)/512**2:.2f}',f'{100*(case.tp+case.fp)/512**2:.2f}'])
    tex.append(table('F1 theo kiểu sửa (Generation/CopyMove/Splicing có 275/270/270 ảnh).',['Mô hình','Generation','CopyMove','Splicing'],type_rows))
    tex.append(table('Ma trận nhầm lẫn nhị phân theo pixel, tổng 213.647.360 pixel/mô hình.',['Mô hình','TN','FP','FN','TP'],count_rows))
    for key,label in MODELS.items():
        per=per_sample[key]
        tn,fp,fn,tp=map(int,per[['tn','fp','fn','tp']].sum())
        cm=np.array([[tn,fp],[fn,tp]],dtype=np.int64)
        normalized=cm/cm.sum(axis=1,keepdims=True)
        fig,ax=plt.subplots(figsize=(4.5,3.7),layout='constrained')
        ax.imshow(normalized,vmin=0,vmax=1,cmap='Blues')
        for i in range(2):
            for j in range(2):
                ax.text(j,i,f'{cm[i,j]:,}',ha='center',va='center',fontsize=11,color='white' if normalized[i,j]>.5 else 'black')
        ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['Clean pixel','Tampered pixel'],yticklabels=['Clean pixel','Tampered pixel'],xlabel='Predicted',ylabel='Actual',title=label)
        fig.savefig(out/'figures'/f'{key}_confusion.png',dpi=200);plt.close(fig)
        tex.append(figure(f'{key}_confusion.png',f'Ma trận nhầm lẫn pixel của {label}: hàng là nhãn thật, cột là dự đoán. Chữ là số pixel tuyệt đối; màu chuẩn hóa theo hàng.','.65'))

    tex.append(r'\subsection{Độ bền tái nén JPEG}')
    tex.append(table('F1 sau tái nén độc lập từ byte tampered gốc, cùng OpenCV encoder và ngưỡng.',['Mô hình','Original','Q90','Q80','Q75'],[[label]+[f'{v:.4f}' for v in r['F1-score']] for label,r in rob]))
    fig,ax=plt.subplots(figsize=(8,3.5),layout='constrained')
    for label,r in rob:ax.plot(range(4),r['F1-score'],'o-',label=label)
    ax.set(xticks=range(4),xticklabels=['Original','Q90','Q80','Q75'],ylabel='Pixel micro-F1',ylim=(0,1));ax.legend(ncols=3,fontsize=8);fig.savefig(out/'figures/robustness.png',dpi=200);plt.close(fig)
    tex.append(figure('robustness.png','Độ bền JPEG của các checkpoint mới; Original là ảnh giả mạo chưa tái nén thêm, không phải originals sạch.'))
    tex.append(r'''\FloatBarrier\section{Thảo luận và phân tích lỗi}
Nếu train loss tiếp tục giảm trong khi val loss tăng hoặc val F1 giảm, đó là dấu hiệu quá khớp sau đỉnh. Cần đọc đồng thời khoảng cách Train--Val và kết quả test; khoảng cách nhỏ nhưng cả hai điểm thấp chưa chứng minh mô hình tốt. Augmentation, weight decay, drop-path, early stopping và chọn best validation là những biện pháp đã dùng, nhưng chưa có đối chứng từng yếu tố để gán mức cải thiện cho riêng một kỹ thuật.
''')
    for key,label in MODELS.items():
        h=history[key];r=h.loc[h.val_f1.idxmax()];t=overall[overall.model_id==key].iloc[0]
        tex.append(f'{label} tại checkpoint chọn: Train F1 {r.train_f1:.4f}, Val F1 {r.val_f1:.4f}, Test F1 {t["F1-score"]:.4f}; '
                   f'chênh Train--Val {r.train_f1-r.val_f1:.4f}, Val--Test {r.val_f1-t["F1-score"]:.4f}.')
    tex.append(table('Ca lỗi IoU thấp nhất mỗi mô hình/loại, chọn sau đánh giá; diện tích GT/Pred theo phần trăm ảnh.',['Mô hình','Loại','ID','IoU','GT (%)','Pred (%)'],error_rows))
    tex.append(r'''Bảng lỗi phân biệt bỏ sót (Pred gần 0 nhưng GT khác 0), phân đoạn thiếu và sai vị trí (có Pred nhưng IoU gần 0). CopyMove có thể khó do cùng nguồn phông/nhiễu/nén; ROI nhỏ có thể mất chi tiết sau nội suy hoặc nén. Đây là giả thuyết về dạng lỗi cần kiểm chứng thêm, không kết luận nguyên nhân chỉ từ bảng metric. Các ca cực trị không đại diện chất lượng trung bình.
Nguồn pretraining, kiến trúc, loss và độ phân giải mask khác nhau nên bảng xếp hạng phản ánh pipeline tổng thể, chưa cô lập hiệu ứng kiến trúc. Mỗi cấu hình chỉ có seed 42, chưa có khoảng tin cậy; không khẳng định chênh lệch nhỏ có ý nghĩa thống kê. ROI chữ nhật cũng không đo độ khớp từng nét chữ. Chưa chạy benchmark tốc độ chung hoặc phân loại cấp ảnh cho run mới; không chép các chỉ số này từ run lịch sử.
Ứng dụng React/Vite--FastAPI dùng registry adapter để nhận JPG/PNG và trả probability/mask/overlay; ảnh lớn ghép tile 512/stride 384. Mô hình cần DCT tái mã hóa PNG và cảnh báo. Thiếu checkpoint/dependency trả HTTP 503. Việc hoàn tất training chưa thay thế nghiệm thu end-to-end trên web; cần cấu hình trỏ đến checkpoint run mới và thử lại.
\FloatBarrier\section{Kết luận}
''')
    tex.append(f'Trong các run mới, {best.model} đạt Test F1 {best["F1-score"]:.4f} và IoU {best.IoU:.4f}. '
               'Báo cáo đã có loss và F1 trên cả Train/Validation theo từng epoch cho đủ năm mô hình, confusion counts và kết quả test/robustness được đối soát. '
               'Các bước tiếp theo là đánh giá ngoài miền, nhiều seed và nghiệm thu ứng dụng với checkpoint mới.')
    tex.append(r'\bibliographystyle{plain}\bibliography{references}\clearpage\appendix\section{Tái lập và nguồn số liệu}')
    tex.append(table('Run và GPU thực tế từng mô hình.',['Mô hình','Run ID','GPU'],[[MODELS[m],run_map[m],environments[m]['gpu']] for m in MODELS]))
    tex.append('Nhãn báo cáo tổng hợp: \\code{'+args.run_id+'}. Số liệu từng mô hình tại \\path{results/vietnam/<model>/'+args.run_id+'/metrics/}; trọng số tại \\path{checkpoints/<model>/'+args.run_id+'/}. '
               'Hash nguồn bảng được lưu trong \\path{report/retraining/artifact_provenance.json}. '
               'Mỗi test lock ghi SHA-256 checkpoint và manifest trước khi mở test. '
               'Báo cáo này được sinh sau khi cả năm status là completed và kiểm tra đầy đủ 2.973/819/815 mẫu theo confusion counts. '
               'Template FIT-HCMUS lấy từ \\url{https://github.com/lenbui/report-template}.')
    tex.append(r'\end{document}')
    (out/'main.tex').write_text('\n\n'.join(tex)+'\n')
    (out/'artifact_provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    subprocess.run(['latexmk','-xelatex','-interaction=nonstopmode','-halt-on-error','main.tex'],cwd=out,check=True)
    print('REPORT COMPLETED',out/'main.pdf')


if __name__=='__main__':main()
