# Final report and demonstration

Use the IEEE Conference template supplied on Moodle. Add the actual report
sources (`main.tex`, `references.bib`, and `figures/`) when available; no substitute
template is generated here.

Required report sections:

- Abstract
- Introduction
- Related Work
- Proposed Model/Method
- Experimental Setup
- Results and Discussion/Application
- Conclusion
- References

Identify reused components and group contributions, link tables and figures to
their experiment run IDs, and state reproduction limitations accurately.
Include both the model experiments and website evidence, identifying the primary
Section 3.4 direction.

Before submission, add the final PDF and a link to the demonstration video
(maximum 30 minutes). Package the submission as `[Group-ID].zip` following the
assignment. External dataset links must remain accessible for at least two years.
Keep large videos outside Git and verify all submission links.

---

## Experimental Discussion Note: Why Swin-UPer Outperforms DTD Fine-tuned on `Generation`

### 1. Verified Quantitative Evidence (Vietnam Document Forgery V02)

All metrics below follow `docs/experiment_protocol.md` (micro-average pixel TP/FP/FN on the locked `815`-image test split, strict binary threshold `prob > 0.5`).

#### 1.1 Head-to-Head Comparison: Swin-UPer vs. DTD Fine-tuned

| Category (Test Images) | Model (`run_id`) | IoU | Precision | Recall | F1-score |
| --- | --- | ---: | ---: | ---: | ---: |
| **Generation** (275) | **Swin-UPer Fine-tuned** (`run_01_swin_uper_tuned`) | **0.7545** | 0.7842 | **0.9522** | **0.8601** |
| **Generation** (275) | DTD Fine-tuned (`run_01_dtd_cltd_weighted`) | 0.7101 | **0.7999** | 0.8634 | 0.8305 |
| **Copy-Move** (270) | Swin-UPer Fine-tuned (`run_01_swin_uper_tuned`) | 0.2587 | 0.5022 | **0.3478** | 0.4110 |
| **Copy-Move** (270) | **DTD Fine-tuned** (`run_01_dtd_cltd_weighted`) | **0.3039** | **0.8388** | 0.3227 | **0.4661** |
| **Splicing** (270) | Swin-UPer Fine-tuned (`run_01_swin_uper_tuned`) | 0.2717 | 0.3281 | **0.6127** | 0.4274 |
| **Splicing** (270) | **DTD Fine-tuned** (`run_01_dtd_cltd_weighted`) | **0.4258** | **0.8005** | 0.4763 | **0.5972** |
| **All** (815) | Swin-UPer Fine-tuned (`run_01_swin_uper_tuned`) | 0.4324 | 0.5453 | **0.6763** | 0.6038 |
| **All** (815) | **DTD Fine-tuned** (`run_01_dtd_cltd_weighted`) | **0.5192** | **0.8062** | 0.5933 | **0.6835** |

Key observation on `Generation`:
- Precision is nearly tied (`0.7842` vs. `0.7999`, delta `-0.0157`), while **Swin-UPer achieves `+0.0888` higher Recall (`95.22%` vs. `86.34%`)**, lifting F1 by `+0.0296` and IoU by `+0.0444`.

#### 1.2 Full 6-Checkpoint Context

| Model / Checkpoint | Input Modality | All F1 | All IoU | Gen F1 | CopyMove F1 | Splicing F1 | QF=75 Retention | Val F1 | Params / Size |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DTD Fine-tuned (`run_01_dtd_cltd_weighted`) | RGB + DCT | **0.6835** | **0.5192** | 0.8305 | **0.4661** | **0.5972** | 81.65% | 0.7124 | 66.93M / 257.20 MB |
| Swin-UPer Fine-tuned (`run_01_swin_uper_tuned`) | RGB | 0.6038 | 0.4324 | **0.8601** | 0.4110 | 0.4274 | 92.42% | **0.7948** | 121.16M / 462.34 MB |
| CAT-Net v2 Fine-tuned (`cat-02-c0fd4011c0e8`) | RGB + DCT | 0.5486 | 0.3780 | 0.7351 | 0.3396 | 0.4195 | 90.96% | 0.5768 | 114.26M / 437.41 MB |
| MVSS-Net Fine-tuned (`run_01_mvssnet_weighted`) | RGB + Edge/Noise | 0.5364 | 0.3665 | 0.7155 | 0.3046 | 0.4508 | **96.27%** | 0.6385 | 146.88M / 560.97 MB |
| DTD Pretrained (Zero-shot, `dtd_doctamper.pth`) | RGB + DCT | 0.3900 | 0.2422 | 0.3264 | 0.3812 | 0.4832 | N/A | N/A | 66.93M / 257.20 MB |
| PSCC-Net Fine-tuned (`run_01_pscc_finetune`) | RGB | 0.3558 | 0.2164 | 0.7011 | 0.2737 | 0.2083 | 37.39% | 0.3806 | **2.75M / 10.69 MB** |

*Note: All 5 fine-tuned models and DTD zero-shot now have verified full test CSV bundles on the locked 815-image Vietnam Document Forgery V02 test split. MVSS-Net (`run_01_mvssnet_weighted`) achieves the highest JPEG QF=75 retention (`96.27%`, dropping only `0.0200` F1).*

---

### 2. Technical Analysis: Four Reasons Behind Swin-UPer's Advantage on `Generation`

#### 2.1 Nature of `Generation` Artifacts: Strong RGB Visual Cues, Weak DCT Discrepancy
- `Generation` tampering (synthetic rendering / inpainting / generated text regions) typically spans **larger, contiguous spatial regions** whose most informative clues lie in the **RGB spatial domain**: abnormally smooth paper texture, slight font/stroke-sharpness mismatch, and subtle local illumination or color inconsistencies against the rest of the document.
- By contrast, DTD's **FPH/VPH (DCT frequency)** stream excels when tampered regions carry distinct JPEG 8×8 block alignment or quantization-table artifacts (typical of **Copy-Move** and **Splicing**). When a `Generation` sample is saved under uniform JPEG compression, DCT conflicts are weaker, causing DTD's Multi-View Iterative Decoder to remain conservative (high Precision `0.7999`, but lower Recall `0.8634`).

#### 2.2 Greater RGB Feature Capacity and Multi-Scale Context in Swin-Base + UPerNet
- **Dedicated RGB capacity:** Swin-UPer allocates all **`121.16M` parameters** (`swin_base_patch4_window7_224` + UPerNet) exclusively to RGB representation, whereas DTD's **`66.93M` parameters** are split across the RGB stream, DCT (VPH/FPH) stream, and multi-view fusion decoder.
- **UPerNet (`PPM[1,2,3,6]` + `FPN dim=512` + Stage-3 Aux FCN):**
  - The **Pyramid Pooling Module (PPM)** aggregates global page-level context across multiple scales, allowing the network to contrast a generated region directly against surrounding paper texture and document layout.
  - The **Feature Pyramid Network (FPN)** and Stage-3 auxiliary supervision fuse high-level semantics with fine boundaries, producing dense, cohesive masks with minimal interior holes — directly driving the **`95.22%` Recall** on `Generation`.

#### 2.3 Loss Function (`BCE + Dice`) and Operating-Threshold Behavior at `0.50`
- **Region-oriented objective:** Swin-UPer's winning tuning configuration (`T2_swinB_bce_dice_lr3e5`) optimizes **`BCE + Dice + 0.4 * Aux`**. Because Dice loss directly maximizes global region overlap, it strongly rewards complete coverage of large, continuous `Generation` masks.
- **Threshold calibration effect:** On the validation split, Swin-UPer's optimal pixel threshold is **`0.70`**, whereas DTD's is **`0.30`**. When evaluated uniformly at the protocol threshold **`0.50`**, Swin-UPer operates in a **higher-Recall regime**:
  - On `Generation` (where RGB signals are salient), wider coverage yields superior Recall (`0.9522`) without collapsing Precision (`0.7842`).
  - On `Copy-Move` and `Splicing` (smaller regions with weaker RGB contrast), the same behavior produces more false positives (Precision drops to `0.5022` and `0.3281`), explaining why DTD leads on those classes and on overall `All` F1 (`0.6835` vs. `0.6038`).

#### 2.4 Pretraining Prior (ImageNet vs. DocTamperV1)
- **DTD** starts from `dtd_doctamper.pth`, pretrained on synthetic English/Chinese **DocTamperV1** data heavily emphasizing JPEG/DCT tampering cues; this yields strong false-positive control (`Precision = 0.8062` overall) and superior Copy-Move/Splicing localization.
- **Swin-UPer** fine-tunes from **ImageNet** weights using differential learning rates (`backbone_lr = 3e-5`, `decoder_lr = 3e-4`) and JPEG augmentation (`QF 70–100, p = 0.5`), adapting rapidly to Vietnamese visual/texture anomalies characteristic of `Generation` (peaking at `Val F1 = 0.7948` at Epoch 14) and retaining **`92.42%` of its F1 under heavy JPEG recompression (QF=75)** because it does not rely on fragile original DCT coefficients.

---

### 3. Complementary Takeaway for the Paper

The two top-performing models exhibit **clear architectural complementarity**:
- **Swin-UPer Fine-tuned (`run_01_swin_uper_tuned`)** is strongest for **visually large generative edits** (`Generation F1 = 0.8601`, `IoU = 0.7545`) and **recompression stability** (`92.42%` F1 retention at `QF=75`).
- **DTD Fine-tuned (`run_01_dtd_cltd_weighted`)** is strongest **overall** (`All F1 = 0.6835`, `IoU = 0.5192`) due to its **RGB + DCT** dual-stream design and **CLTD** schedule, maintaining high Precision (`0.8062`) and leading on subtle frequency-domain edits (`Copy-Move F1 = 0.4661`, `Splicing F1 = 0.5972`).

### 4. Artifact Provenance Links
- Swin-UPer metrics & config: `results/vietnam/swin_uper/run_01_swin_uper_tuned/` (`model_config.json`, `thresholds.json`, `metrics/exp2_finetuned_metrics.csv`, `metrics/robustness_jpeg.csv`, `metrics/inference_benchmark.csv`)
- DTD metrics & config: `results/vietnam/dtd/run_01_dtd_cltd_weighted/` (`model_config.json`, `thresholds.json`, `metrics/exp2_finetuned_metrics.csv`, `metrics/robustness_jpeg.csv`, `metrics/inference_benchmark.csv`)
- MVSS-Net metrics & config: `results/vietnam/mvss_net/run_01_mvssnet_weighted/` (`MODEL_REPORT.md`, `model_config.json`, `metrics/exp2_finetuned_metrics.csv`, `metrics/robustness_jpeg.csv`, `metrics/inference_benchmark.csv`)
