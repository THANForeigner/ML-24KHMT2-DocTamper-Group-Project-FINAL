# `pscc_net` Inference Adapter

PSCC-Net localization (`HRNet + NLCDetection`) behind the shared `ForgeryModelAdapter` interface (image-level `DetectionHead` is not used).

## Setup

Clone the pinned upstream source once:

```bash
git clone https://github.com/proteus1991/PSCC-Net external/PSCC-Net
git -C external/PSCC-Net checkout 53e5ff77d8dc5feddda060cd085f9b765761f816
```

The adapter resolves the upstream source via `repo_dir=`, then `$PSCC_NET_DIR`, then `external/PSCC-Net`.

## Usage

```python
from doctamper.models.pscc_net.adapter import PSCCAdapter

adapter = PSCCAdapter().load("checkpoints/pscc_net/run_01_pscc_finetune/best.pth", device="cuda")
prob = adapter.predict_proba(open("page.jpg", "rb").read())  # (H, W) float32 in [0, 1]
```
