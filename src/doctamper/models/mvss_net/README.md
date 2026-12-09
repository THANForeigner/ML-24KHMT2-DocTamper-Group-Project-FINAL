# `mvss_net` Inference Adapter

Self-contained MVSS-Net (`ResNet50` + Sobel Edge Supervision Branch + BayarConv2d Noise Stream + Dual Attention Head) behind the shared `ForgeryModelAdapter` interface.

- **Upstream reference:** `https://github.com/dong03/MVSS-Net` (`cc2aed77a823723015f95e4a6a3e344f3ddb7ccc`).
- **Offline-ready:** Does not require cloning `external/MVSS-Net`, does not require NVIDIA `apex`, and does not download ResNet-50 ImageNet weights during checkpoint loading.
- **Checkpoint compatibility:** Supports both fine-tuned `{"state_dict": ...}` checkpoints (e.g., `checkpoints/mvss_net/best.pth`) and raw official `mvssnet_casia.pt` state dicts with `strict=True`.

## Usage

```python
from doctamper.models.mvss_net.adapter import MVSSNetAdapter

adapter = MVSSNetAdapter().load("checkpoints/mvss_net/best.pth", device="cuda")
prob = adapter.predict_proba(open("document.jpg", "rb").read())  # (H, W) float32 in [0, 1]
```

## Behaviour

- Accepts JPG and PNG natively (EXIF orientation applied via `ImageOps.exif_transpose`, ImageNet normalized, `warning=None`).
- Exact `512x512` inputs execute in one pass; other sizes are symmetrically padded and evaluated with sliding window (`tile_size=512, stride=384`) averaged in probability space before thresholding.
- Empty, truncated, or corrupt image bytes raise `ValueError`.
