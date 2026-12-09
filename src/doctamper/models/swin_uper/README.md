# `swin_uper` Inference Adapter

Standalone Swin Transformer + UPerNet (`Swin-UPer`) localization package implementing the shared `ForgeryModelAdapter` contract (`load(checkpoint_path, device)` and `predict_proba(image_bytes) -> np.ndarray`).

## Architecture

- **Backbone:** Hierarchical Swin Transformer via `timm` (`features_only=True`, `img_size=512`), supporting `swin_base_patch4_window7_224` (~121M total params, DocTamper CVPR 2023 baseline), `swin_small_patch4_window7_224` (~81M), and `swin_tiny_patch4_window7_224` (~60M).
- **Decoder:** UPerNet (Xiao et al., ECCV 2018) consisting of a Pyramid Pooling Module (scales `1, 2, 3, 6`) on Stage 4, a top-down Feature Pyramid Network across Stages 1–4, multi-scale fusion at stride 4, and a binary 1-channel segmentation logit head (`sigmoid`).
- **Auxiliary Head:** Optional Stage 3 FCN deep supervision head used during training (`aux_weight = 0.4`), bypassed at inference.
- **No external repo or mmcv build required:** Uses pure PyTorch + `timm`, compatible with Kaggle GPU environments and `app/backend/requirements-ml.txt`.

## Usage

```python
from doctamper.models.swin_uper.adapter import SwinUPerAdapter

adapter = SwinUPerAdapter().load("checkpoints/swin_uper/best.pth", device="cuda")
prob = adapter.predict_proba(open("document.jpg", "rb").read())  # (H, W) float32 in [0, 1]
```

Or via the shared model registry:

```python
from doctamper.models.registry import get_or_load_adapter

adapter = get_or_load_adapter("swin_uper", "checkpoints/swin_uper/best.pth", device="cuda")
```

## Input & Tiling Behaviour

- Accepts JPG and PNG natively (RGB-only; no JPEG DCT extraction or re-encoding warning).
- Applies EXIF orientation via `PIL.ImageOps.exif_transpose`.
- Normalizes RGB with ImageNet statistics (`mean=(0.485, 0.456, 0.406)`, `std=(0.229, 0.224, 0.225)`).
- Exact `512x512` inputs execute in a single forward pass.
- Non-square or larger/smaller inputs are symmetrically padded to at least `512x512`, evaluated with sliding window (`tile_size=512, stride=384`), averaged in probability space before thresholding, and cropped back to the exact original `(H, W)` shape.
- Empty, truncated, or undecodable inputs raise `ValueError`.

## Tests

```bash
PYTHONPATH=src pytest tests/test_swin_uper_adapter.py -v
```
