# `catnet` Inference Adapter (CAT-Net v2)

Standalone dual-stream RGB + JPEG DCT/Q-table CAT-Net v2 adapter behind the shared `ForgeryModelAdapter` interface.

## Setup

Clone the pinned upstream repository (or set `$CATNET_UPSTREAM`):

```bash
git clone https://github.com/mjkwon2021/CAT-Net external/CAT-Net
git -C external/CAT-Net checkout 5eb85900b0e72423c95a8d41bc835b86c8671f8a
```

## Usage

```python
from doctamper.models.catnet.adapter import CATNetAdapter

adapter = CATNetAdapter(upstream="external/CAT-Net").load("checkpoints/catnet/CAT-02/best.pth", device="cuda")
prob, warning = adapter.predict_with_warning(open("page.png", "rb").read())
```

## Behaviour

- Accepts JPEG (RGB/grayscale) and PNG (re-encoded in memory to JPEG `QF=100`, 4:4:4 with a warning returned by `predict_with_warning`).
- Images larger or non-square are tiled in 8×8-grid-aligned 512×512 windows (stride 384) and averaged in probability space.
- `predict_proba` returns probabilities in encoded JPEG coordinates (for protocol evaluation); `predict_with_warning` applies EXIF display orientation for web UI overlays.
