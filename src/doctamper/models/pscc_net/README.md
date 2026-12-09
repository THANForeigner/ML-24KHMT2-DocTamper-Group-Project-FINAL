# `pscc_net` inference

PSCC-Net localization (HRNet + NLCDetection) behind the shared `ForgeryModelAdapter` interface.
The image-level `DetectionHead` is not used.

## Setup

The upstream source is not vendored in this repository.
Clone it once (the official weights ship inside it) and install `yacs` plus the usual `torch`, `numpy`, `opencv-python`:

```bash
git clone https://github.com/proteus1991/PSCC-Net external/PSCC-Net
git -C external/PSCC-Net checkout 53e5ff77d8dc5feddda060cd085f9b765761f816
```

The adapter looks for the source in `repo_dir=`, then `$PSCC_NET_DIR`, then `external/PSCC-Net`.

## Usage

```python
from doctamper.models.pscc_net.adapter import PSCCAdapter

adapter = PSCCAdapter().load("checkpoints/pscc_net/best.pth", device="cuda")
prob = adapter.predict_proba(open("page.jpg", "rb").read())  # (H, W) float32 in [0, 1]
```

`load()` accepts either form:

- upstream's `checkpoint/` directory (official weights, `crop_size` taken from the constructor, default 512);
- a fine-tuned `best.pth` file (`{"model": state_dict, "crop_size": int}`; the stored `crop_size` wins).

## Behaviour

- Input is RGB `float32 / 255` without mean/std normalization.
- JPG and PNG are accepted and EXIF orientation is applied.
- Images that are not 512x512 are padded as needed and processed as 512 tiles with stride 384; probabilities are averaged.
- Empty or undecodable bytes raise `ValueError`.
- There is no maximum image size; an application should enforce its own upload limit.
- Non-local attention is memory hungry: with `crop_size=512` expect several GB of memory per image.

## Tests

```bash
PYTHONPATH=src python -m pytest tests/test_pscc_adapter.py
```

The test that loads real weights is skipped when the upstream source is absent.
