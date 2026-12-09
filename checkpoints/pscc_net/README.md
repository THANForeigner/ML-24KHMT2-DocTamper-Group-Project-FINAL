# PSCC-Net checkpoints

Official weights ship inside the upstream repo (MIT license); no separate download.

- Repo: https://github.com/proteus1991/PSCC-Net (branch `main`)
- Commit checked: `53e5ff77d8dc5feddda060cd085f9b765761f816` (2023-04-20)
- Paper: Liu et al., "PSCC-Net: Progressive Spatio-Channel Correlation Network
  for Image Manipulation Detection and Localization", IEEE TCSVT 2022.
  arXiv: https://arxiv.org/abs/2103.10596

| File (upstream path) | Component | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| `checkpoint/HRNet_checkpoint/HRNet.pth` | FENet, HRNet-W18-small-v2 backbone | 8305545 | `d3b21edc4930187a6801cc818bd7b999fb5d8078d8f2e2193572e91ea5160096` |
| `checkpoint/NLCDetection_checkpoint/NLCDetection.pth` | SegNet, localization head (SCCM, 4 sigmoid masks) | 2900709 | `11ea3461253cf059b299ad4b6b89008485f94a2d2b2da83ec28c2282a095b00b` |
| `checkpoint/DetectionHead_checkpoint/DetectionHead.pth` | ClsNet, image-level detection head | 3739969 | `a17581e8a3489a360257a266ca9b2db1b7c9b43337fbcc4aeb8d751f593f66f5` |
| `models/hrnet_w18_small_v2.pth` | ImageNet init, only used by `init_weights` when training from scratch | 16012341 | not needed for zero-shot or fine-tuning |

Pretraining data: PSCC-Net synthetic natural-image set (MS COCO splicing,
KCMI/VISION/Dresden random-mask splicing, USCISI-CMFD copy-move, RFR-Net
inpainting on COCO, COCO authentic). No document images. Upstream does not
state which epoch the shipped weights are.

## Loading notes for the adapter

- State dicts are saved from `nn.DataParallel`: keys start with `module.`.
  Strip the prefix or wrap the model before `load_state_dict`.
- Upstream hard-codes `cuda:0`; pass `map_location=device`.
- Input: RGB `float32 / 255`, no mean/std normalization, no resize in `test.py`.
- Output: `SegNet(feat)[0]` is already a sigmoid probability map, computed at
  `crop_size` (default `[256, 256]`) and bilinearly resized to the input size.
  HRNet stem has stride 1, so `crop_size` sets the mask resolution.
- `crop_size` has no learned parameters, so it can be changed without breaking
  the checkpoint. Record the chosen value in `model_config.json`.

Fine-tuned Vietnamese weights (`best.pth`, `last.pth`): add URL, SHA-256,
run ID, dataset version, source commit, epoch, and val F1 when published.
