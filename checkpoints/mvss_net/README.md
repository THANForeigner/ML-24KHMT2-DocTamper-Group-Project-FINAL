# MVSS-Net Checkpoints

Model weights stay outside Git (auto-synced from the team's shared Google Drive folder via `scripts/download_checkpoints.py`).

## Provenance

- **Architecture:** MVSS-Net (`ResNet50` + Sobel ESB + `BayarConv2d` Noise Stream + Dual Attention Head), matching `dong03/MVSS-Net` (`cc2aed77a823723015f95e4a6a3e344f3ddb7ccc`).
- **Self-contained adapter:** `src/doctamper/models/mvss_net/adapter.py` runs completely offline without cloning `external/MVSS-Net` or downloading ResNet-50 ImageNet weights.

| Run / File | Epoch | Val F1 | Val IoU | Size | SHA-256 | Google Drive ID |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| `mvss_net/best.pth` | 6 | 0.6385 | 0.4690 | 560.97 MB | `3b62699d132cd8bc3612cd174449ed870ca322546f4ba3897b31d38b7a73c26d` | `1MMiUCtObKwvArOhRKbhhLnupLV7nwjae` |
