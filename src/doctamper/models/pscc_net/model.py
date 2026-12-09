"""PSCC-Net localization model (HRNet + NLCDetection) built from the pinned upstream source."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn as nn

UPSTREAM_URL = "https://github.com/proteus1991/PSCC-Net"
UPSTREAM_COMMIT = "53e5ff77d8dc5feddda060cd085f9b765761f816"
OFFICIAL_CHECKPOINTS = {
    "fenet": (
        "HRNet_checkpoint/HRNet.pth",
        "d3b21edc4930187a6801cc818bd7b999fb5d8078d8f2e2193572e91ea5160096",
    ),
    "segnet": (
        "NLCDetection_checkpoint/NLCDetection.pth",
        "11ea3461253cf059b299ad4b6b89008485f94a2d2b2da83ec28c2282a095b00b",
    ),
}


class PSCCNet(nn.Module):
    """Returns four sigmoid masks at crop_size, /2, /4, /8. The image-level DetectionHead is dropped."""

    def __init__(self, fenet: nn.Module, segnet: nn.Module):
        super().__init__()
        self.fenet = fenet
        self.segnet = segnet

    def forward(self, x: torch.Tensor):
        return self.segnet(self.fenet(x))


def build_pscc_net(repo_dir: str | Path, crop_size: int = 512) -> PSCCNet:
    repo_dir = Path(repo_dir).resolve()
    if not (repo_dir / "models" / "NLCDetection.py").is_file():
        raise FileNotFoundError(
            f"PSCC-Net source not found in {repo_dir}; clone {UPSTREAM_URL} there."
        )
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
    if "int" not in np.__dict__:
        np.int = int  # type: ignore[attr-defined]

    from models.NLCDetection import NLCDetection  # type: ignore
    from models.seg_hrnet import get_seg_model  # type: ignore
    from models.seg_hrnet_config import get_hrnet_cfg  # type: ignore

    return PSCCNet(
        get_seg_model(get_hrnet_cfg()),
        NLCDetection({"crop_size": [crop_size, crop_size]}),
    )


def load_official_weights(model: PSCCNet, checkpoint_dir: str | Path) -> None:
    """Load upstream HRNet.pth + NLCDetection.pth (saved from nn.DataParallel) with strict=True."""
    for attr, (rel_path, _) in OFFICIAL_CHECKPOINTS.items():
        state = torch.load(Path(checkpoint_dir) / rel_path, map_location="cpu", weights_only=True)
        getattr(model, attr).load_state_dict(
            {k.removeprefix("module."): v for k, v in state.items()}, strict=True
        )
