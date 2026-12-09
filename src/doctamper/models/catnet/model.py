"""Load the pinned official full CAT-Net v2 graph and verify strict checkpoint coverage."""

from __future__ import annotations

from collections import OrderedDict
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import warnings

import numpy as np
import torch
from torch.nn import functional as F

UPSTREAM_URL = "https://github.com/mjkwon2021/CAT-Net"
UPSTREAM_COMMIT = "5eb85900b0e72423c95a8d41bc835b86c8671f8a"


def build_model(upstream: Path):
    from yacs.config import CfgNode  # type: ignore

    warnings.filterwarnings(
        "ignore",
        message=r".*nn\.functional\.upsample.*deprecated.*",
        category=UserWarning,
    )
    path = Path(upstream) / "lib" / "models" / "network_CAT.py"
    if not path.is_file():
        raise FileNotFoundError(
            f"CAT-Net upstream source not found at {upstream}; clone {UPSTREAM_URL} "
            f"at commit {UPSTREAM_COMMIT} or set CATNET_UPSTREAM."
        )
    spec = spec_from_file_location("catnet_upstream_network", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load module spec from {path}")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    with (Path(upstream) / "experiments" / "CAT_full.yaml").open(encoding="utf-8") as stream:
        config = CfgNode.load_cfg(stream)
    return module.CAT_Net(config)


def load_weights(model, path):
    scalar = import_module("numpy.core.multiarray").scalar
    metadata_types = [
        (scalar, "numpy.core.multiarray.scalar"),
        scalar,
        np.dtype,
        type(np.dtype(np.float64)),
        type(np.dtype(np.float32)),
    ]
    try:
        with torch.serialization.safe_globals(metadata_types):
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)

    state = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    state = OrderedDict((key.removeprefix("module."), value) for key, value in state.items())
    expected = model.state_dict()
    missing = sorted(expected.keys() - state.keys())
    unexpected = sorted(state.keys() - expected.keys())
    incompatible = sorted(
        key
        for key in expected.keys() & state.keys()
        if expected[key].shape != state[key].shape
    )
    if missing or unexpected or incompatible:
        raise ValueError(
            f"CAT-Net checkpoint incompatible: missing={missing}, "
            f"unexpected={unexpected}, shape_mismatch={incompatible}"
        )
    model.load_state_dict(state, strict=True)
    return {
        "parameter_coverage": 1.0,
        "missing_keys": missing,
        "unexpected_keys": unexpected,
        "shape_mismatches": incompatible,
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }


def segmentation_logits(model, inputs, qtable):
    logits = model(inputs, qtable)
    return F.interpolate(logits.float(), size=inputs.shape[-2:], mode="bilinear", align_corners=False)
