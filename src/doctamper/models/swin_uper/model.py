"""Swin Transformer + UPerNet (Swin-UPer) binary tampering localization architecture.

References:
  - Liu et al., "Swin Transformer: Hierarchical Vision Transformer using Shifted Windows", ICCV 2021.
  - Xiao et al., "Unified Perceptual Parsing for Scene Understanding" (UPerNet), ECCV 2018.
  - Qu et al., "Towards Robust Tampered Text Detection in Document Image" (DocTamper), CVPR 2023.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_BACKBONE = "swin_base_patch4_window7_224"


class ConvBNReLU(nn.Sequential):
    """Standard Conv2d + BatchNorm2d + ReLU block used across UPerNet."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        padding: int = 1,
    ) -> None:
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                padding=padding,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class PyramidPoolingModule(nn.Module):
    """Pyramid Pooling Module (PPM) capturing multi-scale global document context."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        pool_scales: Sequence[int] = (1, 2, 3, 6),
    ) -> None:
        super().__init__()
        self.pool_scales = tuple(int(s) for s in pool_scales)
        self.stages = nn.ModuleList(
            [
                nn.Sequential(
                    nn.AdaptiveAvgPool2d(scale),
                    ConvBNReLU(in_channels, out_channels, kernel_size=1, padding=0),
                )
                for scale in self.pool_scales
            ]
        )
        self.bottleneck = ConvBNReLU(
            in_channels + len(self.pool_scales) * out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        target_size = x.shape[2:]
        ppm_outs = [x]
        for stage in self.stages:
            pooled = stage(x)
            ppm_outs.append(
                F.interpolate(pooled, size=target_size, mode="bilinear", align_corners=False)
            )
        return self.bottleneck(torch.cat(ppm_outs, dim=1))


class UPerHead(nn.Module):
    """UPerNet decoder: PPM on Stage 4 + top-down FPN across Stages 1-4 + multi-scale fusion."""

    def __init__(
        self,
        in_channels: Sequence[int],
        fpn_dim: int = 512,
        num_classes: int = 1,
        pool_scales: Sequence[int] = (1, 2, 3, 6),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if len(in_channels) != 4:
            raise ValueError(f"UPerHead expects 4 feature stages, got {len(in_channels)}")

        self.in_channels = list(in_channels)
        self.fpn_dim = int(fpn_dim)
        self.ppm = PyramidPoolingModule(self.in_channels[-1], self.fpn_dim, pool_scales=pool_scales)

        self.lateral_convs = nn.ModuleList(
            [
                ConvBNReLU(c, self.fpn_dim, kernel_size=1, padding=0)
                for c in self.in_channels[:-1]
            ]
        )
        self.fpn_convs = nn.ModuleList(
            [
                ConvBNReLU(self.fpn_dim, self.fpn_dim, kernel_size=3, padding=1)
                for _ in self.in_channels[:-1]
            ]
        )
        self.fpn_bottleneck = ConvBNReLU(
            len(self.in_channels) * self.fpn_dim,
            self.fpn_dim,
            kernel_size=3,
            padding=1,
        )
        self.dropout = nn.Dropout2d(p=dropout) if dropout > 0.0 else nn.Identity()
        self.cls_seg = nn.Conv2d(self.fpn_dim, num_classes, kernel_size=1)

    def forward(self, features: Sequence[torch.Tensor]) -> torch.Tensor:
        laterals = [conv(feat) for conv, feat in zip(self.lateral_convs, features[:-1])]
        laterals.append(self.ppm(features[-1]))

        # Top-down FPN fusion
        for i in range(len(laterals) - 1, 0, -1):
            prev_size = laterals[i - 1].shape[2:]
            laterals[i - 1] = laterals[i - 1] + F.interpolate(
                laterals[i], size=prev_size, mode="bilinear", align_corners=False
            )

        fpn_outs = [conv(lat) for conv, lat in zip(self.fpn_convs, laterals[:-1])]
        fpn_outs.append(laterals[-1])

        # Upsample all pyramid levels to Stage 1 resolution (H/4, W/4)
        base_size = fpn_outs[0].shape[2:]
        fused = [fpn_outs[0]] + [
            F.interpolate(out, size=base_size, mode="bilinear", align_corners=False)
            for out in fpn_outs[1:]
        ]
        x = self.fpn_bottleneck(torch.cat(fused, dim=1))
        x = self.dropout(x)
        return self.cls_seg(x)


class AuxFCNHead(nn.Module):
    """Auxiliary FCN head attached to Stage 3 for deep supervision during training."""

    def __init__(
        self,
        in_channels: int,
        mid_channels: int = 256,
        num_classes: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.conv = ConvBNReLU(in_channels, mid_channels, kernel_size=3, padding=1)
        self.dropout = nn.Dropout2d(p=dropout) if dropout > 0.0 else nn.Identity()
        self.cls_seg = nn.Conv2d(mid_channels, num_classes, kernel_size=1)

    def forward(self, feat_stage3: torch.Tensor) -> torch.Tensor:
        return self.cls_seg(self.dropout(self.conv(feat_stage3)))


class SwinUPerNet(nn.Module):
    """Swin Transformer backbone paired with UPerNet decoder for document forgery localization."""

    def __init__(
        self,
        backbone_name: str = DEFAULT_BACKBONE,
        pretrained: bool = True,
        img_size: int = 512,
        fpn_dim: int = 512,
        num_classes: int = 1,
        drop_path_rate: float = 0.3,
        dropout: float = 0.1,
        pool_scales: Sequence[int] = (1, 2, 3, 6),
        use_aux_head: bool = True,
        grad_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        import timm  # type: ignore

        self.backbone_name = str(backbone_name)
        self.img_size = int(img_size)
        self.fpn_dim = int(fpn_dim)
        self.num_classes = int(num_classes)
        self.drop_path_rate = float(drop_path_rate)
        self.dropout = float(dropout)
        self.pool_scales = tuple(int(s) for s in pool_scales)
        self.use_aux_head = bool(use_aux_head)

        self.backbone = timm.create_model(
            self.backbone_name,
            pretrained=pretrained,
            features_only=True,
            img_size=self.img_size,
            drop_path_rate=self.drop_path_rate,
        )
        if grad_checkpointing and hasattr(self.backbone, "set_grad_checkpointing"):
            self.backbone.set_grad_checkpointing(True)

        self.in_channels: List[int] = list(self.backbone.feature_info.channels())
        self.decode_head = UPerHead(
            in_channels=self.in_channels,
            fpn_dim=self.fpn_dim,
            num_classes=self.num_classes,
            pool_scales=self.pool_scales,
            dropout=self.dropout,
        )
        self.aux_head = (
            AuxFCNHead(
                in_channels=self.in_channels[2],
                mid_channels=min(256, self.fpn_dim),
                num_classes=self.num_classes,
                dropout=self.dropout,
            )
            if self.use_aux_head
            else None
        )

    def _ensure_nchw(self, feats: Sequence[torch.Tensor]) -> List[torch.Tensor]:
        """Convert timm Swin NHWC feature maps to PyTorch NCHW reliably across all timm versions.

        Checks Stage 4 (stride 32) where spatial size (16x16 at 512px) never equals channel count
        (768/1024), avoiding ambiguity on Stage 1 of Swin-Base (128x128 with 128 channels).
        """
        last = feats[-1]
        last_c = self.in_channels[-1]
        is_nhwc = (last.ndim == 4) and (last.shape[-1] == last_c) and (last.shape[1] != last_c)
        if is_nhwc:
            return [f.permute(0, 3, 1, 2).contiguous() for f in feats]
        return list(feats)

    def forward(
        self,
        x: torch.Tensor,
        return_aux: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        input_size = x.shape[2:]
        feats = self._ensure_nchw(self.backbone(x))
        main_logits = F.interpolate(
            self.decode_head(feats),
            size=input_size,
            mode="bilinear",
            align_corners=False,
        )
        if return_aux and self.aux_head is not None:
            aux_logits = F.interpolate(
                self.aux_head(feats[2]),
                size=input_size,
                mode="bilinear",
                align_corners=False,
            )
            return main_logits, aux_logits
        return main_logits

    def get_architecture_config(self) -> Dict[str, Any]:
        """Return self-describing architecture metadata saved inside checkpoints."""
        return {
            "backbone_name": self.backbone_name,
            "img_size": self.img_size,
            "fpn_dim": self.fpn_dim,
            "num_classes": self.num_classes,
            "drop_path_rate": self.drop_path_rate,
            "dropout": self.dropout,
            "pool_scales": list(self.pool_scales),
            "use_aux_head": self.use_aux_head,
            "in_channels": list(self.in_channels),
        }

    def get_param_groups(
        self,
        backbone_lr: float,
        decoder_lr: float,
        weight_decay: float = 0.01,
    ) -> List[Dict[str, Any]]:
        """Build AdamW parameter groups with differential LR and Swin no-decay rules."""
        no_decay_keywords = ("absolute_pos_embed", "relative_position_bias_table", "norm", "bias")
        groups: Dict[Tuple[str, bool], List[nn.Parameter]] = {
            ("backbone", True): [],
            ("backbone", False): [],
            ("decoder", True): [],
            ("decoder", False): [],
        }

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            part = "backbone" if name.startswith("backbone.") else "decoder"
            is_no_decay = (param.ndim <= 1) or any(k in name for k in no_decay_keywords)
            groups[(part, not is_no_decay)].append(param)

        param_groups: List[Dict[str, Any]] = []
        for (part, decay), params in groups.items():
            if not params:
                continue
            param_groups.append(
                {
                    "params": params,
                    "lr": backbone_lr if part == "backbone" else decoder_lr,
                    "weight_decay": weight_decay if decay else 0.0,
                }
            )
        return param_groups


def build_swin_uper_model(
    backbone_name: str = DEFAULT_BACKBONE,
    pretrained: bool = True,
    img_size: int = 512,
    fpn_dim: int = 512,
    num_classes: int = 1,
    drop_path_rate: float = 0.3,
    dropout: float = 0.1,
    pool_scales: Sequence[int] = (1, 2, 3, 6),
    use_aux_head: bool = True,
    grad_checkpointing: bool = False,
) -> SwinUPerNet:
    """Factory function for constructing SwinUPerNet."""
    return SwinUPerNet(
        backbone_name=backbone_name,
        pretrained=pretrained,
        img_size=img_size,
        fpn_dim=fpn_dim,
        num_classes=num_classes,
        drop_path_rate=drop_path_rate,
        dropout=dropout,
        pool_scales=pool_scales,
        use_aux_head=use_aux_head,
        grad_checkpointing=grad_checkpointing,
    )
