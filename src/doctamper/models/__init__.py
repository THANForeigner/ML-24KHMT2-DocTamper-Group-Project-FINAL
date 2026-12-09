"""Model adapter contracts, implementations, and 5-model registry."""

from .base import ForgeryModelAdapter, validate_probability_map
from .catnet import CATNetAdapter
from .dtd import DTDAdapter
from .mvss_net import MVSSNetAdapter
from .pscc_net import PSCCAdapter
from .registry import (
    clear_adapter_cache,
    get_adapter_class,
    get_or_load_adapter,
    list_registered_models,
    register_adapter,
)
from .swin_uper import SwinUPerAdapter

__all__ = [
    "CATNetAdapter",
    "DTDAdapter",
    "ForgeryModelAdapter",
    "MVSSNetAdapter",
    "PSCCAdapter",
    "SwinUPerAdapter",
    "clear_adapter_cache",
    "get_adapter_class",
    "get_or_load_adapter",
    "list_registered_models",
    "register_adapter",
    "validate_probability_map",
]
