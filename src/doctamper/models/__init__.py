"""Model adapter contracts, implementations, and multi-model registry."""

from .base import ForgeryModelAdapter, validate_probability_map
from .dtd import DTDAdapter
from .swin_uper import SwinUPerAdapter
from .registry import (
    clear_adapter_cache,
    get_adapter_class,
    get_or_load_adapter,
    list_registered_models,
    register_adapter,
)

__all__ = [
    "DTDAdapter",
    "ForgeryModelAdapter",
    "SwinUPerAdapter",
    "clear_adapter_cache",
    "get_adapter_class",
    "get_or_load_adapter",
    "list_registered_models",
    "register_adapter",
    "validate_probability_map",
]
