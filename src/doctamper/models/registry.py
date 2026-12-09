"""Model adapter registry for multi-model document forgery inspection (all 5 protocol models)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Type

from .base import ForgeryModelAdapter
from .catnet.adapter import CATNetAdapter
from .dtd.adapter import DTDAdapter
from .mvss_net.adapter import MVSSNetAdapter
from .pscc_net.adapter import PSCCAdapter
from .swin_uper.adapter import SwinUPerAdapter

_ADAPTER_REGISTRY: dict[str, Type[ForgeryModelAdapter]] = {
    "catnet": CATNetAdapter,
    "dtd": DTDAdapter,
    "mvss_net": MVSSNetAdapter,
    "pscc_net": PSCCAdapter,
    "swin_uper": SwinUPerAdapter,
}

_LOADED_ADAPTER_CACHE: dict[tuple[str, str, str], ForgeryModelAdapter] = {}


def register_adapter(model_id: str, adapter_cls: Type[ForgeryModelAdapter]) -> None:
    """Register a ForgeryModelAdapter class under model_id."""
    if not issubclass(adapter_cls, ForgeryModelAdapter):
        raise TypeError(f"{adapter_cls!r} must subclass ForgeryModelAdapter")
    _ADAPTER_REGISTRY[model_id] = adapter_cls


def list_registered_models() -> list[str]:
    """Return sorted list of registered model IDs."""
    return sorted(_ADAPTER_REGISTRY.keys())


def get_adapter_class(model_id: str) -> Type[ForgeryModelAdapter]:
    """Resolve adapter class for a registered model_id."""
    if model_id not in _ADAPTER_REGISTRY:
        available = ", ".join(list_registered_models()) or "(none)"
        raise KeyError(f"Unknown model_id '{model_id}'. Registered models: {available}")
    return _ADAPTER_REGISTRY[model_id]


def get_or_load_adapter(
    model_id: str,
    checkpoint_path: str | Path,
    device: str = "cpu",
    **adapter_kwargs: Any,
) -> ForgeryModelAdapter:
    """Instantiate, load, and cache a ForgeryModelAdapter for (model_id, checkpoint_path, device)."""
    resolved_path = str(Path(checkpoint_path).resolve())
    cache_key = (model_id, resolved_path, device)
    cached = _LOADED_ADAPTER_CACHE.get(cache_key)
    if cached is not None:
        return cached

    adapter_cls = get_adapter_class(model_id)
    adapter = adapter_cls(**adapter_kwargs)
    adapter.load(resolved_path, device=device)
    _LOADED_ADAPTER_CACHE[cache_key] = adapter
    return adapter


def clear_adapter_cache() -> None:
    """Clear all cached loaded model adapters (useful for tests or memory reclamation)."""
    _LOADED_ADAPTER_CACHE.clear()
