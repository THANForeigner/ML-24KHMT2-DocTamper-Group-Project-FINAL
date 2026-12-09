"""JPEG augmentation draws keyed by optimizer progress."""

import math


def quality_floor(step, ramp_updates):
    if step < 0 or ramp_updates <= 0:
        raise ValueError("Expected nonnegative optimizer step and positive ramp length.")
    progress = min(1.0, step / ramp_updates)
    return math.ceil(100 - 25 * progress)


def draw_quality(policy, rng, step, ramp_updates, probability):
    if policy not in {"uniform", "cltd"}:
        raise ValueError(f"Unknown JPEG policy: {policy}")
    if not 0 <= probability <= 1:
        raise ValueError("JPEG probability must be in [0, 1].")
    if rng.random() >= probability:
        return None
    if policy == "uniform":
        return rng.randint(75, 100)
    lower = quality_floor(step, ramp_updates)
    return rng.randint(rng.randint(lower, 100), 100)
