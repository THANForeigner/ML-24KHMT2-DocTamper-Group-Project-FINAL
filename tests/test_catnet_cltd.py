import random

import pytest
from doctamper.models.catnet.cltd import draw_quality, quality_floor


def test_curriculum_quality_floor():
    assert [quality_floor(step, 100) for step in (0, 25, 50, 100, 300)] == [100, 94, 88, 75, 75]
    assert quality_floor(99, 100) == 76
    with pytest.raises(ValueError):
        quality_floor(0, 0)


def test_draws_cover_late_curriculum():
    rng = random.Random(42)
    assert draw_quality("cltd", rng, 0, 100, 1) == 100
    late = [draw_quality("cltd", rng, 100, 100, 1) for _ in range(4096)]
    assert min(late) == 75
    assert max(late) == 100
    assert draw_quality("uniform", rng, 0, 100, 0) is None
