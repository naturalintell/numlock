"""Parts of the MLX engine that need no model."""
import pytest

pytest.importorskip("mlx_lm")
from numlock.engines.mlx import repeating


def test_repeating():
    once = list(range(100, 130))
    assert repeating([1, 2, 3] + once + once)
    assert not repeating([1, 2, 3] + once + once[:-1])
    assert not repeating(once)
    assert not repeating([7] * 10)              # a short run is not yet a loop
