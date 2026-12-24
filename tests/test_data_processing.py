"""The pure functions of core.DataProcessing."""
import numpy as np
import pytest

from core import DataProcessing as processing


@pytest.mark.parametrize("p, stars", [(0.051, "n.s."), (0.05, "*"), (0.011, "*"), (0.01, "**"),
                                      (0.005, "***"), (0.0, "***")])
def test_significance_limits_are_inclusive(p, stars):
    assert processing.convert_p_values(p) == stars


def test_pairs_are_unique_and_never_of_one_group():
    assert processing.get_unique_pairs(["a", "b"], ["b", "a", "c"]) == [
        ("a", "b"), ("a", "c"), ("b", "c")]


def test_little_gauss():
    assert processing.create_lg_lut(5) == [sum(range(n + 1)) for n in range(6)]


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float64])
def test_white_balance_leaves_its_input_alone(dtype):
    image = (np.random.default_rng(1).random((32, 32)) * 200).astype(dtype)
    before = image.copy()
    balanced = processing.automatic_whitebalance(image)
    assert np.array_equal(image, before) and balanced.shape == image.shape
