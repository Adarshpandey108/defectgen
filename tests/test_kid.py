import numpy as np
import pytest

from defectgen.eval.kid import kid, mmd2_unbiased, polynomial_kernel


def test_polynomial_kernel_shape_and_value():
    x = np.ones((3, 4))
    assert polynomial_kernel(x, x).shape == (3, 3)
    assert polynomial_kernel(x, x)[0, 0] == pytest.approx(8.0)  # (4/4 + 1)^3


def test_kid_near_zero_for_same_distribution_and_large_for_shifted():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(200, 16)), rng.normal(size=(200, 16))
    same, _ = kid(a, b, 50, 20, seed=0)
    far, _ = kid(a, b + 3, 50, 20, seed=0)
    assert abs(same) < 0.05
    assert far > 10 * max(abs(same), 1e-3)


def test_kid_is_unbiased_estimator_symmetric():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=(30, 8)), rng.normal(size=(30, 8)) + 1
    assert mmd2_unbiased(a, b) == pytest.approx(mmd2_unbiased(b, a))


def test_kid_small_samples_and_errors():
    rng = np.random.default_rng(2)
    mean, std = kid(rng.normal(size=(9, 8)), rng.normal(size=(200, 8)), 9, 10, seed=0)
    assert np.isfinite(mean) and std >= 0
    with pytest.raises(ValueError):
        kid(np.zeros((1, 8)), np.zeros((5, 8)), 5, 2, seed=0)
