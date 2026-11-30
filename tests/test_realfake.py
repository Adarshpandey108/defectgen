import numpy as np
import pytest

from defectgen.eval.realfake import fit_logreg, loo_accuracy, realfake_accuracy, standardize


def test_standardize_uses_train_stats():
    tr, te = standardize(np.array([[0.0], [2.0]]), np.array([[1.0]]))
    assert tr.mean() == pytest.approx(0) and te[0, 0] == pytest.approx(0)


def test_logreg_separates_easy_data():
    x = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    w, b = fit_logreg(x, np.array([0, 0, 1, 1]))
    assert ((x @ w + b) > 0).tolist() == [False, False, True, True]


def test_obvious_fakes_are_caught_and_identical_ones_are_chance():
    rng = np.random.default_rng(0)
    real = rng.normal(size=(9, 32))
    assert loo_accuracy(real, rng.normal(size=(9, 32)) + 3) > 0.9
    acc, _ = realfake_accuracy(real, rng.normal(size=(200, 32)), repeats=10, seed=0)
    assert 0.2 < acc < 0.8


def test_realfake_balances_and_validates():
    rng = np.random.default_rng(1)
    acc, std = realfake_accuracy(rng.normal(size=(9, 8)), rng.normal(size=(4, 8)), 3, seed=0)
    assert 0 <= acc <= 1 and std >= 0
    with pytest.raises(ValueError):
        realfake_accuracy(np.zeros((1, 8)), np.zeros((5, 8)), 2, seed=0)
