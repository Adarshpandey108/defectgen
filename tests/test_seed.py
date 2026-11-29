import random

import numpy as np

from defectgen.seed import seed_everything


def test_seed_makes_python_and_numpy_repeatable():
    assert seed_everything(7) == 7
    a = (random.random(), np.random.rand())
    seed_everything(7)
    b = (random.random(), np.random.rand())
    assert a == b
