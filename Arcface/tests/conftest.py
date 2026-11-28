import pytest
import numpy as np


@pytest.fixture(scope='session')
def rng():
    return np.random.default_rng(42)
