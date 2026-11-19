import numpy as np
import pytest

from src.evaluate import evaluate


def test_auc_known_ordering_and_constant():
    assert evaluate([0, 1, 0, 1], [.1, .9, .2, .8]) == 1.
    assert evaluate([0, 1, 0, 1], [.9, .1, .8, .2]) == 0.
    assert evaluate([0, 1], [.2, .2]) == .5


@pytest.mark.parametrize("y,p", [([0, 1], [np.nan, .5]), ([0, 1], [np.inf, .5]),
                               ([0, 1], [-.1, .5]), ([0, 1], [.1, 1.1]),
                               ([0, 1], [[.1], [.2]]), ([0, 1], [.5]),
                               ([0, 0], [.1, .5]), ([1, 2], [.1, .5]),
                               ([0, np.nan], [.1, .5]), ([], []),
                               ([[0], [1]], [.1, .5]), ([0, 1], ["bad", .5])])
def test_auc_rejects_bad_inputs(y, p):
    with pytest.raises(ValueError):
        evaluate(y, p)
