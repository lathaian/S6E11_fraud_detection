import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def csv_data(tmp_path):
    train = pd.DataFrame({"id": np.arange(100), "amount": np.arange(100) / 3,
                          "device": ["web", "phone"] * 50,
                          "flag": [True, False] * 50,
                          "is_fraud": [0] * 80 + [1] * 20})
    test = pd.DataFrame({"id": [100, 101, 102], "amount": [1., 2., 3.],
                         "device": ["new", "phone", "web"], "flag": [True, False, True]})
    sample = pd.DataFrame({"id": test.id, "is_fraud": [0., 0., 0.]})
    for name, frame in (("train", train), ("test", test), ("sample_submission", sample)):
        frame.to_csv(tmp_path / f"{name}.csv", index=False)
    return tmp_path, train, test, sample
