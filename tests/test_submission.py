import numpy as np
import pandas as pd
import pytest

from src.submission import create_submission


def test_submission_schema_order_and_values(csv_data):
    folder, _, test, _ = csv_data
    path = create_submission(test.id, [.1, .7, .2], folder / "results/out.csv",
                             folder / "sample_submission.csv")
    result = pd.read_csv(path)
    assert list(result) == ["id", "is_fraud"]
    assert result.id.tolist() == test.id.tolist()
    np.testing.assert_allclose(result.is_fraud, [.1, .7, .2])
    with pytest.raises(FileExistsError):
        create_submission(test.id, [.1, .7, .2], path, folder / "sample_submission.csv")


@pytest.mark.parametrize("ids,p", [([102, 101, 100], [.1, .2, .3]),
                                 ([100, 100, 102], [.1, .2, .3]),
                                 ([100, None, 102], [.1, .2, .3]),
                                 ([100, 101, 102], [.1, .2]),
                                 ([100, 101, 102], [.1, np.inf, .3]),
                                 ([100, 101, 102], [.1, np.nan, .3]),
                                 ([100, 101, 102], [.1, -.2, .3]),
                                 ([100, 101, 102], [.1, 1.2, .3])])
def test_submission_rejects_invalid(csv_data, ids, p):
    folder, *_ = csv_data
    with pytest.raises(ValueError):
        create_submission(ids, p, folder / "out.csv", folder / "sample_submission.csv")
    assert not (folder / "out.csv").exists()


def test_sample_file_protected(csv_data):
    folder, _, test, _ = csv_data
    sample = folder / "sample_submission.csv"
    before = sample.read_bytes()
    with pytest.raises(ValueError):
        create_submission(test.id, [.1, .2, .3], sample, sample, overwrite=True)
    assert before == sample.read_bytes()
