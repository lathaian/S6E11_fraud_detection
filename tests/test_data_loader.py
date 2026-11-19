import numpy as np
import pandas as pd
import pytest

from src.data_loader import load_data


def test_preserves_order_values_and_types(csv_data):
    folder, train, test, _ = csv_data
    X, y, X_test, ids = load_data(folder)
    pd.testing.assert_frame_equal(X, train.drop(columns=["id", "is_fraud"]))
    pd.testing.assert_frame_equal(X_test, test.drop(columns="id"))
    pd.testing.assert_series_equal(y, train.is_fraud)
    pd.testing.assert_series_equal(ids, test.id)
    assert X_test.device.iloc[0] == "new"  # Không fit encoder ở loader.


def test_missing_file(csv_data):
    folder, *_ = csv_data
    (folder / "train.csv").unlink()
    with pytest.raises(FileNotFoundError, match="train.csv"):
        load_data(folder)


@pytest.mark.parametrize("problem", ["duplicate_id", "null_id", "target", "one_class",
                                    "missing_target", "test_target", "columns", "order",
                                    "dtype", "sample_order", "sample_schema", "overlap_id"])
def test_rejects_invalid_schema(csv_data, problem):
    folder, train, test, sample = csv_data
    if problem == "duplicate_id":
        train.loc[1, "id"] = 0
    elif problem == "null_id":
        train.loc[1, "id"] = np.nan
    elif problem == "target":
        train.loc[1, "is_fraud"] = 2
    elif problem == "one_class":
        train["is_fraud"] = 0
    elif problem == "missing_target":
        train = train.drop(columns="is_fraud")
    elif problem == "test_target":
        test["is_fraud"] = 0
    elif problem == "columns":
        test = test.rename(columns={"amount": "other"})
    elif problem == "order":
        test = test[["id", "device", "amount", "flag"]]
    elif problem == "dtype":
        test["amount"] = "invalid_string"
    elif problem == "sample_order":
        sample = sample.iloc[::-1]
    elif problem == "sample_schema":
        sample["extra"] = 0
    elif problem == "overlap_id":
        test.loc[0, "id"] = 0
        sample.loc[0, "id"] = 0
    for name, frame in (("train", train), ("test", test), ("sample_submission", sample)):
        frame.to_csv(folder / f"{name}.csv", index=False)
    with pytest.raises(ValueError):
        load_data(folder)


def test_duplicate_headers(csv_data):
    folder, *_ = csv_data
    (folder / "train.csv").write_text("id,amount,amount,is_fraud\n0,1,2,0\n1,1,2,1\n")
    with pytest.raises(ValueError, match="trùng"):
        load_data(folder)


def test_int_float_compatible_and_missing_not_imputed(csv_data):
    folder, train, test, _ = csv_data
    train.loc[0, "amount"] = np.nan
    train.to_csv(folder / "train.csv", index=False)
    test["amount"] = test.amount.astype(int)
    test.to_csv(folder / "test.csv", index=False)
    X, _, _, _ = load_data(folder)
    assert pd.isna(X.amount.iloc[0])
