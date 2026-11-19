"""Đọc CSV nguyên trạng; không fit, encode, scale hay chọn feature."""

import csv
from pathlib import Path

import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype, is_string_dtype

from src.validation import binary_target


def read_csv_checked(path: str | Path) -> pd.DataFrame:
    """Phát hiện cả header trùng (pandas thường tự đổi tên header đó)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy {path}. Tải CSV Kaggle và đặt vào data/.")
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            columns = next(csv.reader(handle), [])
        if not columns or len(columns) != len(set(columns)):
            raise ValueError(f"{path.name}: header rỗng hoặc tên cột bị trùng.")
        frame = pd.read_csv(path)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeError) as exc:
        raise ValueError(f"Không đọc được CSV {path}: {exc}") from exc
    if frame.empty:
        raise ValueError(f"{path.name}: dữ liệu không được rỗng.")
    return frame


def validate_ids(ids: pd.Series, name: str = "id") -> None:
    if ids.empty or ids.isna().any() or ids.duplicated().any():
        raise ValueError(f"{name}: ID phải không rỗng, không thiếu và duy nhất.")


def read_sample(path: str | Path) -> pd.DataFrame:
    """Chỉ đọc schema/ID; giá trị dự đoán mẫu không dùng để dự đoán."""
    sample = read_csv_checked(path)
    if list(sample.columns) != ["id", "is_fraud"]:
        raise ValueError("sample_submission.csv phải có đúng cột theo thứ tự: id, is_fraud.")
    validate_ids(sample["id"], "sample_submission.id")
    return sample


def _dtype_family(series: pd.Series) -> str:
    if is_bool_dtype(series.dtype):
        return "boolean"
    if is_numeric_dtype(series.dtype):
        return "numeric"
    if is_string_dtype(series.dtype):
        return "categorical"
    return str(series.dtype)


def load_data(data_dir: str | Path = "data") -> tuple[
    pd.DataFrame, pd.Series, pd.DataFrame, pd.Series
]:
    """Trả về X, y, X_test, test_ids và giữ nguyên thứ tự dòng/cột CSV.

    X/X_test: DataFrame không có id/target. y/test_ids: Series.
    Feature phải cùng tên, thứ tự và họ kiểu dữ liệu (int/float tương thích).
    Không sửa thứ tự cột âm thầm; không thay missing hay giá trị gốc.
    """
    folder = Path(data_dir)
    train = read_csv_checked(folder / "train.csv")
    test = read_csv_checked(folder / "test.csv")
    sample = read_sample(folder / "sample_submission.csv")
    if not {"id", "is_fraud"}.issubset(train.columns):
        raise ValueError("train.csv phải có 'id' và 'is_fraud'.")
    if "id" not in test.columns or "is_fraud" in test.columns:
        raise ValueError("test.csv phải có 'id' và không được có 'is_fraud'.")
    validate_ids(train["id"], "train.id")
    validate_ids(test["id"], "test.id")
    if not sample["id"].reset_index(drop=True).equals(test["id"].reset_index(drop=True)):
        raise ValueError("ID/thứ tự sample_submission.csv không khớp test.csv.")
    if train["id"].isin(test["id"]).any():
        raise ValueError("ID train/test giao nhau; kiểm tra lại đúng bộ CSV Kaggle.")
    y = train["is_fraud"].copy()
    binary_target(y)
    X = train.drop(columns=["id", "is_fraud"])
    X_test = test.drop(columns="id")
    if X.shape[1] == 0 or list(X.columns) != list(X_test.columns):
        raise ValueError("Feature train/test phải cùng tên, cùng thứ tự và không rỗng.")
    mismatches = [c for c in X if _dtype_family(X[c]) != _dtype_family(X_test[c])]
    if mismatches:
        raise ValueError(f"Kiểu feature train/test không tương thích: {mismatches}.")
    return X, y, X_test, test["id"].copy()
