"""Xuất CSV Kaggle, không upload và không lấy dự đoán từ file mẫu."""

from pathlib import Path

import pandas as pd

from src.data_loader import read_sample, validate_ids
from src.validation import probabilities


def create_submission(
    test_ids,
    y_prob,
    output_path: str | Path = "results/submission.csv",
    sample_path: str | Path = "data/sample_submission.csv",
    *,
    overwrite: bool = False,
) -> Path:
    """Giữ đúng thứ tự ID file mẫu; từ chối ghi đè trừ khi yêu cầu rõ ràng."""
    ids = pd.Series(test_ids).reset_index(drop=True)
    validate_ids(ids, "test_ids")
    scores = probabilities(y_prob, len(ids))
    sample = read_sample(sample_path)
    if not ids.equals(sample["id"].reset_index(drop=True)):
        raise ValueError("test_ids phải khớp chính xác ID và thứ tự sample_submission.csv.")
    path = Path(output_path)
    if path.resolve() == Path(sample_path).resolve():
        raise ValueError("Không được ghi đè file sample_submission.csv gốc.")
    if path.suffix.lower() != ".csv":
        raise ValueError("Đường dẫn submission phải có đuôi .csv.")
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": ids, "is_fraud": scores}).to_csv(
        path, index=False, mode="w" if overwrite else "x"
    )
    return path
