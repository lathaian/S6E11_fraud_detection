"""Chạy một experiment holdout với pipeline độc lập của từng thành viên."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone

from src.evaluate import evaluate
from src.split import validate_split
from src.validation import binary_target, positive_probabilities


def run_experiment(
    pipeline, X: pd.DataFrame, y: pd.Series, train_idx, val_idx, *,
    model_name: str, seed: int = 42, output_path: str | Path | None = None, notes: str = ""
) -> dict:
    """Clone rồi fit CHỈ training subset; trả metadata, không trả model đã fit.

    Người gọi phải xác minh split bằng get_or_create_split trước khi gọi hàm.
    Mọi learned preprocessing/FE phải nằm trong pipeline được truyền vào.
    seed ghi vào log là seed split; random_state model do thành viên tự cấu hình.
    """
    if not isinstance(X, pd.DataFrame) or not isinstance(y, pd.Series):
        raise ValueError("X/y phải là DataFrame/Series để chia bằng .iloc.")
    if len(X) != len(y) or not X.index.equals(y.index):
        raise ValueError("X/y phải cùng số dòng, index và thứ tự.")
    if {"id", "is_fraud"}.intersection(X.columns):
        raise ValueError("Không được đưa id hoặc is_fraud vào feature.")
    target = binary_target(y)
    train_idx, val_idx = validate_split(train_idx, val_idx, len(X))
    binary_target(target[train_idx])
    binary_target(target[val_idx])
    if not model_name.strip():
        raise ValueError("model_name không được rỗng.")
    if output_path is not None and Path(output_path).exists():
        raise FileExistsError(f"Log đã có: {output_path}. Dùng tên experiment mới.")
    estimator = clone(pipeline)
    if not callable(getattr(estimator, "predict_proba", None)):
        raise ValueError("Pipeline phải hỗ trợ fit() và predict_proba().")
    start = perf_counter()
    estimator.fit(X.iloc[train_idx], y.iloc[train_idx])
    fit_seconds = perf_counter() - start
    predictions = positive_probabilities(estimator, X.iloc[val_idx])
    score = evaluate(y.iloc[val_idx], predictions)
    digest = hashlib.sha256()
    for idx in (train_idx, val_idx):
        digest.update(np.asarray(idx, dtype="<i8").tobytes())
    report = {
        "model_name": model_name, "metric": "roc_auc", "roc_auc": score,
        "evaluation_set": "holdout", "seed": seed,
        "n_train": len(train_idx), "n_validation": len(val_idx),
        "train_fraud_fraction": float(y.iloc[train_idx].mean()),
        "validation_fraud_fraction": float(y.iloc[val_idx].mean()),
        "split_indices_sha256": digest.hexdigest(),
        "fit_seconds": fit_seconds, "elapsed_seconds": perf_counter() - start,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "parameters": estimator.get_params(deep=True), "notes": notes,
        "versions": {"numpy": np.__version__, "pandas": pd.__version__,
                     "scikit_learn": sklearn.__version__},
    }
    # Estimator/transformer trong params được biểu diễn bằng repr, không thể dùng
    # JSON này để khôi phục model; cần commit mã pipeline để tái lập experiment.
    encoded = json.dumps(report, ensure_ascii=False, indent=2, default=repr, allow_nan=False)
    report = json.loads(encoded)
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as handle:
            handle.write(encoded + "\n")
    return report
