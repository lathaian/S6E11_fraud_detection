"""Stratified K-fold CV: điểm từng fold, dự đoán OOF và dự đoán test trung bình."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold

from src.evaluate import evaluate
from src.validation import binary_target, positive_probabilities

DEFAULT_CV_DIR = Path("results/cv")


def get_folds(y, n_splits: int = 5, seed: int = 42) -> list[tuple[np.ndarray, np.ndarray]]:
    target = binary_target(y)
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(target)), target))


def run_paths(name: str, out_dir: str | Path = DEFAULT_CV_DIR) -> dict[str, Path]:
    folder = Path(out_dir)
    return {"json": folder / f"{name}.json",
            "oof": folder / f"{name}_oof.npy",
            "test": folder / f"{name}_test.npy"}


def run_cv(
    pipeline, X: pd.DataFrame, y: pd.Series, X_test: pd.DataFrame | None = None, *,
    name: str, n_splits: int = 5, seed: int = 42, out_dir: str | Path | None = DEFAULT_CV_DIR,
    overwrite: bool = False, extra: dict | None = None, verbose: bool = True,
) -> dict:
    """Fit một bản clone của pipeline trên mỗi fold; trả report kèm `oof` và `test_pred`."""
    if not isinstance(X, pd.DataFrame) or not isinstance(y, pd.Series):
        raise ValueError("X/y phải là DataFrame/Series.")
    if {"id", "is_fraud"}.intersection(X.columns):
        raise ValueError("Không được đưa id hoặc is_fraud vào feature.")
    if not name.strip():
        raise ValueError("name không được rỗng.")
    paths = run_paths(name, out_dir) if out_dir is not None else None
    if paths and not overwrite and any(p.exists() for p in paths.values()):
        raise FileExistsError(f"Run '{name}' đã có trong {out_dir}. Dùng --tag khác hoặc --overwrite.")

    oof = np.full(len(X), np.nan)
    test_pred = np.zeros(len(X_test)) if X_test is not None else None
    fold_auc, fold_seconds = [], []
    start_all = perf_counter()
    for k, (tr, va) in enumerate(get_folds(y, n_splits, seed), start=1):
        start = perf_counter()
        model = clone(pipeline)
        model.fit(X.iloc[tr], y.iloc[tr])
        oof[va] = positive_probabilities(model, X.iloc[va])
        if X_test is not None:
            test_pred += positive_probabilities(model, X_test) / n_splits
        fold_auc.append(evaluate(y.iloc[va], oof[va]))
        fold_seconds.append(perf_counter() - start)
        if verbose:
            print(f"  [{name}] fold {k}/{n_splits}: AUC={fold_auc[-1]:.5f} ({fold_seconds[-1]:.1f}s)",
                  flush=True)

    report = {
        "name": name, "metric": "roc_auc", "evaluation": f"stratified_{n_splits}fold_cv",
        "seed": seed, "n_rows": len(X),
        "fold_auc": fold_auc, "mean_auc": float(np.mean(fold_auc)),
        "std_auc": float(np.std(fold_auc)), "oof_auc": evaluate(y, oof),
        "fold_seconds": fold_seconds, "total_seconds": perf_counter() - start_all,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "versions": {"numpy": np.__version__, "pandas": pd.__version__,
                     "scikit_learn": sklearn.__version__},
        **(extra or {}),
    }
    if paths:
        paths["json"].parent.mkdir(parents=True, exist_ok=True)
        np.save(paths["oof"], oof)
        if test_pred is not None:
            np.save(paths["test"], test_pred)
        encoded = json.dumps(report, ensure_ascii=False, indent=2, default=repr, allow_nan=False)
        paths["json"].write_text(encoded + "\n", encoding="utf-8")
    if verbose:
        print(f"  [{name}] mean AUC={report['mean_auc']:.5f} ± {report['std_auc']:.5f}, "
              f"OOF AUC={report['oof_auc']:.5f}, {report['total_seconds']:.0f}s", flush=True)
    return {**report, "oof": oof, "test_pred": test_pred}


def load_run(name: str, out_dir: str | Path = DEFAULT_CV_DIR) -> dict:
    paths = run_paths(name, out_dir)
    if not paths["json"].is_file():
        raise FileNotFoundError(f"Chưa có kết quả CV '{name}' trong {out_dir}.")
    report = json.loads(paths["json"].read_text(encoding="utf-8"))
    report["oof"] = np.load(paths["oof"])
    report["test_pred"] = np.load(paths["test"]) if paths["test"].is_file() else None
    return report
