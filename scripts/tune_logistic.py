"""Chạy Stratified K-Fold CV (FE ablation + tuning) và đánh giá holdout cho Logistic Regression."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from src.data_loader import load_data
from src.evaluate import evaluate
from src.experiment import run_experiment
from src.models.logistic import VALID_FEATURE_SETS, build_pipeline
from src.split import get_or_create_split, get_split, load_split
from src.validation import positive_probabilities

C_GRID: List[float] = [0.01, 0.05, 0.1, 0.3, 1.0, 3.0, 10.0]
CLASS_WEIGHT_GRID: List[str | None] = [None, "balanced"]


def _resolve_holdout_split(X: pd.DataFrame, y: pd.Series, data_dir: str, split_path: str):
    train_ids = pd.read_csv(Path(data_dir) / "train.csv", usecols=["id"])["id"]
    try:
        return get_or_create_split(X, y, train_ids, path=split_path)
    except ValueError as exc:
        if "features_sha256" not in str(exc):
            raise
        train_idx, val_idx = load_split(split_path)
        expected_train, expected_val = get_split(X, y, val_size=0.20, seed=42)
        if not (np.array_equal(train_idx, expected_train) and np.array_equal(val_idx, expected_val)):
            raise ValueError("Indices trong file split không khớp split chuẩn 80/20 seed=42.") from exc
        return train_idx, val_idx


def _indices_sha256(train_idx: np.ndarray, val_idx: np.ndarray) -> str:
    digest = hashlib.sha256()
    for arr in (train_idx, val_idx):
        digest.update(np.asarray(arr, dtype="<i8").tobytes())
    return digest.hexdigest()


def _evaluate_fe_cv(
    X_train_outer: pd.DataFrame,
    y_train_outer: pd.Series,
    folds: List[tuple[np.ndarray, np.ndarray]],
    seed: int,
) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    baseline_scores: List[float] | None = None

    for feature_set in VALID_FEATURE_SETS:
        t0 = perf_counter()
        fold_scores: List[float] = []
        oof_preds = np.zeros(len(X_train_outer), dtype=np.float64)

        for tr_pos, va_pos in folds:
            pipe = clone(
                build_pipeline(
                    c=1.0,
                    max_iter=1000,
                    random_state=seed,
                    solver="lbfgs",
                    class_weight=None,
                    feature_set=feature_set,
                )
            )
            pipe.fit(X_train_outer.iloc[tr_pos], y_train_outer.iloc[tr_pos])
            probs = positive_probabilities(pipe, X_train_outer.iloc[va_pos])
            oof_preds[va_pos] = probs
            fold_scores.append(float(evaluate(y_train_outer.iloc[va_pos], probs)))

        if baseline_scores is None:
            baseline_scores = fold_scores
            delta_vs_baseline = 0.0
            folds_improved = 0
        else:
            delta_vs_baseline = float(np.mean(fold_scores) - np.mean(baseline_scores))
            folds_improved = int(sum(s > b for s, b in zip(fold_scores, baseline_scores)))

        results.append(
            {
                "feature_set": feature_set,
                "c": 1.0,
                "class_weight": None,
                "cv_mean_roc_auc": float(np.mean(fold_scores)),
                "cv_std_roc_auc": float(np.std(fold_scores, ddof=0)),
                "oof_roc_auc": float(evaluate(y_train_outer, oof_preds)),
                "delta_vs_baseline": delta_vs_baseline,
                "folds_improved": folds_improved,
                "fold_scores": fold_scores,
                "elapsed_seconds": float(perf_counter() - t0),
            }
        )

    return results


def _evaluate_tuning_grid_cv(
    X_train_outer: pd.DataFrame,
    y_train_outer: pd.Series,
    folds: List[tuple[np.ndarray, np.ndarray]],
    best_feature_set: str,
    seed: int,
) -> List[Dict[str, Any]]:
    grid_configs = [(c, cw) for cw in CLASS_WEIGHT_GRID for c in C_GRID]
    records: Dict[tuple[float, str | None], Dict[str, Any]] = {
        cfg: {
            "fold_scores": [],
            "oof_preds": np.zeros(len(X_train_outer), dtype=np.float64),
            "elapsed_seconds": 0.0,
        }
        for cfg in grid_configs
    }

    base_pipe = build_pipeline(feature_set=best_feature_set, random_state=seed)
    for tr_pos, va_pos in folds:
        feat_prep = Pipeline(
            [
                ("features", clone(base_pipe.named_steps["features"])),
                ("preprocessor", clone(base_pipe.named_steps["preprocessor"])),
            ]
        )
        t_prep = perf_counter()
        X_tr_mat = feat_prep.fit_transform(X_train_outer.iloc[tr_pos], y_train_outer.iloc[tr_pos])
        X_va_mat = feat_prep.transform(X_train_outer.iloc[va_pos])
        prep_seconds = perf_counter() - t_prep
        y_tr = y_train_outer.iloc[tr_pos]
        y_va = y_train_outer.iloc[va_pos]

        for c, cw in grid_configs:
            t_clf = perf_counter()
            clf = LogisticRegression(
                C=c,
                max_iter=1000,
                random_state=seed,
                solver="lbfgs",
                class_weight=cw,
            )
            clf.fit(X_tr_mat, y_tr)
            probs = positive_probabilities(clf, X_va_mat)
            elapsed = perf_counter() - t_clf + (prep_seconds / len(grid_configs))

            rec = records[(c, cw)]
            rec["fold_scores"].append(float(evaluate(y_va, probs)))
            rec["oof_preds"][va_pos] = probs
            rec["elapsed_seconds"] += float(elapsed)

    results: List[Dict[str, Any]] = []
    for c, cw in grid_configs:
        rec = records[(c, cw)]
        fold_scores = rec["fold_scores"]
        results.append(
            {
                "feature_set": best_feature_set,
                "c": float(c),
                "class_weight": cw,
                "cv_mean_roc_auc": float(np.mean(fold_scores)),
                "cv_std_roc_auc": float(np.std(fold_scores, ddof=0)),
                "oof_roc_auc": float(evaluate(y_train_outer, rec["oof_preds"])),
                "fold_scores": fold_scores,
                "elapsed_seconds": float(rec["elapsed_seconds"]),
            }
        )
    return results


def _write_json(path: Path, payload: Dict[str, Any], overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Log đã có: {path}. Dùng tên mới hoặc --overwrite.")
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    mode = "w" if overwrite else "x"
    with path.open(mode, encoding="utf-8") as handle:
        handle.write(encoded + "\n")


def _print_summary(
    fe_results: List[Dict[str, Any]],
    tuning_results: List[Dict[str, Any]],
    holdout_report: Dict[str, Any],
    baseline_holdout_auc: float | None,
) -> None:
    print("\n=== STAGE 1: FE ABLATION (5-FOLD CV TRONG 80% TRAIN) ===")
    print(f"{'Feature Set':<12} {'CV Mean AUC':>12} {'CV Std':>10} {'OOF AUC':>12} {'Delta':>11} {'Folds+':>8}")
    for row in fe_results:
        print(
            f"{row['feature_set']:<12} "
            f"{row['cv_mean_roc_auc']:>12.6f} "
            f"{row['cv_std_roc_auc']:>10.6f} "
            f"{row['oof_roc_auc']:>12.6f} "
            f"{row['delta_vs_baseline']:>+11.6f} "
            f"{row['folds_improved']:>5}/5"
        )

    print("\n=== STAGE 2: TUNING HYPERPARAMETERS (5-FOLD CV TRONG 80% TRAIN) ===")
    print(f"{'C':>8} {'class_weight':<14} {'CV Mean AUC':>12} {'CV Std':>10} {'OOF AUC':>12}")
    for row in tuning_results:
        cw_label = str(row["class_weight"])
        print(
            f"{row['c']:>8g} "
            f"{cw_label:<14} "
            f"{row['cv_mean_roc_auc']:>12.6f} "
            f"{row['cv_std_roc_auc']:>10.6f} "
            f"{row['oof_roc_auc']:>12.6f}"
        )

    print("\n=== STAGE 3: HOLDOUT CHUNG (20% VAL KHÓA CỨNG) ===")
    if baseline_holdout_auc is not None:
        delta_holdout = holdout_report["roc_auc"] - baseline_holdout_auc
        print(f"Baseline Holdout ROC-AUC : {baseline_holdout_auc:.6f}")
        print(f"FE+Tuned Holdout ROC-AUC : {holdout_report['roc_auc']:.6f} ({delta_holdout:+.6f})")
    else:
        print(f"FE+Tuned Holdout ROC-AUC : {holdout_report['roc_auc']:.6f}")
    print(f"Holdout fit_seconds      : {holdout_report['fit_seconds']:.2f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="CV + Tuning Logistic Regression cho Thành viên A.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--split-path", default="splits/holdout.npz")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cv-output", default="results/A_logistic_cv_tuning_001.json")
    parser.add_argument("--holdout-output", default="results/A_logistic_fe_tuned_001.json")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    cv_out_path = Path(args.cv_output)
    holdout_out_path = Path(args.holdout_output)
    if not args.overwrite:
        for path in (cv_out_path, holdout_out_path):
            if path.exists():
                raise FileExistsError(f"Log đã có: {path}. Dùng tên mới hoặc --overwrite.")

    X, y, _, _ = load_data(args.data_dir)
    train_idx, val_idx = _resolve_holdout_split(X, y, args.data_dir, args.split_path)
    X_train_outer = X.iloc[train_idx]
    y_train_outer = y.iloc[train_idx]

    skf = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)
    folds = list(skf.split(X_train_outer, y_train_outer))

    fe_results = _evaluate_fe_cv(X_train_outer, y_train_outer, folds, args.seed)
    best_fe_row = max(fe_results, key=lambda r: r["cv_mean_roc_auc"])
    best_feature_set = best_fe_row["feature_set"]

    tuning_results = _evaluate_tuning_grid_cv(
        X_train_outer, y_train_outer, folds, best_feature_set, args.seed
    )
    best_tune_row = max(tuning_results, key=lambda r: r["cv_mean_roc_auc"])
    best_c = float(best_tune_row["c"])
    best_class_weight = best_tune_row["class_weight"]

    if args.overwrite and holdout_out_path.exists():
        holdout_out_path.unlink()

    notes = (
        f"FE+Tuned chọn từ Stratified {args.n_splits}-Fold CV trong 80% train_idx: "
        f"feature_set={best_feature_set}, C={best_c}, class_weight={best_class_weight}"
    )
    holdout_report = run_experiment(
        build_pipeline(
            c=best_c,
            max_iter=1000,
            random_state=args.seed,
            solver="lbfgs",
            class_weight=best_class_weight,
            feature_set=best_feature_set,
        ),
        X,
        y,
        train_idx,
        val_idx,
        model_name="A_logistic_fe_tuned",
        seed=args.seed,
        output_path=holdout_out_path,
        notes=notes,
    )

    baseline_path = Path("results/A_logistic_baseline_001.json")
    baseline_holdout_auc = None
    if baseline_path.is_file():
        baseline_holdout_auc = float(json.loads(baseline_path.read_text(encoding="utf-8"))["roc_auc"])

    cv_payload = {
        "model_name": "A_logistic_cv_tuning",
        "cv_strategy": f"StratifiedKFold(n_splits={args.n_splits}, shuffle=True, random_state={args.seed}) on 80% train_idx only",
        "outer_holdout_seed": args.seed,
        "outer_n_train": int(len(train_idx)),
        "outer_n_validation": int(len(val_idx)),
        "split_indices_sha256": _indices_sha256(train_idx, val_idx),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "stage1_fe_ablation": fe_results,
        "selected_feature_set": best_feature_set,
        "stage2_tuning_grid": tuning_results,
        "selected_hyperparameters": {
            "feature_set": best_feature_set,
            "c": best_c,
            "class_weight": best_class_weight,
            "solver": "lbfgs",
            "max_iter": 1000,
            "random_state": args.seed,
            "cv_mean_roc_auc": best_tune_row["cv_mean_roc_auc"],
            "oof_roc_auc": best_tune_row["oof_roc_auc"],
        },
        "stage3_holdout_comparison": {
            "baseline_holdout_roc_auc": baseline_holdout_auc,
            "tuned_holdout_roc_auc": holdout_report["roc_auc"],
            "delta_holdout_roc_auc": (
                holdout_report["roc_auc"] - baseline_holdout_auc
                if baseline_holdout_auc is not None
                else None
            ),
            "holdout_report_path": str(holdout_out_path),
        },
        "versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }
    _write_json(cv_out_path, cv_payload, overwrite=args.overwrite)
    _print_summary(fe_results, tuning_results, holdout_report, baseline_holdout_auc)


if __name__ == "__main__":
    main()
