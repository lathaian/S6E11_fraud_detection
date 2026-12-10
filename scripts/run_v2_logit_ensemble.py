"""Tái lập pipeline tổ hợp v2 (Spline-GAM Logistic + Cây nông + Logit Ensemble, LB 0.94904).

Chạy đầy đủ 5-Fold CV từ đầu và xuất file CSV nộp Kaggle:
    python -m scripts.run_v2_logit_ensemble --submit

Tái sử dụng các run đã lưu trong results/cv để chỉ chạy lại bước ensemble:
    python -m scripts.run_v2_logit_ensemble --reuse-cv --submit --overwrite

Chạy thử nhanh luồng end-to-end trên 2% dữ liệu:
    python -m scripts.run_v2_logit_ensemble --sample-frac 0.02 --folds 2 --cv-dir results/cv_smoke --overwrite
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, TargetEncoder
from xgboost import XGBClassifier

from src.cv import DEFAULT_CV_DIR, load_run, run_cv
from src.data_loader import load_data
from src.ensemble import evaluate_blends
from src.evaluate import evaluate
from src.features import add_features
from src.models.logistic_v2 import (
    BOOL_FEATURES,
    CATEGORICAL_FEATURES,
    FE_KEEP_COLUMNS,
    FREQ_COLUMNS,
    NUMERIC_FEATURES,
    PAIR_COLUMNS,
    PAIR_SPECS,
    LogFrequencyEncoder,
    _probs_to_logit,
)
from src.registry import get_model
from src.submission import create_submission

# Cố ý không đưa velocity_score và merchant_risk_score vào TargetEncoder cho cây
# để cây giữ nguyên độ phân giải liên tục trên 2 biến đơn điệu mạnh nhất.
TREE_TE_SINGLES: List[str] = [
    "amount_usd",
    "account_balance_usd",
    "hours_since_last_txn",
    "distance_from_home_km",
    "customer_age",
    "card_age_months",
    "time_of_day_hour",
    "txn_count_last_24h",
    "cvv_retry_count",
    "prior_disputes",
]
TREE_KEY_COLUMNS: List[str] = [f"k_{col}" for col in TREE_TE_SINGLES]
TREE_TE_COLUMNS: List[str] = CATEGORICAL_FEATURES + TREE_KEY_COLUMNS + PAIR_COLUMNS

MEMBER_NAMES: List[str] = [
    "logistic_tuned_v2",
    "xgboost_te_d2",
    "boosting_te_l4",
    "xgboost_clean_d2",
    "boosting_shallow",
]


def build_tree_frame(X: pd.DataFrame) -> pd.DataFrame:
    """Bổ sung đặc trưng dòng (bỏ amount_to_balance), 15 cặp tương tác và khóa rời rạc cho cây."""
    out = add_features(X)
    for col_a, col_b in PAIR_SPECS:
        out[f"pair_{col_a[:4]}_{col_b[:4]}"] = (
            out[col_a].astype(str) + "|" + out[col_b].astype(str)
        )
    for col in TREE_TE_SINGLES:
        series = out[col]
        if series.dtype.kind == "f":
            out[f"k_{col}"] = series.round(4).astype(str)
        else:
            out[f"k_{col}"] = series.astype(str)
    return out


def _to_float32(X) -> np.ndarray:
    return np.asarray(X, dtype=np.float32)


def build_tree_preprocessor() -> ColumnTransformer:
    """Tiền xử lý cho cây nông: giữ số liên tục gốc + LogFrequency + TargetEncoder(cv=5)."""
    return ColumnTransformer(
        transformers=[
            (
                "raw",
                FunctionTransformer(_to_float32, validate=False),
                NUMERIC_FEATURES + BOOL_FEATURES + FE_KEEP_COLUMNS,
            ),
            ("freq", LogFrequencyEncoder(FREQ_COLUMNS), FREQ_COLUMNS),
            (
                "te",
                Pipeline(
                    [
                        (
                            "enc",
                            TargetEncoder(
                                cv=5,
                                smooth="auto",
                                target_type="binary",
                                random_state=42,
                            ),
                        ),
                        ("lg", FunctionTransformer(_probs_to_logit, validate=False)),
                    ]
                ),
                TREE_TE_COLUMNS,
            ),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def build_member_pipelines(seed: int = 42, fast_mode: bool = False) -> Dict[str, Pipeline]:
    """Khởi tạo 5 pipeline thành viên của tổ hợp v2 (chưa fit)."""
    xgb_trees = 120 if fast_mode else 1800
    hgb_iters = 120 if fast_mode else 1600

    xgb_te = Pipeline(
        [
            ("features", FunctionTransformer(build_tree_frame, validate=False)),
            ("prep", build_tree_preprocessor()),
            (
                "clf",
                XGBClassifier(
                    n_estimators=xgb_trees,
                    learning_rate=0.035,
                    max_depth=2,
                    max_bin=1024,
                    subsample=0.85,
                    colsample_bytree=0.55,
                    reg_lambda=8.0,
                    tree_method="hist",
                    eval_metric="auc",
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    hgb_te = Pipeline(
        [
            ("features", FunctionTransformer(build_tree_frame, validate=False)),
            ("prep", build_tree_preprocessor()),
            (
                "clf",
                HistGradientBoostingClassifier(
                    max_leaf_nodes=4,
                    learning_rate=0.04,
                    max_iter=hgb_iters,
                    min_samples_leaf=60,
                    l2_regularization=3.0,
                    early_stopping=False,
                    random_state=seed,
                ),
            ),
        ]
    )

    xgb_clean_overrides: Dict[str, Any] = {"use_fe": False, "max_bin": 1024, "random_state": seed}
    hgb_shallow_overrides: Dict[str, Any] = {
        "use_fe": False,
        "max_leaf_nodes": 5,
        "learning_rate": 0.05,
        "max_iter": hgb_iters,
        "min_samples_leaf": 50,
        "l2_regularization": 2.0,
        "random_state": seed,
    }
    if fast_mode:
        xgb_clean_overrides["n_estimators"] = xgb_trees

    return {
        "logistic_tuned_v2": get_model("logistic_v2").build("tuned", random_state=seed),
        "xgboost_te_d2": xgb_te,
        "boosting_te_l4": hgb_te,
        "xgboost_clean_d2": get_model("xgboost").build("tuned", **xgb_clean_overrides),
        "boosting_shallow": get_model("boosting").build("baseline", **hgb_shallow_overrides),
    }


def optimize_logit_weights(
    oof_logits: Dict[str, np.ndarray],
    y,
    names: List[str],
    seed: int = 42,
) -> Dict[str, float]:
    """Tìm trọng số không âm (tổng = 1) cực đại hóa ROC-AUC trên không gian Log-Odds."""
    y_arr = np.asarray(y, dtype=np.int8)
    n_pos = int(y_arr.sum())
    n_neg = len(y_arr) - n_pos
    if n_pos == 0 or n_neg == 0:
        return {name: 1.0 / len(names) for name in names}

    pos_mask = y_arr == 1
    denom = float(n_pos * n_neg)
    const_term = n_pos * (n_pos + 1) / 2.0

    def fast_auc(scores: np.ndarray) -> float:
        ranks = rankdata(scores, method="average")
        return float((ranks[pos_mask].sum() - const_term) / denom)

    def normalize(raw: np.ndarray) -> np.ndarray:
        w = np.abs(raw)
        total = float(w.sum())
        return w / total if total > 0 else np.full(len(w), 1.0 / len(w))

    rng = np.random.default_rng(seed)
    candidates = [np.full(len(names), 1.0 / len(names))]
    for _ in range(20):
        candidates.append(rng.dirichlet(np.ones(len(names))))

    best_init = max(
        candidates,
        key=lambda w: fast_auc(sum(wi * oof_logits[n] for wi, n in zip(w, names))),
    )
    res = minimize(
        lambda raw: -fast_auc(sum(wi * oof_logits[n] for wi, n in zip(normalize(raw), names))),
        best_init,
        method="Nelder-Mead",
        options={"xatol": 1e-3, "fatol": 1e-6, "maxiter": 150},
    )
    return {name: float(w) for name, w in zip(names, normalize(res.x))}


def _subsample(X: pd.DataFrame, y: pd.Series, frac: float, seed: int):
    keep, _ = train_test_split(range(len(y)), train_size=frac, stratify=y, random_state=seed)
    keep = sorted(keep)
    return X.iloc[keep].reset_index(drop=True), y.iloc[keep].reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--cv-dir", default=str(DEFAULT_CV_DIR))
    parser.add_argument("--out-name", default="ensemble_team_v2_logit")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample-frac", type=float, default=None, help="Chạy thử nhanh (không --submit).")
    parser.add_argument("--reuse-cv", action="store_true", help="Nạp lại kết quả CV đã có trong --cv-dir.")
    parser.add_argument("--submit", action="store_true", help="Xuất file CSV vào results/submissions/.")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.sample_frac and args.submit:
        parser.error("--submit không dùng cùng --sample-frac.")

    X, y, X_test, test_ids = load_data(args.data_dir)
    if args.sample_frac:
        X, y = _subsample(X, y, args.sample_frac, args.seed)
        X_test = None

    runs: Dict[str, dict] = {}
    if args.reuse_cv:
        for name in MEMBER_NAMES:
            runs[name] = load_run(name, args.cv_dir)
            if runs[name]["n_rows"] != len(y):
                raise ValueError(f"Run {name} có {runs[name]['n_rows']} dòng, khác tập train ({len(y)}).")
    else:
        pipelines = build_member_pipelines(seed=args.seed, fast_mode=bool(args.sample_frac))
        for name in MEMBER_NAMES:
            print(f">>> Running {name}...", flush=True)
            runs[name] = run_cv(
                pipelines[name],
                X,
                y,
                X_test,
                name=name,
                n_splits=args.folds,
                seed=args.seed,
                out_dir=args.cv_dir,
                overwrite=args.overwrite,
            )

    rank_report = evaluate_blends({n: r["oof"] for n, r in runs.items()}, y)
    oof_logits = {n: _probs_to_logit(r["oof"]) for n, r in runs.items()}
    opt_w = optimize_logit_weights(oof_logits, y, MEMBER_NAMES, seed=args.seed)

    oof_blend_prob = expit(sum(opt_w[n] * oof_logits[n] for n in MEMBER_NAMES))
    logit_equal_auc = float(
        evaluate(y, expit(sum((1.0 / len(MEMBER_NAMES)) * oof_logits[n] for n in MEMBER_NAMES)))
    )
    logit_opt_auc = float(evaluate(y, oof_blend_prob))

    report = {
        "name": args.out_name,
        "members": MEMBER_NAMES,
        "single_oof_auc": {n: float(runs[n]["oof_auc"]) for n in MEMBER_NAMES},
        "rank_equal_auc": float(rank_report["equal_weights_auc"]),
        "rank_optimized_auc": float(rank_report["optimized_auc"]),
        "rank_optimized_weights": rank_report["optimized_weights"],
        "logit_equal_auc": logit_equal_auc,
        "logit_optimized_auc": logit_opt_auc,
        "logit_optimized_weights": opt_w,
    }
    out_json = Path(args.cv_dir) / f"{args.out_name}.json"
    if out_json.exists() and not args.overwrite:
        raise FileExistsError(f"{out_json} đã có. Dùng --out-name khác hoặc --overwrite.")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("\n=== SUMMARY v2 LOGIT ENSEMBLE ===")
    for n in MEMBER_NAMES:
        print(f"  {n:<22} OOF={runs[n]['oof_auc']:.5f}  logit_w={opt_w[n]:.3f}")
    print(f"Rank Equal AUC     : {rank_report['equal_weights_auc']:.6f}")
    print(f"Rank Optimized AUC : {rank_report['optimized_auc']:.6f}")
    print(f"Logit Equal AUC    : {logit_equal_auc:.6f}")
    print(f"Logit Optimized AUC: {logit_opt_auc:.6f}")

    if args.submit:
        test_logits = {n: _probs_to_logit(runs[n]["test_pred"]) for n in MEMBER_NAMES}
        test_blend_prob = expit(sum(opt_w[n] * test_logits[n] for n in MEMBER_NAMES))
        sub_path = create_submission(
            test_ids,
            test_blend_prob,
            Path("results/submissions") / f"{args.out_name}.csv",
            Path(args.data_dir) / "sample_submission.csv",
            overwrite=args.overwrite,
        )
        print(f"Submission         : {sub_path.resolve()}")


if __name__ == "__main__":
    main()
