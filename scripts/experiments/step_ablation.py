"""Đo riêng từng bước xử lý: mỗi biến thể chỉ đổi MỘT thứ so với bản gốc, cùng 5 fold.

    python -m scripts.experiments.step_ablation --group logistic
    python -m scripts.experiments.step_ablation --group tree
    python -m scripts.experiments.step_ablation --summary
"""

from __future__ import annotations

import argparse
import warnings

import numpy as np
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from scripts.run_v2_logit_ensemble import TREE_TE_COLUMNS, build_member_pipelines
from src.cv import load_run, run_cv
from src.data_loader import load_data
from src.models.logistic_spline import CONTINUOUS_FEATURES, DISCRETE_FEATURES
from src.models.logistic_v2 import BOOL_FEATURES, CATEGORICAL_FEATURES, KEY_COLUMNS, NUMERIC_FEATURES
from src.registry import get_model

OUT = "results/cv_ablation"
EXTRA_TE = ["velocity_score", "merchant_risk_score"]


def _branch(ct, name):
    """Vị trí của một nhánh trong ColumnTransformer chưa fit."""
    return [n for n, _, _ in ct.transformers].index(name)


def _set(ct, name, step=None, columns=None):
    i = _branch(ct, name)
    _, old_step, old_columns = ct.transformers[i]
    ct.transformers[i] = (name, old_step if step is None else step,
                          old_columns if columns is None else columns)


def _drop(ct, name):
    del ct.transformers[_branch(ct, name)]


def add_extra_keys(X):
    return X.assign(**{f"k_{c}": X[c].round(4).astype(str) for c in EXTRA_TE})


# --- Logistic ---------------------------------------------------------------

def logistic_baseline_no_scaler():
    p = get_model("logistic").build("baseline")
    ct = p.named_steps["preprocess" if "preprocess" in p.named_steps else "preprocessor"]
    for name, step, _ in list(ct.transformers):
        if isinstance(step, StandardScaler):
            _set(ct, name, step="passthrough")
    return p


def spline_no_log():
    p = get_model("logistic_spline").build("tuned")
    ct = p.named_steps["preprocess"]
    pipe = ct.transformers[_branch(ct, "continuous")][1]
    _set(ct, "continuous", step=clone(pipe.named_steps["spline"]))
    return p


def spline_discrete_as_number():
    p = get_model("logistic_spline").build("tuned")
    _set(p.named_steps["preprocess"], "discrete", step=StandardScaler())
    return p


def _v2():
    return build_member_pipelines()["logistic_tuned_v2"]


def v2_variant(kind):
    p = _v2()
    ct = p.named_steps["preprocessor"]
    if kind == "no_fe":
        _set(ct, "num_bool", columns=BOOL_FEATURES)
    elif kind == "no_quantile":
        pipe = ct.transformers[_branch(ct, "spline")][1]
        _set(ct, "spline", step=clone(pipe.named_steps["bs"]))
    elif kind == "no_freq":
        _drop(ct, "freq")
    elif kind == "no_te":
        _drop(ct, "target_enc")
    elif kind == "no_pairs":
        _set(ct, "target_enc", columns=CATEGORICAL_FEATURES + KEY_COLUMNS)
        _set(ct, "onehot", columns=CATEGORICAL_FEATURES)
    elif kind == "no_logit":
        pipe = ct.transformers[_branch(ct, "target_enc")][1]
        pipe.set_params(logit="passthrough")
    return p


# --- Model cây của bài nộp cuối ----------------------------------------------

def tree_variant(member, kind):
    p = build_member_pipelines()[member]
    ct = p.named_steps["prep"]
    if kind == "no_fe":
        _set(ct, "raw", columns=NUMERIC_FEATURES + BOOL_FEATURES)
    elif kind == "te_all_numeric":
        p.steps.insert(1, ("extra_keys", FunctionTransformer(add_extra_keys)))
        _set(ct, "te", columns=TREE_TE_COLUMNS + [f"k_{c}" for c in EXTRA_TE])
    elif kind == "no_logit":
        ct.transformers[_branch(ct, "te")][1].set_params(lg="passthrough")
    elif kind == "max_bin_256":
        p.set_params(clf__max_bin=256)
    return p


# Tên biến thể -> (hàm tạo pipeline, run gốc để so, thư mục của run gốc)
VARIANTS = {
    "logistic": {
        "logbase_no_scaler": (logistic_baseline_no_scaler, "logistic_baseline", "results/cv"),
        "spline_no_log": (spline_no_log, "logistic_spline_tuned", "results/cv"),
        "spline_discrete_as_number": (spline_discrete_as_number, "logistic_spline_tuned", "results/cv"),
        **{f"v2_{k}": (lambda k=k: v2_variant(k), "logistic_tuned_v2", "results/cv_a_ens")
           for k in ("no_fe", "no_quantile", "no_logit", "no_freq", "no_te", "no_pairs")},
    },
    "tree": {
        **{f"xgb_{k}": (lambda k=k: tree_variant("xgboost_te_d2", k), "xgboost_te_d2", "results/cv_a_ens")
           for k in ("no_fe", "te_all_numeric", "no_logit", "max_bin_256")},
        "hgb_no_fe": (lambda: tree_variant("boosting_te_l4", "no_fe"), "boosting_te_l4", "results/cv_a_ens"),
    },
}


def summary():
    print(f"{'biến thể':<28}{'OOF gốc':>9}{'OOF mới':>9}{'chênh':>10}  fold tăng")
    for group in VARIANTS.values():
        for name, (_, base, base_dir) in group.items():
            try:
                new = load_run(name, OUT)
            except FileNotFoundError:
                continue
            old = load_run(base, base_dir)
            better = int(np.sum(np.array(new["fold_auc"]) > np.array(old["fold_auc"])))
            print(f"{name:<28}{old['oof_auc']:>9.5f}{new['oof_auc']:>9.5f}"
                  f"{new['oof_auc'] - old['oof_auc']:>+10.5f}  {better}/5"
                  f"{'  (chưa hội tụ)' if new.get('not_converged') else ''}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=sorted(VARIANTS))
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Thử dựng và fit trên 1% dữ liệu.")
    args = parser.parse_args()
    if args.summary:
        return summary()

    X, y, _, _ = load_data("data")
    if args.smoke:
        keep, _ = train_test_split(np.arange(len(y)), train_size=0.01, stratify=y, random_state=0)
        X, y = X.iloc[keep], y.iloc[keep]

    for name, (make, _, _) in VARIANTS[args.group].items():
        pipeline = make()
        if args.smoke:
            if "clf" in pipeline.named_steps:
                pipeline.set_params(clf__n_estimators=20) if name.startswith("xgb") \
                    else pipeline.set_params(clf__max_iter=20)
            pipeline.fit(X, y)
            print("OK", name, flush=True)
            continue
        try:
            load_run(name, OUT)
            print("đã có, bỏ qua:", name, flush=True)
            continue
        except FileNotFoundError:
            pass
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            report = run_cv(pipeline, X, y, None, name=name, out_dir=OUT)
        if any(issubclass(w.category, ConvergenceWarning) for w in caught):
            path = f"{OUT}/{name}.json"
            text = open(path, encoding="utf-8").read().rstrip().rstrip("}")
            open(path, "w", encoding="utf-8").write(text + ',\n  "not_converged": true\n}\n')
            print("CẢNH BÁO chưa hội tụ:", name, report["oof_auc"], flush=True)


if __name__ == "__main__":
    main()
