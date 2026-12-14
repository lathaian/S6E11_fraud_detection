"""Bỏ từng nhóm encoding khỏi XGBoost TE (xgboost_te_d2), và thử trọng số lớp cho XGBoost, HGB.

    python -m scripts.experiments.extra_ablation
    python -m scripts.experiments.extra_ablation --smoke
"""

from __future__ import annotations

import argparse

import numpy as np
from sklearn.model_selection import train_test_split

from scripts.experiments.step_ablation import OUT, _drop, _set
from scripts.run_v2_logit_ensemble import CATEGORICAL_FEATURES, TREE_KEY_COLUMNS, build_member_pipelines
from src.cv import load_run, run_cv
from src.data_loader import load_data


def variant(name: str, imbalance_ratio: float):
    member = "boosting_te_l4" if name.startswith("hgb") else "xgboost_te_d2"
    p = build_member_pipelines()[member]
    ct = p.named_steps["prep"]
    if name == "xgb_no_te":
        _drop(ct, "te")
    elif name == "xgb_no_freq":
        _drop(ct, "freq")
    elif name == "xgb_no_pairs":
        _set(ct, "te", columns=CATEGORICAL_FEATURES + TREE_KEY_COLUMNS)
    elif name == "xgb_class_weight":
        p.set_params(clf__scale_pos_weight=imbalance_ratio)
    elif name == "hgb_class_weight":
        p.set_params(clf__class_weight="balanced")
    return p, member


NAMES = ["xgb_no_te", "xgb_no_freq", "xgb_no_pairs", "xgb_class_weight", "hgb_class_weight"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Thử fit trên 1% dữ liệu.")
    args = parser.parse_args()

    X, y, _, _ = load_data("data")
    if args.smoke:
        keep, _ = train_test_split(np.arange(len(y)), train_size=0.01, stratify=y, random_state=0)
        X, y = X.iloc[keep], y.iloc[keep]
    ratio = float((y == 0).sum() / (y == 1).sum())
    print(f"tỷ lệ không gian lận / gian lận: {ratio:.2f}", flush=True)

    for name in NAMES:
        pipeline, member = variant(name, ratio)
        if args.smoke:
            pipeline.set_params(**({"clf__max_iter": 20} if name.startswith("hgb")
                                   else {"clf__n_estimators": 20}))
            pipeline.fit(X, y)
            print("OK", name, pipeline[:-1].transform(X.iloc[:5]).shape, flush=True)
            continue
        try:
            new = load_run(name, OUT)
        except FileNotFoundError:
            new = run_cv(pipeline, X, y, None, name=name, out_dir=OUT)
        old = load_run(member, "results/cv_a_ens")
        better = int(np.sum(np.array(new["fold_auc"]) > np.array(old["fold_auc"])))
        print(f"KẾT QUẢ {name}: {old['oof_auc']:.5f} -> {new['oof_auc']:.5f} "
              f"({new['oof_auc'] - old['oof_auc']:+.5f}), fold tăng {better}/5", flush=True)


if __name__ == "__main__":
    main()
