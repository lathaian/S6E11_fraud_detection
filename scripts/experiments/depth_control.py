"""Thí nghiệm có kiểm soát về độ sâu: mọi tham số XGBoost giữ nguyên, chỉ đổi max_depth.

Số cây được chọn riêng cho từng độ sâu bằng early stopping trên phần chấm của fold, nên
điểm của mọi độ sâu đều hơi lạc quan như nhau. Không FE, không encoding.

    python -m scripts.experiments.depth_control
    python -m scripts.experiments.depth_control --smoke
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.model_selection import train_test_split

from src.cv import get_folds
from src.data_loader import load_data
from src.evaluate import evaluate
from src.models.xgboost_model import build_pipeline

OUT = Path("results/cv_depth")
DEPTHS = (1, 2, 3, 4, 6)
MAX_TREES = 12000
PATIENCE = 300


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Chạy thử trên 1% dữ liệu, không lưu.")
    args = parser.parse_args()

    X, y, _, _ = load_data("data")
    max_trees, patience = MAX_TREES, PATIENCE
    if args.smoke:
        keep, _ = train_test_split(np.arange(len(y)), train_size=0.01, stratify=y, random_state=0)
        X, y = X.iloc[keep], y.iloc[keep]
        max_trees, patience = 40, 10
    OUT.mkdir(parents=True, exist_ok=True)

    for depth in DEPTHS:
        path = OUT / f"depth_{depth}.json"
        if path.exists() and not args.smoke:
            print("đã có, bỏ qua độ sâu", depth, flush=True)
            continue
        start = perf_counter()
        oof = np.zeros(len(y))
        fold_auc, trees = [], []
        for k, (tr, va) in enumerate(get_folds(y), start=1):
            pipe = build_pipeline(max_depth=depth, n_estimators=max_trees)
            prep, clf = pipe[:-1], pipe.steps[-1][1]
            clf.set_params(early_stopping_rounds=patience)
            train = prep.fit_transform(X.iloc[tr], y.iloc[tr])
            valid = prep.transform(X.iloc[va])
            clf.fit(train, y.iloc[tr], eval_set=[(valid, y.iloc[va])], verbose=False)
            oof[va] = clf.predict_proba(valid)[:, 1]
            fold_auc.append(evaluate(y.iloc[va], oof[va]))
            trees.append(int(clf.best_iteration) + 1)
            print(f"  [depth {depth}] fold {k}/5: AUC={fold_auc[-1]:.5f}, số cây={trees[-1]}", flush=True)
        report = {"max_depth": depth, "oof_auc": evaluate(y, oof), "fold_auc": fold_auc,
                  "best_trees": trees, "hit_limit": max(trees) >= max_trees,
                  "total_seconds": perf_counter() - start}
        print(f"KẾT QUẢ độ sâu {depth}: OOF={report['oof_auc']:.5f}, số cây={trees}, "
              f"{report['total_seconds']:.0f}s", flush=True)
        if not args.smoke:
            np.save(OUT / f"depth_{depth}_oof.npy", oof)
            path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
