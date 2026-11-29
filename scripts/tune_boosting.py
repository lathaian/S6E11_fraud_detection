"""Thành viên C: chọn Feature Engineering + tuning bằng cross-validation.

Chạy từ thư mục gốc repo:
    .\.venv\Scripts\python.exe -m scripts.tune_boosting --tag 001
    .\.venv\Scripts\python.exe -m scripts.tune_boosting --tag 001 --submit      # thêm: refit toàn bộ + CSV nộp bài
    .\.venv\Scripts\python.exe -m scripts.tune_boosting --tag test --quick      # chạy thử nhanh (mẫu nhỏ)

Quy trình (không chạm tập validation holdout cho tới bước cuối):
  1. Lấy chỉ số train/validation chung từ get_or_create_split.
  2. Cross-validation (StratifiedKFold) CHỈ trên training subset:
       Giai đoạn 1: so sánh các tập feature với tham số baseline.
       Giai đoạn 2: random search tham số với tập feature tốt nhất.
     Chọn theo ROC-AUC trung bình của CV.
  3. Đánh giá MỘT lần trên holdout bằng run_experiment (log JSON như A và B).
  4. (tùy chọn) --submit: tạo pipeline mới, fit toàn bộ train có nhãn, ghi CSV nộp.

Lưu ý: CV là bổ sung cho đánh giá holdout chung; README yêu cầu cả nhóm thống nhất
trước khi dùng nó thay đổi cách đánh giá. Script này không sửa split/evaluate dùng chung.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    ParameterSampler,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)

from src.data_loader import load_data
from src.experiment import run_experiment
from src.models.boosting import FEATURES, build_pipeline
from src.split import get_or_create_split
from src.submission import create_submission
from src.validation import positive_probabilities

SEED = 42  # seed cho CV và random search (không phải seed split)

SEARCH_SPACE = {
    "learning_rate": [0.03, 0.05, 0.08, 0.1],
    "max_iter": [200, 400, 600],
    "max_leaf_nodes": [15, 31, 63],
    "min_samples_leaf": [20, 50, 100, 200],
    "l2_regularization": [0.0, 0.1, 1.0, 10.0],
}


def cv_auc(features, params, X, y, folds):
    """ROC-AUC từng fold trên (X, y) = training subset. Trả (mean, std, giây)."""
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
    start = perf_counter()
    scores = cross_val_score(
        build_pipeline(features=features, **params), X, y,
        cv=cv, scoring="roc_auc", n_jobs=1,  # HistGradientBoosting đã dùng đa luồng
    )
    return float(scores.mean()), float(scores.std()), perf_counter() - start


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:  # không ghi đè log cũ
        json.dump(payload, handle, ensure_ascii=False, indent=2, default=repr)
        handle.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--tag", required=True, help="hậu tố tên file log, ví dụ 001")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--n-iter", type=int, default=20, help="số cấu hình tham số thử ngẫu nhiên")
    parser.add_argument("--quick", action="store_true", help="chạy thử trên mẫu 60.000 dòng, 3 fold")
    parser.add_argument("--submit", action="store_true", help="refit toàn bộ train và ghi CSV nộp bài")
    args = parser.parse_args()
    folds = 3 if args.quick else args.folds
    n_iter = min(args.n_iter, 4) if args.quick else args.n_iter

    out_dir = Path("results")
    paths = {
        "cv": out_dir / f"C_cv_search_{args.tag}.json",
        "holdout": out_dir / f"C_boosting_tuned_{args.tag}.json",
        "submission": out_dir / f"submission_C_{args.tag}.csv",
    }
    for key, path in paths.items():
        if (key != "submission" or args.submit) and path.exists():
            raise FileExistsError(f"{path} đã có. Dùng --tag mới để giữ lịch sử.")

    X, y, X_test, test_ids = load_data("data")
    train_ids = pd.read_csv("data/train.csv", usecols=["id"])["id"]
    train_idx, val_idx = get_or_create_split(X, y, train_ids)

    # CV chỉ nhìn training subset; validation holdout giữ nguyên cho bước cuối.
    cv_idx = np.asarray(train_idx)
    if args.quick and len(cv_idx) > 60_000:
        cv_idx, _ = train_test_split(
            cv_idx, train_size=60_000, stratify=y.iloc[cv_idx], random_state=SEED
        )
    X_cv, y_cv = X.iloc[cv_idx], y.iloc[cv_idx]
    print(f"CV trên {len(X_cv):,} dòng training, {folds} fold. Holdout chưa dùng.")

    # ---- Giai đoạn 1: chọn tập feature (tham số baseline) ----
    candidates = {"baseline": ()}
    candidates.update({name: (name,) for name in FEATURES})
    candidates["all"] = tuple(FEATURES)
    stage1 = {}
    for label, feats in candidates.items():
        mean, std, secs = cv_auc(feats, {}, X_cv, y_cv, folds)
        stage1[label] = {"features": list(feats), "cv_auc_mean": mean, "cv_auc_std": std, "seconds": secs}
        print(f"[FE] {label:<22} AUC={mean:.5f} ± {std:.5f}  ({secs:.0f}s)")
    improving = tuple(
        name for name in FEATURES
        if stage1[name]["cv_auc_mean"] > stage1["baseline"]["cv_auc_mean"]
    )
    if improving and len(improving) > 1:
        mean, std, secs = cv_auc(improving, {}, X_cv, y_cv, folds)
        stage1["combined_improving"] = {
            "features": list(improving), "cv_auc_mean": mean, "cv_auc_std": std, "seconds": secs
        }
        print(f"[FE] {'combined_improving':<22} AUC={mean:.5f} ± {std:.5f}  ({secs:.0f}s)")
    best_label = max(stage1, key=lambda k: stage1[k]["cv_auc_mean"])
    best_features = tuple(stage1[best_label]["features"])
    print(f"=> Tập feature tốt nhất theo CV: {best_label} {best_features}")

    # ---- Giai đoạn 2: random search tham số ----
    stage2 = []
    for i, params in enumerate(ParameterSampler(SEARCH_SPACE, n_iter=n_iter, random_state=SEED), 1):
        params = dict(params)
        mean, std, secs = cv_auc(best_features, params, X_cv, y_cv, folds)
        stage2.append({"params": params, "cv_auc_mean": mean, "cv_auc_std": std, "seconds": secs})
        print(f"[tham số {i}/{n_iter}] AUC={mean:.5f} ± {std:.5f}  ({secs:.0f}s)  {params}")
    best = max(stage2, key=lambda r: r["cv_auc_mean"])
    best_params = best["params"]
    baseline_cv = stage1[best_label]["cv_auc_mean"]
    # Nếu search không thắng cấu hình mặc định (cùng tập feature) thì giữ mặc định.
    if best["cv_auc_mean"] <= baseline_cv:
        print("Random search không vượt cấu hình mặc định; giữ tham số mặc định.")
        best_params = {}
    print(f"=> Tham số tốt nhất theo CV: {best_params or 'mặc định'}")

    write_json(paths["cv"], {
        "folds": folds, "cv_rows": int(len(X_cv)), "seed": SEED, "quick": args.quick,
        "stage1_features": stage1, "stage2_params": stage2,
        "chosen_features": list(best_features), "chosen_params": best_params,
    })

    # ---- Đánh giá một lần trên holdout (cùng cách với A và B) ----
    report = run_experiment(
        build_pipeline(features=best_features, **best_params), X, y, train_idx, val_idx,
        model_name=f"C_boosting_tuned_{args.tag}", seed=42, output_path=paths["holdout"],
        notes=f"features={list(best_features)}; params={best_params or 'mặc định'}; "
              f"CV {folds}-fold trên training; số cấu hình tham số thử={n_iter}.",
    )
    print(f"\nHoldout ROC-AUC = {report['roc_auc']:.5f}  (fit {report['fit_seconds']:.0f}s)")
    print(f"Split sha256: {report['split_indices_sha256']}")
    print(f"Log: {paths['holdout']} và {paths['cv']}")
    print("Đoạn để dán vào Pull Request / mặc định trong boosting.py:")
    print(f"  build_pipeline(features={best_features!r}, **{best_params!r})")

    if args.submit:
        final = build_pipeline(features=best_features, **best_params)  # instance mới
        final.fit(X, y)  # toàn bộ train có nhãn
        out = create_submission(
            test_ids, positive_probabilities(final, X_test), paths["submission"],
            "data/sample_submission.csv",
        )
        print(f"CSV nộp bài: {Path(out).resolve()}")


if __name__ == "__main__":
    main()