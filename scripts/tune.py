"""RandomizedSearchCV cho một model trên mẫu con của train.

    python -m scripts.tune --model boosting --n-iter 20
    python -m scripts.tune --model logistic --n-iter 15 --use-fe
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split

from src.data_loader import load_data
from src.features_encoding import ENCODING_GROUPS
from src.registry import get_model

TUNE_DIR = Path("results/tune")


def search_space(pipeline, space: dict) -> dict:
    """Tên ngắn là tham số classifier; tên có "__" giữ nguyên. Bỏ tham số pipeline không có."""
    full = {k if "__" in k else f"classifier__{k}": v for k, v in space.items()}
    known = pipeline.get_params()
    return {k: v for k, v in full.items() if k in known}


def _strip(params: dict) -> dict:
    # Tên cuối cùng khớp với tham số của build_pipeline().
    return {k.split("__")[-1]: (v.item() if hasattr(v, "item") else v)
            for k, v in params.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--n-iter", type=int, default=20)
    parser.add_argument("--sample-frac", type=float, default=0.3)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--use-fe", action="store_true")
    parser.add_argument("--use-enc", action="store_true", help="Bật mọi nhóm encoding.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()

    spec = get_model(args.model)
    X, y, _, _ = load_data(args.data_dir)
    if args.sample_frac < 1:
        keep, _ = train_test_split(range(len(y)), train_size=args.sample_frac,
                                   stratify=y, random_state=args.seed)
        keep = sorted(keep)
        X, y = X.iloc[keep], y.iloc[keep]
    if args.use_enc and not spec.enc_search_space:
        parser.error(f"{args.model} chưa hỗ trợ encoding.")
    extra = {"encoding": ENCODING_GROUPS} if args.use_enc else {}
    pipeline = spec.build("baseline", use_fe=args.use_fe, **extra)
    space = search_space(pipeline, spec.enc_search_space if args.use_enc else spec.search_space)
    print(f"Tune {args.model}: {len(y)} rows, {args.n_iter} candidates x {args.folds} folds, "
          f"use_fe={args.use_fe}, use_enc={args.use_enc}, params={[k.split('__')[-1] for k in space]}")

    search = RandomizedSearchCV(
        pipeline,
        space,
        n_iter=args.n_iter, scoring="roc_auc",
        cv=StratifiedKFold(args.folds, shuffle=True, random_state=args.seed),
        random_state=args.seed, n_jobs=args.n_jobs, verbose=2, refit=False,
    )
    search.fit(X, y)

    results = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
    best = _strip(search.best_params_)
    prefix = "ENC" if args.use_enc else "TUNED"
    print("\n=== Top 5 ===")
    with pd.option_context("display.max_colwidth", 200, "display.width", 250):
        print(results[["rank_test_score", "mean_test_score", "std_test_score",
                       "mean_fit_time", "params"]].head(5).to_string(index=False))
    print(f"\nBest CV AUC: {search.best_score_:.5f}")
    print(f"{prefix}_PARAMS = { {**extra, **best}!r}")
    print(f"{prefix}_USE_FE = {args.use_fe}")

    TUNE_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    out = TUNE_DIR / f"{args.model}{'_fe' if args.use_fe else ''}{'_enc' if args.use_enc else ''}_{stamp}.json"
    out.write_text(json.dumps({
        "model": args.model, "use_fe": args.use_fe, "use_enc": args.use_enc, "n_iter": args.n_iter,
        "sample_rows": len(y), "folds": args.folds, "seed": args.seed,
        "best_score": search.best_score_, "best_params": best,
        "candidates": [{"params": _strip(p), "mean_auc": float(m), "std_auc": float(s)}
                       for p, m, s in zip(results["params"], results["mean_test_score"],
                                          results["std_test_score"])],
    }, ensure_ascii=False, indent=2, default=repr) + "\n", encoding="utf-8")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
