"""Train và đánh giá các model bằng K-fold CV, ensemble, xuất submission.

    python -m scripts.train --models all --config baseline
    python -m scripts.train --models all --config tuned --submit
    python -m scripts.train --models logistic --use-fe --tag _fe
    python -m scripts.train --models xgboost --config tuned --no-fe --tag _nofe
    python -m scripts.train --models all --sample-frac 0.1 --tag _debug
"""

from __future__ import annotations

import argparse

import pandas as pd
from sklearn.model_selection import train_test_split

from scripts.ensemble import build_ensemble, write_submission
from src.cv import DEFAULT_CV_DIR, run_cv
from src.data_loader import load_data
from src.features_encoding import ENCODING_GROUPS
from src.registry import CONFIGS, get_model, resolve_names


def _subsample(X, y, frac: float, seed: int):
    keep, _ = train_test_split(range(len(y)), train_size=frac, stratify=y, random_state=seed)
    keep = sorted(keep)
    return X.iloc[keep].reset_index(drop=True), y.iloc[keep].reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=["all"],
                        help="all | logistic random_forest boosting xgboost")
    parser.add_argument("--config", choices=CONFIGS, default="baseline")
    fe = parser.add_mutually_exclusive_group()
    fe.add_argument("--use-fe", action="store_true", help="Bật FE cho mọi model được chọn.")
    fe.add_argument("--no-fe", action="store_true", help="Tắt FE, kể cả khi config tự bật.")
    parser.add_argument("--encoding", nargs="+", choices=(*ENCODING_GROUPS, "none"),
                        help="Chọn nhóm encoding (ghi đè config); none = tắt.")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag", default="", help="Hậu tố tên run, ví dụ _fe.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--cv-dir", default=str(DEFAULT_CV_DIR))
    parser.add_argument("--sample-frac", type=float, default=None, help="Chỉ để debug.")
    parser.add_argument("--no-ensemble", action="store_true")
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    names = resolve_names(args.models)
    X, y, X_test, test_ids = load_data(args.data_dir)
    if args.sample_frac:
        if args.submit:
            parser.error("--submit không dùng cùng --sample-frac.")
        X, y = _subsample(X, y, args.sample_frac, args.seed)
    print(f"Train {X.shape}, test {X_test.shape}, fraud rate {y.mean():.4f}, "
          f"{args.folds}-fold CV seed {args.seed}\n")

    runs, rows = {}, []
    for model_name in names:
        spec = get_model(model_name)
        overrides = {"use_fe": True} if args.use_fe else {"use_fe": False} if args.no_fe else {}
        if args.encoding:
            overrides["encoding"] = () if args.encoding == ["none"] else tuple(args.encoding)
        pipeline = spec.build(args.config, **overrides)
        info = spec.describe(args.config)
        if args.encoding:
            info["params"]["encoding"] = list(overrides["encoding"])
        info["use_fe"] = (info["use_fe"] or args.use_fe) and not args.no_fe
        if args.config == "tuned" and not info["is_tuned"]:
            print(f"  ! {model_name}: TUNED_PARAMS rỗng, dùng baseline.")
        run_name = f"{model_name}_{args.config}{args.tag}"
        print(f"→ {run_name} (owner {spec.owner}, use_fe={info['use_fe']})")
        run = run_cv(pipeline, X, y, X_test, name=run_name, n_splits=args.folds,
                     seed=args.seed, out_dir=args.cv_dir, overwrite=args.overwrite,
                     extra={"model": model_name, "owner": spec.owner,
                            "config": args.config, **info})
        runs[run_name] = run
        rows.append({"run": run_name, "mean_auc": run["mean_auc"], "std_auc": run["std_auc"],
                     "oof_auc": run["oof_auc"], "use_fe": info["use_fe"],
                     "minutes": run["total_seconds"] / 60})

    table = pd.DataFrame(rows).sort_values("oof_auc", ascending=False)
    print("\n=== CV results ===")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.5f}"))

    ensemble = None
    if len(runs) >= 2 and not args.no_ensemble:
        ensemble = build_ensemble(runs, y, name=f"ensemble_{args.config}{args.tag}",
                                  out_dir=args.cv_dir, overwrite=args.overwrite)

    if args.submit:
        print("\n=== Submissions ===")
        for run_name, run in runs.items():
            write_submission(test_ids, run["test_pred"], run_name, args.data_dir, args.overwrite)
        if ensemble is not None:
            write_submission(test_ids, ensemble["test_pred"], ensemble["name"],
                             args.data_dir, args.overwrite)


if __name__ == "__main__":
    main()
