"""Ensemble các run CV đã lưu.

    python -m scripts.ensemble --runs logistic_tuned boosting_tuned xgboost_tuned \
        --name ensemble_tuned --submit
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.cv import DEFAULT_CV_DIR, load_run
from src.data_loader import load_data
from src.ensemble import blend, evaluate_blends
from src.submission import create_submission

SUBMISSION_DIR = Path("results/submissions")


def build_ensemble(runs: dict[str, dict], y, *, name: str,
                   out_dir: str | Path = DEFAULT_CV_DIR, overwrite: bool = False) -> dict:
    path = Path(out_dir) / f"{name}.json"
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} đã có. Dùng tên khác hoặc --overwrite.")
    report = evaluate_blends({n: r["oof"] for n, r in runs.items()}, y)
    report.update(name=name, members=list(runs))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if all(r.get("test_pred") is not None for r in runs.values()):
        report["test_pred"] = blend({n: r["test_pred"] for n, r in runs.items()},
                                    report["optimized_weights"])
        np.save(Path(out_dir) / f"{name}_test.npy", report["test_pred"])
    print_ensemble(report)
    return report


def print_ensemble(report: dict) -> None:
    print("\n=== Ensemble (OOF) ===")
    for n, auc in report["single_auc"].items():
        print(f"  {n:<32} AUC={auc:.5f}  weight={report['optimized_weights'][n]:.3f}")
    print(f"  {'equal weights':<32} AUC={report['equal_weights_auc']:.5f}")
    print(f"  {'optimized weights':<32} AUC={report['optimized_auc']:.5f}")


def write_submission(test_ids, test_pred, name: str, data_dir: str | Path,
                     overwrite: bool = False) -> Path:
    path = create_submission(test_ids, test_pred, SUBMISSION_DIR / f"{name}.csv",
                             Path(data_dir) / "sample_submission.csv", overwrite=overwrite)
    print(f"  Submission: {path.resolve()}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--name", default="ensemble")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--cv-dir", default=str(DEFAULT_CV_DIR))
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    _, y, _, test_ids = load_data(args.data_dir)
    runs = {n: load_run(n, args.cv_dir) for n in args.runs}
    for n, r in runs.items():
        if r["n_rows"] != len(y):
            raise ValueError(f"Run {n} có {r['n_rows']} dòng, khác train ({len(y)}).")
    report = build_ensemble(runs, y, name=args.name, out_dir=args.cv_dir, overwrite=args.overwrite)
    if args.submit:
        write_submission(test_ids, report["test_pred"], args.name, args.data_dir, args.overwrite)


if __name__ == "__main__":
    main()
