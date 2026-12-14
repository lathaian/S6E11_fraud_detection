"""Xuất bảng tóm tắt cho notebook báo cáo, đọc từ results/ (không train lại).

    python -m scripts.export_report

Ghi vào reports/: chỉ có điểm tổng hợp, không có dòng giao dịch nào.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_curve

from scripts.run_v2_logit_ensemble import MEMBER_NAMES, _probs_to_logit, optimize_logit_weights
from src.cv import get_folds
from src.data_loader import load_data
from src.ensemble import blend
from src.evaluate import evaluate

OUT = Path("reports")
CV = Path("results/cv")
TEAM = Path("results/cv_a_ens")
ABLATION = Path("results/cv_ablation")
DEPTH = Path("results/cv_depth")
SANITY = Path("results/cv_sanity")
FINAL = "ensemble_team_v2_logit"

# (biến thể, run gốc, thư mục run gốc, model, bước được thử)
STEPS = [
    ("logbase_no_scaler", "logistic_baseline", CV, "Logistic baseline", "Bỏ standardization"),
    ("spline_no_log", "logistic_spline_tuned", CV, "Logistic spline", "Bỏ log trước spline"),
    ("spline_discrete_as_number", "logistic_spline_tuned", CV, "Logistic spline", "Để cột ít giá trị dạng số"),
    ("v2_no_te", "logistic_tuned_v2", TEAM, "Logistic v2", "Bỏ target encoding"),
    ("v2_no_freq", "logistic_tuned_v2", TEAM, "Logistic v2", "Bỏ frequency encoding"),
    ("v2_no_logit", "logistic_tuned_v2", TEAM, "Logistic v2", "Bỏ logit sau target encoding"),
    ("v2_no_quantile", "logistic_tuned_v2", TEAM, "Logistic v2", "Bỏ quantile transform"),
    ("v2_no_fe", "logistic_tuned_v2", TEAM, "Logistic v2", "Bỏ 9 cột FE"),
    ("v2_no_pairs", "logistic_tuned_v2", TEAM, "Logistic v2", "Bỏ 15 feature pair"),
    ("v2_no_te_num", "logistic_tuned_v2", TEAM, "Logistic v2", "Bỏ target encoding cột số"),
    ("v2_no_te_cat", "logistic_tuned_v2", TEAM, "Logistic v2", "Bỏ target encoding cột chữ"),
    ("xgb_no_te", "xgboost_te_d2", TEAM, "XGBoost", "Bỏ target encoding"),
    ("xgb_no_te_num", "xgboost_te_d2", TEAM, "XGBoost", "Bỏ target encoding cột số"),
    ("xgb_no_te_cat", "xgboost_te_d2", TEAM, "XGBoost", "Bỏ target encoding cột chữ"),
    ("xgb_no_freq", "xgboost_te_d2", TEAM, "XGBoost", "Bỏ frequency encoding"),
    ("xgb_no_pairs", "xgboost_te_d2", TEAM, "XGBoost", "Bỏ 15 feature pair"),
    ("xgb_no_fe", "xgboost_te_d2", TEAM, "XGBoost", "Bỏ 9 cột FE"),
    ("xgb_no_logit", "xgboost_te_d2", TEAM, "XGBoost", "Bỏ logit sau target encoding"),
    ("xgb_te_all_numeric", "xgboost_te_d2", TEAM, "XGBoost", "Target encode thêm 2 cột điểm rủi ro"),
    ("xgb_max_bin_256", "xgboost_te_d2", TEAM, "XGBoost", "max_bin 1024 thành 256"),
    ("xgb_class_weight", "xgboost_te_d2", TEAM, "XGBoost", "Thêm class weight"),
    ("hgb_no_fe", "boosting_te_l4", TEAM, "HGB", "Bỏ 9 cột FE"),
    ("hgb_class_weight", "boosting_te_l4", TEAM, "HGB", "Thêm class weight"),
]

# (tên so sánh, (thư mục, run cũ), (thư mục, run mới))
COMPARISONS = [
    ("FE chung: Logistic", (CV, "logistic_baseline"), (CV, "logistic_baseline_fe")),
    ("FE chung: XGBoost", (CV, "xgboost_baseline"), (CV, "xgboost_baseline_fe")),
    ("FE chung: HGB", (CV, "boosting_baseline"), (CV, "boosting_baseline_fe")),
    ("FE chung: Random Forest", (CV, "random_forest_baseline"), (CV, "random_forest_baseline_fe")),
    ("FE riêng: Logistic", (CV, "logistic_baseline"), (CV, "logistic_a_fe")),
    ("FE riêng (2 cột): HGB", (CV, "boosting_baseline"), (CV, "boosting_c_features")),
    ("Tune: Logistic (C)", (CV, "logistic_baseline"), (CV, "logistic_tuned_nofe")),
    ("Tune: XGBoost", (CV, "xgboost_baseline"), (CV, "xgboost_tuned_nofe")),
    ("Tune: HGB", (CV, "boosting_baseline"), (CV, "boosting_tuned")),
    ("Tune: Random Forest", (CV, "random_forest_baseline"), (CV, "random_forest_tuned_nofe")),
    ("Spline: Logistic", (CV, "logistic_tuned_nofe"), (CV, "logistic_spline_tuned")),
    ("Encoding: Logistic", (CV, "logistic_spline_tuned"), (TEAM, "logistic_tuned_v2")),
]

# Ghi tay theo trang Kaggle (OOF lấy từ scores).
KAGGLE = [
    (FINAL, "5 model (bản cuối)", 0.94904, 0.94561),
    ("ensemble_xgb_logcv", "3 XGBoost + Logistic v2", 0.94784, 0.94510),
    ("ensemble_xgb_d1d2", "3 XGBoost", 0.94744, 0.94404),
    ("logistic_cv_a", "Logistic v2", 0.94647, 0.94458),
    ("ensemble_baseline", "4 model baseline", 0.94742, 0.94382),
]


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def oof(folder: Path, name: str) -> np.ndarray:
    return np.load(folder / f"{name}_oof.npy")


def delong(old: np.ndarray, new: np.ndarray, pos: np.ndarray) -> tuple[float, float]:
    """(chênh AUC, p hai phía) theo kiểm định DeLong."""

    def parts(score):
        m, n = int(pos.sum()), int((~pos).sum())
        ranks = rankdata(score)
        v10 = (ranks[pos] - rankdata(score[pos])) / n
        v01 = 1.0 - (ranks[~pos] - rankdata(score[~pos])) / m
        return v10, v01

    a10, a01 = parts(old)
    b10, b01 = parts(new)
    diff = float(b10.mean() - a10.mean())
    se = float(np.sqrt(np.var(b10 - a10, ddof=1) / len(a10) + np.var(b01 - a01, ddof=1) / len(a01)))
    return diff, float(2 * norm.sf(abs(diff) / se)) if se > 0 else 1.0


def main():
    _, y, _, _ = load_data("data")
    labels = y.to_numpy()
    pos = labels == 1
    folds = [va for _, va in get_folds(y, 5, 42)]

    def fold_aucs(pred):
        return np.array([evaluate(labels[va], pred[va]) for va in folds])

    def compare(old, new):
        diff, p = delong(old, new, pos)
        return {"oof_old": evaluate(labels, old), "oof_new": evaluate(labels, new), "diff": diff,
                "folds_up": int(np.sum(fold_aucs(new) > fold_aucs(old))), "p": p}

    def score_row(name, pred, kind):
        aucs = fold_aucs(pred)
        return {"run": name, "kind": kind, "oof_auc": evaluate(labels, pred), "std_auc": aucs.std(),
                **{f"fold{i}": a for i, a in enumerate(aucs, 1)}}

    def logit_blend(members: dict[str, np.ndarray]):
        names = list(members)
        logits = {n: _probs_to_logit(p) for n, p in members.items()}
        weights = optimize_logit_weights(logits, y, names)
        return expit(sum(weights[n] * logits[n] for n in names)), weights

    OUT.mkdir(exist_ok=True)

    print("1/6 bảng điểm...", flush=True)
    rows = []
    for folder in (CV, TEAM):
        for path in sorted(folder.glob("*.json")):
            report = read_json(path)
            if path.stem.startswith("ensemble"):
                if path.stem == FINAL:
                    continue
                preds = {m: oof(folder, m) for m in report["members"]}
                rows.append(score_row(path.stem, blend(preds, report["optimized_weights"]), "ensemble"))
            else:
                rows.append(score_row(path.stem, oof(folder, path.stem), "model"))
    members = {n: oof(TEAM, n) for n in MEMBER_NAMES}
    final, weights = logit_blend(members)
    rows.append(score_row(FINAL, final, "ensemble"))
    scores = pd.DataFrame(rows).drop_duplicates("run")
    scores.to_csv(OUT / "scores.csv", index=False)

    print("2/6 kiểm chứng từng bước...", flush=True)
    pd.DataFrame([
        {"model": model, "step": step, **compare(oof(folder, base), oof(ABLATION, variant))}
        for variant, base, folder, model, step in STEPS
    ]).to_csv(OUT / "ablation.csv", index=False)

    print("3/6 so sánh chính...", flush=True)
    pd.DataFrame([
        {"name": name, **compare(oof(*old), oof(*new))} for name, old, new in COMPARISONS
    ]).to_csv(OUT / "comparisons.csv", index=False)

    print("4/6 ensemble...", flush=True)
    rows = []
    for name in MEMBER_NAMES:
        rest, _ = logit_blend({n: p for n, p in members.items() if n != name})
        c = compare(final, rest)
        rows.append({"member": name, "oof_auc": evaluate(labels, members[name]), "weight": weights[name],
                     "oof_without": c["oof_new"], "diff": c["diff"], "folds_down": 5 - c["folds_up"],
                     "p": c["p"]})
    pd.DataFrame(rows).to_csv(OUT / "ensemble_members.csv", index=False)

    # Trọng số chọn trên 4 fold rồi chấm fold còn lại.
    logits = {n: _probs_to_logit(p) for n, p in members.items()}
    nested = np.zeros(len(labels))
    for va in folds:
        train = np.setdiff1d(np.arange(len(labels)), va)
        w = optimize_logit_weights({n: v[train] for n, v in logits.items()}, y.iloc[train], MEMBER_NAMES)
        nested[va] = expit(sum(w[n] * logits[n][va] for n in MEMBER_NAMES))
    best = max(members, key=lambda n: evaluate(labels, members[n]))
    variants = {
        "Trọng số tối ưu trên chính OOF": final,
        "Trọng số chọn ngoài fold chấm": nested,
        "Equal-weight blend": expit(sum(logits.values()) / len(logits)),
        "Model thành phần tốt nhất": members[best],
    }
    pd.DataFrame([
        {"method": label, "oof_auc": evaluate(labels, pred), "mean_fold_auc": fold_aucs(pred).mean()}
        for label, pred in variants.items()
    ]).to_csv(OUT / "ensemble_weights.csv", index=False)

    print("5/6 đường ROC...", flush=True)
    curves = {"Random Forest baseline": oof(CV, "random_forest_baseline"),
              "Logistic baseline": oof(CV, "logistic_baseline"),
              "Ensemble cuối": final}
    grid = np.unique(np.concatenate([[0.0], np.logspace(-4, 0, 200)]))
    roc = {"fpr": grid}
    for label, pred in curves.items():
        fpr, tpr, _ = roc_curve(labels, pred)
        roc[label] = np.interp(grid, fpr, tpr)
    pd.DataFrame(roc).to_csv(OUT / "roc.csv", index=False)

    # Ngưỡng cảnh báo theo phần trăm giao dịch điểm cao nhất.
    order = np.argsort(-final)
    caught = np.cumsum(labels[order])
    pd.DataFrame([
        {"alert_share": share, "alerts": k, "caught": int(caught[k - 1]),
         "recall": caught[k - 1] / labels.sum(), "precision": caught[k - 1] / k}
        for share in (0.005, 0.01, 0.02, 0.05, 0.10)
        for k in [int(round(share * len(labels)))]
    ]).to_csv(OUT / "alert_levels.csv", index=False)

    print("6/6 độ sâu, label permutation, Kaggle...", flush=True)
    pd.DataFrame([
        {"max_depth": r["max_depth"], "oof_auc": r["oof_auc"],
         "trees_min": min(r["best_trees"]), "trees_max": max(r["best_trees"])}
        for r in (read_json(p) for p in sorted(DEPTH.glob("depth_*.json")))
    ]).to_csv(OUT / "depth.csv", index=False)
    pd.DataFrame([
        {"run": r["name"], "oof_auc": r["oof_auc"]}
        for r in (read_json(p) for p in sorted(SANITY.glob("*permuted*.json")))
    ]).to_csv(OUT / "permutation.csv", index=False)
    auc = scores.set_index("run")["oof_auc"]
    pd.DataFrame([
        {"file": name, "content": label, "oof_auc": auc[name], "public": public, "private": private}
        for name, label, public, private in KAGGLE
    ]).to_csv(OUT / "kaggle.csv", index=False)

    print(f"Đã ghi vào {OUT.resolve()}")


if __name__ == "__main__":
    main()
