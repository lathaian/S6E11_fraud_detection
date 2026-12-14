"""Kiểm định DeLong cho chênh lệch ROC-AUC giữa hai bộ dự đoán OOF đã lưu (không train lại).

    python -m scripts.experiments.delong

DeLong chỉ đo độ bất định do mẫu dòng dữ liệu, không đo do seed train.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import norm, rankdata

from scripts.run_v2_logit_ensemble import MEMBER_NAMES, _probs_to_logit, optimize_logit_weights
from src.data_loader import load_data
from src.ensemble import blend
from src.evaluate import evaluate

CV, A, AB = "results/cv", "results/cv_a_ens", "results/cv_ablation"


def components(score: np.ndarray, pos: np.ndarray):
    """AUC và hai vector thành phần DeLong (theo dòng dương, theo dòng âm)."""
    m, n = int(pos.sum()), int((~pos).sum())
    ranks = rankdata(score)
    v10 = (ranks[pos] - rankdata(score[pos])) / n
    v01 = 1.0 - (ranks[~pos] - rankdata(score[~pos])) / m
    return float(v10.mean()), v10, v01


def delong(old: np.ndarray, new: np.ndarray, pos: np.ndarray) -> dict:
    auc_old, a10, a01 = components(old, pos)
    auc_new, b10, b01 = components(new, pos)
    var = np.var(b10 - a10, ddof=1) / len(a10) + np.var(b01 - a01, ddof=1) / len(a01)
    diff, se = auc_new - auc_old, float(np.sqrt(var))
    p = float(2 * norm.sf(abs(diff) / se)) if se > 0 else 1.0
    return {"auc_old": auc_old, "auc_new": auc_new, "diff": diff,
            "low": diff - 1.96 * se, "high": diff + 1.96 * se, "p": p}


def oof(name: str, folder: str = CV) -> np.ndarray:
    return np.load(f"{folder}/{name}_oof.npy")


def rank_ensemble(name: str) -> np.ndarray:
    report = json.loads(Path(f"{CV}/{name}.json").read_text(encoding="utf-8"))
    preds = {m: oof(m) for m in report["members"]}
    return blend(preds, report["optimized_weights"])


def logit_ensemble(y, names: list[str]) -> np.ndarray:
    logits = {n: _probs_to_logit(oof(n, A)) for n in names}
    weights = optimize_logit_weights(logits, y, names)
    return expit(sum(weights[n] * logits[n] for n in names))


def main():
    _, y, _, _ = load_data("data")
    y = np.asarray(y)
    pos = y == 1

    # Dòng "Logistic v2 ghép depth 1" trong bảng giai đoạn 6, trộn đều theo hạng như 3 dòng kia.
    depth1 = oof("xgboost_depth1")
    print("== Ghép đều với XGBoost depth 1 ==")
    for label, name, folder in (
        ("Logistic spline", "logistic_spline_tuned", CV), ("HGB 2 lá", "boosting_shallow", CV),
        ("XGBoost sâu 4", "xgboost_baseline", CV), ("Logistic v2", "logistic_cv_a", CV),
    ):
        other = oof(name, folder)
        mixed = blend({"a": depth1, "b": other}, {"a": 1.0, "b": 1.0})
        corr = np.corrcoef(rankdata(depth1), rankdata(other))[0, 1]
        print(f"{label:<18} riêng={evaluate(y, other):.5f} tương quan={corr:.3f} "
              f"thêm={evaluate(y, mixed) - evaluate(y, depth1):+.5f}", flush=True)

    tasks = []

    def add(label, old, new):
        tasks.append((label, old, new))

    def pair(label, old, new, old_dir=CV, new_dir=CV):
        add(label, oof(old, old_dir), oof(new, new_dir))

    pair("Logistic: chỉnh C", "logistic_baseline", "logistic_tuned_nofe")
    pair("Logistic: FE riêng", "logistic_baseline", "logistic_a_fe")
    pair("Logistic: spline", "logistic_tuned_nofe", "logistic_spline_tuned")
    pair("Logistic: v2 encoding", "logistic_spline_tuned", "logistic_tuned_v2", CV, A)
    pair("FE chung, Logistic", "logistic_baseline", "logistic_baseline_fe")
    pair("FE chung, XGBoost", "xgboost_baseline", "xgboost_baseline_fe")
    pair("FE chung, HGB", "boosting_baseline", "boosting_baseline_fe")
    pair("FE chung, Random Forest", "random_forest_baseline", "random_forest_baseline_fe")
    pair("HGB: thêm 2 cột", "boosting_baseline", "boosting_c_features")
    pair("Tune HGB", "boosting_baseline", "boosting_tuned")
    pair("Tune Random Forest", "random_forest_baseline", "random_forest_tuned_nofe")
    pair("Tune XGBoost (sâu 2)", "xgboost_baseline", "xgboost_tuned_nofe")
    pair("XGBoost sâu 1 so baseline", "xgboost_baseline", "xgboost_depth1_nofe")
    pair("XGBoost sâu 1 so sâu 2", "xgboost_tuned_nofe", "xgboost_depth1_nofe")
    for group in ("freq", "pairs", "freq_pairs", "te", "te_pairs", "freq_te"):
        pair(f"Bản gọn: bật {group}", "xgboost_enc_ab_none", f"xgboost_enc_ab_{group}")
    pair("Bản gọn: bật cả ba", "xgboost_enc_ab_none", "xgboost_enc")
    pair("Bản gọn: bỏ pairs khỏi cả ba", "xgboost_enc", "xgboost_enc_ab_freq_te")

    steps = {
        "logistic_baseline": (CV, ["logbase_no_scaler"]),
        "logistic_spline_tuned": (CV, ["spline_no_log", "spline_discrete_as_number"]),
        "logistic_tuned_v2": (A, ["v2_no_fe", "v2_no_quantile", "v2_no_logit",
                                  "v2_no_freq", "v2_no_te", "v2_no_pairs"]),
        "xgboost_te_d2": (A, ["xgb_no_fe", "xgb_te_all_numeric", "xgb_no_logit", "xgb_max_bin_256",
                              "xgb_no_te", "xgb_no_freq", "xgb_no_pairs", "xgb_class_weight"]),
        "boosting_te_l4": (A, ["hgb_no_fe", "hgb_class_weight"]),
    }
    missing = []
    for base, (folder, names) in steps.items():
        for name in names:
            if Path(f"{AB}/{name}_oof.npy").exists():
                pair(f"Bước: {name}", base, name, folder, AB)
            else:
                missing.append(name)

    full = logit_ensemble(y, MEMBER_NAMES)
    add("Ensemble: 3 XGB so 4 baseline", rank_ensemble("ensemble_baseline"), rank_ensemble("ensemble_xgb3"))
    add("Ensemble: +Logistic v2 so 3 XGB", rank_ensemble("ensemble_xgb3"), rank_ensemble("ensemble_xgb_logcv"))
    add("Ensemble: 5 model so 3 XGB+v2", rank_ensemble("ensemble_xgb_logcv"), full)
    for name in MEMBER_NAMES:
        add(f"Ensemble: bỏ {name}", full, logit_ensemble(y, [n for n in MEMBER_NAMES if n != name]))

    for other in (1, 3, 4, 6):
        add(f"Độ sâu {other} so độ sâu 2", oof("depth_2", "results/cv_depth"), oof(f"depth_{other}", "results/cv_depth"))

    swapped = {n: _probs_to_logit(oof("xgb_no_pairs", AB) if n == "xgboost_te_d2" else oof(n, A))
               for n in MEMBER_NAMES}
    weights = optimize_logit_weights(swapped, y, MEMBER_NAMES)
    add("Ensemble: XGBoost bỏ pairs", full, expit(sum(weights[n] * swapped[n] for n in MEMBER_NAMES)))

    print("\n== DeLong (chênh = sau - trước) ==")
    print(f"{'so sánh':<38}{'chênh':>10}{'khoảng tin cậy 95%':>24}{'p':>10}")
    results = []
    for label, old, new in tasks:
        r = delong(old, new, pos)
        results.append({"label": label, **r})
        interval = f"[{r['low']:+.5f}, {r['high']:+.5f}]"
        print(f"{label:<38}{r['diff']:>+10.5f}{interval:>24}{r['p']:>10.2g}", flush=True)
    print(f"\nsố phép so sánh: {len(results)}; chưa có kết quả: {missing or 'không'}")
    Path("results/delong.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
