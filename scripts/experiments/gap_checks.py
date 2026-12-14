"""Ba kiểm chứng còn thiếu trước khi viết báo cáo.

    python -m scripts.experiments.gap_checks weights   # trọng số ensemble chọn ngoài fold chấm
    python -m scripts.experiments.gap_checks stats     # giá trị số lặp lại bao nhiêu
    python -m scripts.experiments.gap_checks te_split  # target encoding: cột chữ hay cột số
    python -m scripts.experiments.gap_checks permute   # xáo nhãn: OOF phải về khoảng 0.5
    python -m scripts.experiments.gap_checks smoke     # thử dựng và fit trên 1% dữ liệu
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.model_selection import train_test_split

from scripts.experiments.delong import delong
from scripts.experiments.step_ablation import OUT, _set
from scripts.run_v2_logit_ensemble import (
    MEMBER_NAMES, TREE_KEY_COLUMNS, TREE_TE_SINGLES, _probs_to_logit, build_member_pipelines,
    optimize_logit_weights,
)
from src.cv import get_folds, load_run, run_cv
from src.data_loader import load_data
from src.evaluate import evaluate
from src.models.logistic_v2 import CATEGORICAL_FEATURES, KEY_COLUMNS, PAIR_COLUMNS, TE_DISCRETE_NUMERIC_COLS

A = "results/cv_a_ens"
SANITY = "results/cv_sanity"


def fold_wins(new, old) -> int:
    return int(np.sum(np.array(new) > np.array(old)))


# --- Mục 1: trọng số ensemble ------------------------------------------------

def weights(y):
    pos = y.to_numpy() == 1
    folds = get_folds(y, 5, 42)
    runs = {n: load_run(n, A) for n in MEMBER_NAMES}
    # Fold phải trùng với lúc train thành viên, nếu không phép so sánh vô nghĩa.
    for n, r in runs.items():
        again = [evaluate(y.iloc[va], r["oof"][va]) for _, va in folds]
        assert np.allclose(again, r["fold_auc"]), n
    logits = {n: _probs_to_logit(r["oof"]) for n, r in runs.items()}

    nested = np.zeros(len(y))
    for k, (tr, va) in enumerate(folds, start=1):
        w = optimize_logit_weights({n: v[tr] for n, v in logits.items()}, y.iloc[tr], MEMBER_NAMES)
        nested[va] = expit(sum(w[n] * logits[n][va] for n in MEMBER_NAMES))
        print(f"fold {k}: " + " ".join(f"{n}={w[n]:.3f}" for n in MEMBER_NAMES), flush=True)

    w_all = optimize_logit_weights(logits, y, MEMBER_NAMES)
    blends = {
        "tối ưu trên chính OOF": expit(sum(w_all[n] * logits[n] for n in MEMBER_NAMES)),
        "tối ưu ngoài fold chấm": nested,
        "trộn đều": expit(sum(logits[n] for n in MEMBER_NAMES) / len(MEMBER_NAMES)),
        "model đơn tốt nhất": runs["xgboost_te_d2"]["oof"],
    }
    per_fold = {k: [evaluate(y.iloc[va], v[va]) for _, va in folds] for k, v in blends.items()}
    print(f"\n{'cách trộn':<26}{'OOF AUC':>9}{'TB fold':>9}")
    for k, v in blends.items():
        print(f"{k:<26}{evaluate(y, v):>9.5f}{np.mean(per_fold[k]):>9.5f}")

    print("\nso sánh (DeLong trên OOF)")
    for a, b in [("tối ưu ngoài fold chấm", "tối ưu trên chính OOF"),
                 ("tối ưu ngoài fold chấm", "trộn đều"),
                 ("tối ưu ngoài fold chấm", "model đơn tốt nhất"),
                 ("trộn đều", "model đơn tốt nhất")]:
        d = delong(blends[b], blends[a], pos)
        print(f"{a} so với {b}: {d['diff']:+.5f} [{d['low']:+.5f}, {d['high']:+.5f}] "
              f"p={d['p']:.2g}, hơn {fold_wins(per_fold[a], per_fold[b])}/5 fold")


# --- Mục 3: target encoding cột chữ hay cột số -----------------------------------

def _key(s: pd.Series) -> pd.Series:
    return s.round(4).astype(str) if s.dtype.kind == "f" else s.astype(str)


def stats(X, X_test):
    rows = []
    for c in TE_DISCRETE_NUMERIC_COLS:
        tr, te = _key(X[c]), _key(X_test[c])
        counts = tr.value_counts()
        rows.append({
            "cột": c, "số giá trị": len(counts), "dòng/giá trị (TB)": round(len(tr) / len(counts), 1),
            "% dòng train có giá trị lặp ≥ 20 lần": round(100 * tr.map(counts).ge(20).mean(), 1),
            "% dòng test có giá trị đã gặp ở train": round(100 * te.isin(counts.index).mean(), 2),
            "dùng TE ở cây": c in TREE_TE_SINGLES,
        })
    print(pd.DataFrame(rows).to_string(index=False))


def te_variant(name):
    """Bỏ target encoding của một loại cột đơn, giữ nguyên mọi thứ khác (kể cả cặp ghép)."""
    if name.startswith("xgb"):
        p = build_member_pipelines()["xgboost_te_d2"]
        keep = PAIR_COLUMNS + (CATEGORICAL_FEATURES if name.endswith("num") else TREE_KEY_COLUMNS)
        _set(p.named_steps["prep"], "te", columns=keep)
        return p, "xgboost_te_d2"
    p = build_member_pipelines()["logistic_tuned_v2"]
    keep = PAIR_COLUMNS + (CATEGORICAL_FEATURES if name.endswith("num") else KEY_COLUMNS)
    _set(p.named_steps["preprocessor"], "target_enc", columns=keep)
    return p, "logistic_tuned_v2"


TE_NAMES = ["xgb_no_te_num", "xgb_no_te_cat", "v2_no_te_num", "v2_no_te_cat"]


def te_split(X, y):
    pos = y.to_numpy() == 1
    for name in TE_NAMES:
        pipeline, base = te_variant(name)
        try:
            new = load_run(name, OUT)
        except FileNotFoundError:
            new = run_cv(pipeline, X, y, None, name=name, out_dir=OUT)
        old = load_run(base, A)
        d = delong(old["oof"], new["oof"], pos)
        print(f"KẾT QUẢ {name}: {old['oof_auc']:.5f} -> {new['oof_auc']:.5f} ({d['diff']:+.5f}), "
              f"fold tăng {fold_wins(new['fold_auc'], old['fold_auc'])}/5, p={d['p']:.2g}", flush=True)


# --- Mục 6: xáo nhãn -------------------------------------------------------------

def permute(X, y):
    y_perm = pd.Series(np.random.default_rng(0).permutation(y.to_numpy()), index=y.index, name=y.name)
    print(f"tỷ lệ gian lận sau khi xáo: {y_perm.mean():.4%}; trùng nhãn gốc: {(y_perm == y).mean():.4%}")
    for member, name in [("xgboost_te_d2", "xgb_permuted_y"), ("logistic_tuned_v2", "v2_permuted_y")]:
        try:
            r = load_run(name, SANITY)
        except FileNotFoundError:
            r = run_cv(build_member_pipelines()[member], X, y_perm, None, name=name, out_dir=SANITY)
        print(f"KẾT QUẢ {name}: OOF={r['oof_auc']:.5f}, fold " +
              " ".join(f"{a:.4f}" for a in r["fold_auc"]), flush=True)


def smoke(X, y):
    keep, _ = train_test_split(np.arange(len(y)), train_size=0.01, stratify=y, random_state=0)
    Xs, ys = X.iloc[keep], y.iloc[keep]
    for name in TE_NAMES:
        p, _ = te_variant(name)
        if "clf" in p.named_steps and name.startswith("xgb"):
            p.set_params(clf__n_estimators=20)
        p.fit(Xs, ys)
        print("OK", name, p[:-1].transform(Xs.iloc[:5]).shape, flush=True)


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    X, y, X_test, _ = load_data("data")
    if cmd == "weights":
        weights(y)
    elif cmd == "stats":
        stats(X, X_test)
    elif cmd == "te_split":
        te_split(X, y)
    elif cmd == "permute":
        permute(X, y)
    elif cmd == "smoke":
        smoke(X, y)
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
