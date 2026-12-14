"""Ensemble 5 model khi ba model dùng FE được thay bằng bản bỏ FE (từ OOF đã lưu).

    python -m scripts.experiments.ensemble_no_fe
"""
import numpy as np
from sklearn.model_selection import StratifiedKFold

from scripts.run_v2_logit_ensemble import MEMBER_NAMES, _probs_to_logit, optimize_logit_weights
from src.data_loader import load_data
from src.evaluate import evaluate

_, y, _, _ = load_data("data")
y = np.asarray(y)
base = {n: np.load(f"results/cv_a_ens/{n}_oof.npy") for n in MEMBER_NAMES}
swap = {"logistic_tuned_v2": "v2_no_fe", "xgboost_te_d2": "xgb_no_fe", "boosting_te_l4": "hgb_no_fe"}
no_fe = {n: np.load(f"results/cv_ablation/{swap[n]}_oof.npy") if n in swap else base[n] for n in MEMBER_NAMES}
folds = [val for _, val in StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)]

def blend(oof, weights=None):
    logits = {n: _probs_to_logit(p) for n, p in oof.items()}
    w = weights or optimize_logit_weights(logits, y, MEMBER_NAMES)
    s = sum(w[n] * logits[n] for n in MEMBER_NAMES)
    return evaluate(y, 1 / (1 + np.exp(-s))), [evaluate(y[i], 1 / (1 + np.exp(-s[i]))) for i in folds]

equal = {n: 0.2 for n in MEMBER_NAMES}
for label, w in (("trọng số tối ưu", None), ("trộn đều", equal)):
    a, fa = blend(base, w)
    b, fb = blend(no_fe, w)
    up = sum(x > z for x, z in zip(fb, fa))
    print(f"{label:<16} có FE={a:.5f}  bỏ FE={b:.5f}  chênh={b - a:+.5f}  fold tăng={up}/5")
