"""Rank-average ensemble với trọng số tối ưu trên dự đoán OOF."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata

from src.evaluate import evaluate


def to_rank(scores) -> np.ndarray:
    """Rank chuẩn hóa về [0, 1]."""
    scores = np.asarray(scores, dtype=float)
    if len(scores) < 2:
        return np.zeros_like(scores)
    return (rankdata(scores) - 1) / (len(scores) - 1)


def blend(predictions: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    total = sum(weights.values())
    if total <= 0:
        raise ValueError("Tổng trọng số phải dương.")
    out = np.zeros(len(next(iter(predictions.values()))))
    for name, w in weights.items():
        out += (w / total) * to_rank(predictions[name])
    return out


def _normalize(raw: np.ndarray) -> np.ndarray:
    w = np.abs(raw)
    return w / w.sum() if w.sum() > 0 else np.full(len(w), 1 / len(w))


def find_weights(oof: dict[str, np.ndarray], y, *, seed: int = 0) -> dict[str, float]:
    """Trọng số không âm, tổng bằng 1, tối đa hóa ROC-AUC trên OOF."""
    names = list(oof)
    if len(names) == 1:
        return {names[0]: 1.0}
    ranks = {n: to_rank(oof[n]) for n in names}

    def loss(raw):
        w = _normalize(raw)
        return -evaluate(y, sum(wi * ranks[n] for wi, n in zip(w, names)))

    rng = np.random.default_rng(seed)
    starts = [np.ones(len(names))] + [rng.random(len(names)) for _ in range(3)]
    best = min((minimize(loss, x0, method="Nelder-Mead",
                         options={"xatol": 1e-3, "fatol": 1e-6, "maxiter": 400})
                for x0 in starts), key=lambda r: r.fun)
    return {n: float(w) for n, w in zip(names, _normalize(best.x))}


def evaluate_blends(oof: dict[str, np.ndarray], y) -> dict:
    weights = find_weights(oof, y)
    return {
        "single_auc": {n: evaluate(y, to_rank(p)) for n, p in oof.items()},
        "equal_weights_auc": evaluate(y, blend(oof, {n: 1.0 for n in oof})),
        "optimized_weights": weights,
        "optimized_auc": evaluate(y, blend(oof, weights)),
    }
