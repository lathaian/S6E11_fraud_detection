"""Kiểm tra target và xác suất dùng chung, không biến đổi dữ liệu."""

import numpy as np


def binary_target(values) -> np.ndarray:
    """Target phải là vector số 0/1 và có đủ hai lớp."""
    target = np.asarray(values)
    if (target.ndim != 1 or target.size == 0
            or not np.isin(target, [0, 1]).all()
            or len(np.unique(target)) != 2):
        raise ValueError("Target phải là vector nhãn số 0/1, không thiếu, có cả hai lớp.")
    return target


def probabilities(values, n_rows: int) -> np.ndarray:
    try:
        scores = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Xác suất phải là dữ liệu số.") from exc
    if scores.ndim != 1 or len(scores) != n_rows or n_rows == 0:
        raise ValueError("Cần vector một chiều: đúng một xác suất cho mỗi dòng.")
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Xác suất phải hữu hạn và nằm trong [0, 1].")
    return scores


def positive_probabilities(estimator, X) -> np.ndarray:
    """Tìm cột lớp 1 theo classes_, kể cả khi estimator đảo thứ tự lớp."""
    classes = np.asarray(estimator.classes_)
    matrix = np.asarray(estimator.predict_proba(X), dtype=float)
    if (classes.shape != (2,) or set(classes.tolist()) != {0, 1}
            or matrix.shape != (len(X), 2)):
        raise ValueError("Estimator phải trả predict_proba (n, 2), classes_ gồm 0 và 1.")
    if (not np.isfinite(matrix).all() or ((matrix < 0) | (matrix > 1)).any()
            or not np.allclose(matrix.sum(axis=1), 1)):
        raise ValueError("predict_proba phải trả xác suất hữu hạn trong [0,1], tổng mỗi dòng = 1.")
    return matrix[:, int(np.flatnonzero(classes == 1)[0])]
