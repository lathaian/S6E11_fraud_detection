"""Logistic Regression + spline: mỗi cột số liên tục được học một đường cong riêng."""

from typing import Any

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, SplineTransformer

from src.features_encoding import ENCODING_GROUPS, encoding_step, encoding_transformers
from src.models.logistic import BOOL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES

# Cột lệch phải: log1p trước khi spline.
SKEWED_FEATURES = [
    "amount_usd",
    "account_balance_usd",
    "distance_from_home_km",
    "hours_since_last_txn",
]
# Cột ít giá trị (tối đa 24): one-hot. Danh sách cố định, chọn không dùng nhãn.
DISCRETE_FEATURES = [
    "txn_count_last_24h",
    "cvv_retry_count",
    "time_of_day_hour",
    "day_of_week",
    "prior_disputes",
]
CONTINUOUS_FEATURES = SKEWED_FEATURES + [
    c for c in NUMERIC_FEATURES if c not in SKEWED_FEATURES + DISCRETE_FEATURES
]

SPLINE_KEYS = ("n_knots", "degree", "knots")

# Baseline: cấu hình chọn tay (OOF 0.94490).
BASELINE_PARAMS = dict(
    n_knots=30,
    degree=3,
    knots="uniform",
    C=1.0,
    class_weight=None,
    max_iter=2000,
    random_state=42,
)

# RandomizedSearchCV, 30 cấu hình x 3-fold trên 30% train.
TUNED_PARAMS: dict[str, Any] = dict(n_knots=39, C=1.54)
TUNED_USE_FE = False

# scripts.tune --use-enc --n-iter 20 (OOF 5-fold 0.94693).
ENC_PARAMS = dict(
    encoding=ENCODING_GROUPS,
    C=0.40137830238462535,
    n_knots=9,
)
ENC_USE_FE = False


def _log_skewed(X):
    return X.assign(**{c: np.log1p(X[c]) for c in SKEWED_FEATURES})


def build_pipeline(use_fe: bool = False, encoding: tuple = (), **model_params: Any) -> Pipeline:
    """Trả Pipeline mới, chưa fit; `model_params` ghi đè BASELINE_PARAMS.

    encoding: nhóm trong ENCODING_GROUPS (src/features_encoding.py).
    """
    if use_fe:
        raise ValueError("logistic_spline xử lý cột riêng, không dùng FE chung.")
    params = {**BASELINE_PARAMS, **model_params}
    spline_params = {key: params.pop(key) for key in SPLINE_KEYS}
    continuous = Pipeline([
        ("log", FunctionTransformer(_log_skewed)),
        ("spline", SplineTransformer(**spline_params)),
    ])
    preprocessor = ColumnTransformer([
        ("continuous", continuous, CONTINUOUS_FEATURES),
        ("discrete", OneHotEncoder(handle_unknown="ignore"), DISCRETE_FEATURES),
        ("boolean", "passthrough", BOOL_FEATURES),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        *encoding_transformers(encoding, linear=True),
    ])
    steps = [("encoding", encoding_step(encoding))] if encoding else []
    steps += [("preprocess", preprocessor), ("classifier", LogisticRegression(**params))]
    return Pipeline(steps)
