"""Thành viên A — Logistic Regression (Baseline tuyến tính và Spline-GAM + LogFreq + Target Encoding)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    QuantileTransformer,
    SplineTransformer,
    StandardScaler,
    TargetEncoder,
)
from sklearn.utils.validation import check_is_fitted

from src.features import FE_NUMERIC_COLUMNS, add_features

NUMERIC_FEATURES = [
    "amount_usd",
    "hours_since_last_txn",
    "txn_count_last_24h",
    "distance_from_home_km",
    "card_age_months",
    "customer_age",
    "account_balance_usd",
    "cvv_retry_count",
    "velocity_score",
    "time_of_day_hour",
    "day_of_week",
    "merchant_risk_score",
    "prior_disputes",
]

BOOL_FEATURES = [
    "is_foreign_transaction",
    "is_new_merchant",
    "used_vpn",
    "ip_country_mismatch",
    "billing_shipping_mismatch",
    "is_ai_generated_scam_attempt",
]

CATEGORICAL_FEATURES = [
    "merchant_category",
    "card_type",
    "auth_method",
    "channel",
    "device_type",
]

FREQ_COLUMNS = [
    "amount_usd",
    "account_balance_usd",
    "hours_since_last_txn",
    "distance_from_home_km",
    "velocity_score",
    "merchant_risk_score",
    "customer_age",
    "card_age_months",
    "time_of_day_hour",
    "merchant_category",
    "auth_method",
]

PAIR_SPECS = [
    ("merchant_category", "auth_method"),
    ("merchant_category", "is_new_merchant"),
    ("merchant_category", "cvv_retry_count"),
    ("merchant_category", "ip_country_mismatch"),
    ("merchant_category", "is_foreign_transaction"),
    ("merchant_category", "channel"),
    ("auth_method", "cvv_retry_count"),
    ("auth_method", "is_new_merchant"),
    ("auth_method", "channel"),
    ("auth_method", "ip_country_mismatch"),
    ("channel", "device_type"),
    ("cvv_retry_count", "is_new_merchant"),
    ("customer_age", "cvv_retry_count"),
    ("time_of_day_hour", "is_ai_generated_scam_attempt"),
    ("customer_age", "is_ai_generated_scam_attempt"),
]

TE_DISCRETE_NUMERIC_COLS = [
    "amount_usd",
    "account_balance_usd",
    "hours_since_last_txn",
    "distance_from_home_km",
    "customer_age",
    "card_age_months",
    "time_of_day_hour",
    "txn_count_last_24h",
    "cvv_retry_count",
    "prior_disputes",
    "velocity_score",
    "merchant_risk_score",
]

FE_KEEP_COLUMNS = [c for c in FE_NUMERIC_COLUMNS if c != "amount_to_balance"]
PAIR_COLUMNS = [f"pair_{a[:4]}_{b[:4]}" for a, b in PAIR_SPECS]
KEY_COLUMNS = [f"key_{col}" for col in TE_DISCRETE_NUMERIC_COLS]
TE_COLUMNS = CATEGORICAL_FEATURES + PAIR_COLUMNS + KEY_COLUMNS

BASELINE_PARAMS = dict(
    C=1.0,
    max_iter=1000,
    random_state=42,
    solver="lbfgs",
)

TUNED_PARAMS: dict[str, Any] = dict(C=0.25, class_weight=None)
TUNED_USE_FE = True


class LogFrequencyEncoder(BaseEstimator, TransformerMixin):
    """Mã hóa log(1 + count) dựa trên tần suất giá trị trong tập training."""

    def __init__(self, columns):
        self.columns = columns

    def fit(self, X: pd.DataFrame, y=None):
        self.maps_ = {c: X[c].value_counts(dropna=False).to_dict() for c in self.columns}
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        check_is_fitted(self, "maps_")
        cols = [
            np.log1p(
                pd.Series(X[c].to_numpy()).map(self.maps_[c]).fillna(0.0).to_numpy(dtype=np.float64)
            )
            for c in self.columns
        ]
        return np.column_stack(cols)


def _add_logistic_features(X: pd.DataFrame) -> pd.DataFrame:
    """Bổ sung feature dòng (trừ amount_to_balance), 15 cặp tương tác và khóa cho TargetEncoder."""
    out = add_features(X)
    for col_a, col_b in PAIR_SPECS:
        out[f"pair_{col_a[:4]}_{col_b[:4]}"] = (
            out[col_a].astype(str) + "|" + out[col_b].astype(str)
        )
    for col in TE_DISCRETE_NUMERIC_COLS:
        series = out[col]
        if series.dtype.kind == "f":
            out[f"key_{col}"] = series.round(4).astype(str)
        else:
            out[f"key_{col}"] = series.astype(str)
    return out


def _probs_to_logit(arr: np.ndarray) -> np.ndarray:
    """Đưa xác suất mượt từ TargetEncoder về thang log-odds của Logistic Regression."""
    clipped = np.clip(np.asarray(arr, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    return logit(clipped)


def build_pipeline(use_fe: bool = False, **model_params: Any) -> Pipeline:
    """Khởi tạo pipeline mới, chưa fit (use_fe=False: tuyến tính gốc; use_fe=True: Spline-GAM v2)."""
    if use_fe:
        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "spline",
                    Pipeline(
                        [
                            (
                                "qt",
                                QuantileTransformer(
                                    n_quantiles=300,
                                    output_distribution="uniform",
                                    random_state=42,
                                ),
                            ),
                            (
                                "bs",
                                SplineTransformer(
                                    n_knots=22,
                                    degree=3,
                                    knots="uniform",
                                    include_bias=False,
                                ),
                            ),
                        ]
                    ),
                    NUMERIC_FEATURES,
                ),
                (
                    "freq",
                    Pipeline(
                        [
                            ("lf", LogFrequencyEncoder(FREQ_COLUMNS)),
                            ("sc", StandardScaler()),
                        ]
                    ),
                    FREQ_COLUMNS,
                ),
                ("num_bool", StandardScaler(), FE_KEEP_COLUMNS + BOOL_FEATURES),
                (
                    "target_enc",
                    Pipeline(
                        [
                            (
                                "te",
                                TargetEncoder(
                                    cv=5,
                                    smooth="auto",
                                    target_type="binary",
                                    random_state=42,
                                ),
                            ),
                            ("logit", FunctionTransformer(_probs_to_logit, validate=False)),
                            ("sc", StandardScaler()),
                        ]
                    ),
                    TE_COLUMNS,
                ),
                (
                    "onehot",
                    OneHotEncoder(handle_unknown="ignore"),
                    CATEGORICAL_FEATURES + PAIR_COLUMNS[:5],
                ),
            ],
            remainder="drop",
        )
        steps = [
            ("features", FunctionTransformer(_add_logistic_features, validate=False)),
            ("preprocessor", preprocessor),
        ]
    else:
        preprocessor = ColumnTransformer(
            transformers=[
                ("numeric", StandardScaler(), NUMERIC_FEATURES),
                ("boolean", StandardScaler(), BOOL_FEATURES),
                (
                    "categorical",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    CATEGORICAL_FEATURES,
                ),
            ],
            remainder="drop",
        )
        steps = [("preprocessor", preprocessor)]

    classifier = LogisticRegression(**{**BASELINE_PARAMS, **model_params})
    steps.append(("classifier", classifier))
    return Pipeline(steps=steps)
