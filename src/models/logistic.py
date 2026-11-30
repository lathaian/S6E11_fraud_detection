"""Thành viên A — Logistic Regression pipeline."""

from typing import Any

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import FE_NUMERIC_COLUMNS, feature_step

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

BASELINE_PARAMS = dict(
    C=1.0,
    max_iter=1000,
    random_state=42,
    solver="lbfgs",
)

TUNED_PARAMS: dict[str, Any] = {}
TUNED_USE_FE = False


def build_pipeline(use_fe: bool = False, **model_params: Any) -> Pipeline:
    """Khởi tạo pipeline tiền xử lý và Logistic Regression mới, chưa fit."""
    numeric = NUMERIC_FEATURES + (FE_NUMERIC_COLUMNS if use_fe else [])
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric),
            ("boolean", StandardScaler(), BOOL_FEATURES),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )
    classifier = LogisticRegression(**{**BASELINE_PARAMS, **model_params})
    steps = [("features", feature_step())] if use_fe else []
    steps += [("preprocessor", preprocessor), ("classifier", classifier)]
    return Pipeline(steps=steps)
