"""Feature engineering theo từng dòng (không học thống kê, không gây leakage)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import FunctionTransformer

RISK_FLAG_COLUMNS = [
    "is_foreign_transaction",
    "is_new_merchant",
    "used_vpn",
    "ip_country_mismatch",
    "billing_shipping_mismatch",
    "is_ai_generated_scam_attempt",
]

NO_AUTH_VALUE = "No Authentication"

FE_NUMERIC_COLUMNS = [
    "log_amount",
    "log_balance",
    "log_distance",
    "amount_to_balance",
    "has_cvv_retry",
    "hour_sin",
    "hour_cos",
    "n_risk_flags",
    "no_auth",
    "no_auth_x_cvv_retry",
]


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    """Trả bản sao của X có thêm các cột trong FE_NUMERIC_COLUMNS."""
    X = X.copy()
    amount = X["amount_usd"].clip(lower=0)
    balance = X["account_balance_usd"].clip(lower=0)
    X["log_amount"] = np.log1p(amount)
    X["log_balance"] = np.log1p(balance)
    X["log_distance"] = np.log1p(X["distance_from_home_km"].clip(lower=0))
    X["amount_to_balance"] = amount / (balance + 1.0)
    X["has_cvv_retry"] = (X["cvv_retry_count"] > 0).astype(float)
    angle = 2 * np.pi * X["time_of_day_hour"] / 24.0
    X["hour_sin"] = np.sin(angle)
    X["hour_cos"] = np.cos(angle)
    X["n_risk_flags"] = X[RISK_FLAG_COLUMNS].astype(float).sum(axis=1)
    no_auth = (X["auth_method"] == NO_AUTH_VALUE).astype(float)
    X["no_auth"] = no_auth
    X["no_auth_x_cvv_retry"] = no_auth * X["cvv_retry_count"]
    return X


def feature_step() -> FunctionTransformer:
    return FunctionTransformer(add_features, validate=False)
