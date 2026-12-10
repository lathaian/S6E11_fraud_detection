"""Encoding học từ tập train: mã hóa tần suất, target encoding, ghép cặp.

Ý tưởng và danh sách cột từ thử nghiệm của thành viên A (branch feature/logistic-cv,
commit 98ae43aa), viết gọn lại để mọi model dùng chung. Mọi bước có học đều nằm
trong Pipeline nên chỉ fit trên phần train của mỗi fold.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler, TargetEncoder
from sklearn.utils.validation import check_is_fitted

from src.models.random_forest import _numeric_boolean_columns, _to_float32

# "freq": tần suất giá trị; "te": target encoding từng cột; "pairs": target encoding cặp cột.
ENCODING_GROUPS = ("freq", "te", "pairs")

CATEGORICAL_COLUMNS = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
FREQ_COLUMNS = [
    "amount_usd", "account_balance_usd", "hours_since_last_txn", "distance_from_home_km",
    "velocity_score", "merchant_risk_score", "customer_age", "card_age_months",
    "time_of_day_hour", "merchant_category", "auth_method",
]
# Cột số được coi thêm như category: mỗi giá trị là một nhóm.
VALUE_COLUMNS = [
    "amount_usd", "account_balance_usd", "hours_since_last_txn", "distance_from_home_km",
    "customer_age", "card_age_months", "time_of_day_hour", "txn_count_last_24h",
    "cvv_retry_count", "prior_disputes", "velocity_score", "merchant_risk_score",
]
PAIRS = [
    ("merchant_category", "auth_method"), ("merchant_category", "is_new_merchant"),
    ("merchant_category", "cvv_retry_count"), ("merchant_category", "ip_country_mismatch"),
    ("merchant_category", "is_foreign_transaction"), ("merchant_category", "channel"),
    ("auth_method", "cvv_retry_count"), ("auth_method", "is_new_merchant"),
    ("auth_method", "channel"), ("auth_method", "ip_country_mismatch"),
    ("channel", "device_type"), ("cvv_retry_count", "is_new_merchant"),
    ("customer_age", "cvv_retry_count"), ("time_of_day_hour", "is_ai_generated_scam_attempt"),
    ("customer_age", "is_ai_generated_scam_attempt"),
]
VALUE_NAMES = [f"val_{column}" for column in VALUE_COLUMNS]
PAIR_NAMES = [f"pair_{a}_x_{b}" for a, b in PAIRS]


def check_groups(groups) -> tuple[str, ...]:
    groups = tuple(groups)
    unknown = set(groups) - set(ENCODING_GROUPS)
    if unknown:
        raise ValueError(f"Nhóm encoding không hợp lệ: {sorted(unknown)}. Chọn trong {ENCODING_GROUPS}.")
    return groups


def _as_key(series: pd.Series) -> pd.Series:
    return (series.round(4) if series.dtype.kind == "f" else series).astype(str)


def add_encoding_columns(X: pd.DataFrame, groups=ENCODING_GROUPS) -> pd.DataFrame:
    """Thêm cột khóa dạng chữ cho target encoding; chỉ dùng giá trị của chính dòng đó."""
    new = {}
    if "te" in groups:
        new.update({name: _as_key(X[col]) for name, col in zip(VALUE_NAMES, VALUE_COLUMNS)})
    if "pairs" in groups:
        new.update({name: _as_key(X[a]) + "|" + _as_key(X[b]) for name, (a, b) in zip(PAIR_NAMES, PAIRS)})
    return pd.concat([X, pd.DataFrame(new, index=X.index)], axis=1)


class FrequencyEncoder(TransformerMixin, BaseEstimator):
    """log(1 + số lần giá trị xuất hiện trong tập fit); giá trị lạ thành 0."""

    def fit(self, X: pd.DataFrame, y=None):
        self.counts_ = {column: X[column].value_counts() for column in X.columns}
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        check_is_fitted(self, "counts_")
        return np.column_stack([
            np.log1p(X[column].map(counts).fillna(0).to_numpy(dtype=np.float64))
            for column, counts in self.counts_.items()
        ])


def _to_logit(probabilities):
    return logit(np.clip(probabilities, 1e-5, 1 - 1e-5))


def encoding_transformers(groups, linear: bool = False) -> list[tuple]:
    """Các nhánh cho ColumnTransformer. linear=True: thêm logit và chuẩn hóa cho model tuyến tính."""
    groups = check_groups(groups)
    branches = []
    if "freq" in groups:
        step = make_pipeline(FrequencyEncoder(), StandardScaler()) if linear else FrequencyEncoder()
        branches.append(("freq", step, FREQ_COLUMNS))
    for name, columns in (("te", CATEGORICAL_COLUMNS + VALUE_NAMES), ("pairs", PAIR_NAMES)):
        if name not in groups:
            continue
        # fit_transform của TargetEncoder tự chia fold bên trong, tránh leakage trên train.
        step = TargetEncoder(target_type="binary", smooth="auto", cv=5, random_state=42)
        if linear:
            step = make_pipeline(step, FunctionTransformer(_to_logit), StandardScaler())
        branches.append((name, step, columns))
    return branches


def encoding_step(groups) -> FunctionTransformer:
    return FunctionTransformer(add_encoding_columns, kw_args={"groups": check_groups(groups)})


def tree_preprocessor(groups) -> ColumnTransformer:
    """Tiền xử lý chung của model cây khi bật encoding: số gốc + one-hot + encoding."""
    return ColumnTransformer(
        [
            ("raw", FunctionTransformer(_to_float32), _numeric_boolean_columns),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_COLUMNS),
            *encoding_transformers(groups),
        ],
        remainder="drop",
    )
