"""Thành viên C — HistGradientBoostingClassifier.

Cấu trúc theo docs/MODEL_GUIDE.md: Pipeline([("preprocess", preprocessor),
("classifier", classifier)]); không fit trong hàm factory.

preprocess (không học gì từ dữ liệu nên không gây leakage):
- Feature Engineering TÙY CHỌN, tính thuần theo từng dòng (xem FEATURES). Mặc định
  `features=()` tức là baseline gốc.
- Cột chữ -> kiểu pandas `category`; HistGradientBoosting tự học danh mục trong fit
  (categorical_features="from_dtype"), giá trị lạ lúc dự đoán thành missing.
- Cột số và boolean giữ nguyên.

Tuning + cross-validation nằm ở scripts/tune_boosting.py (chỉ dùng training subset).

Giới hạn: mỗi cột category tối đa max_bins (255) mức (dữ liệu hiện có tối đa 25).
Không bỏ is_ai_generated_scam_attempt (README yêu cầu điều tra trước).
Không fit hay đọc CSV ở cấp module.
"""
from __future__ import annotations

import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

# random_state của MODEL (khác với seed của split trong report).
MODEL_RANDOM_STATE = 42

# Cấu hình baseline cố định; chỉ đổi từng yếu tố khi thử nghiệm và ghi vào PR.
BASELINE_PARAMS = dict(
    learning_rate=0.1,
    max_iter=200,
    max_leaf_nodes=31,
    min_samples_leaf=20,
    l2_regularization=0.0,
    early_stopping=False,
    categorical_features="from_dtype",
    random_state=MODEL_RANDOM_STATE,
)

# Cờ rủi ro dạng boolean dùng để đếm. Cố ý KHÔNG gồm is_ai_generated_scam_attempt
# (cột đó chưa rõ có sẵn trước thời điểm dự đoán); nó vẫn là feature riêng như cũ.
RISK_FLAGS = (
    "is_foreign_transaction",
    "is_new_merchant",
    "used_vpn",
    "ip_country_mismatch",
    "billing_shipping_mismatch",
)

# Các feature thử nghiệm: tên -> mô tả (giả thuyết, chưa có bằng chứng cải thiện).
FEATURES = {
    "amount_balance_ratio": "amount_usd / account_balance_usd",
    "risk_flag_count": "tổng 5 cờ rủi ro boolean trong RISK_FLAGS",
    "risk_product": "velocity_score * merchant_risk_score",
    "vpn_x_ip_mismatch": "used_vpn AND ip_country_mismatch (0/1)",
    "channel_auth": "channel|auth_method ghép chuỗi thành một category (25 nhóm)",
}


def _require(X: pd.DataFrame, columns) -> None:
    missing = [c for c in columns if c not in X.columns]
    if missing:
        raise ValueError(f"Thiếu cột {missing} để tạo feature; kiểm tra lại schema.")


def _preprocess(X: pd.DataFrame, features=()) -> pd.DataFrame:
    """Thêm feature thuần theo từng dòng (nếu chọn) rồi đổi cột chữ sang `category`."""
    unknown = set(features) - set(FEATURES)
    if unknown:
        raise ValueError(f"Feature không có trong FEATURES: {sorted(unknown)}")
    X = X.copy()

    if "amount_balance_ratio" in features:
        _require(X, ["amount_usd", "account_balance_usd"])
        X["amount_balance_ratio"] = X["amount_usd"] / X["account_balance_usd"].where(
            X["account_balance_usd"] != 0
        )  # mẫu số 0 -> NaN; cây xử lý được NaN
    if "risk_flag_count" in features:
        _require(X, RISK_FLAGS)
        X["risk_flag_count"] = X[list(RISK_FLAGS)].astype(int).sum(axis=1)
    if "risk_product" in features:
        _require(X, ["velocity_score", "merchant_risk_score"])
        X["risk_product"] = X["velocity_score"] * X["merchant_risk_score"]
    if "vpn_x_ip_mismatch" in features:
        _require(X, ["used_vpn", "ip_country_mismatch"])
        X["vpn_x_ip_mismatch"] = (
            X["used_vpn"].astype(bool) & X["ip_country_mismatch"].astype(bool)
        ).astype(int)
    if "channel_auth" in features:
        _require(X, ["channel", "auth_method"])
        X["channel_auth"] = X["channel"].astype(str) + "|" + X["auth_method"].astype(str)

    # Cột chữ (kể cả cột ghép mới) -> category; HistGradientBoosting tự học danh mục.
    for column in X.columns:
        dtype = X[column].dtype
        if not is_numeric_dtype(dtype) and not is_bool_dtype(dtype):
            X[column] = X[column].astype("category")
    return X


def build_pipeline(features=(), **model_params) -> Pipeline:
    """Trả Pipeline mới, chưa fit, có fit() và predict_proba().

    features: tuple tên trong FEATURES, mặc định () = baseline.
    model_params ghi đè BASELINE_PARAMS, ví dụ
    build_pipeline(features=("risk_flag_count",), learning_rate=0.05).
    """
    features = tuple(features)
    preprocessor = FunctionTransformer(
        _preprocess, kw_args={"features": features}, validate=False
    )
    classifier = HistGradientBoostingClassifier(**{**BASELINE_PARAMS, **model_params})
    return Pipeline([
        ("preprocess", preprocessor),
        ("classifier", classifier),
    ])