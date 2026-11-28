"""Thành viên A — Feature Engineering, tiền xử lý và Logistic Regression."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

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

VALID_FEATURE_SETS: Tuple[str, ...] = (
    "baseline",
    "fe1",
    "fe2",
    "fe3",
    "fe1_fe2",
    "fe_all",
)


def _to_float_array(series: pd.Series) -> np.ndarray:
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)


def _to_bool_array(series: pd.Series) -> np.ndarray:
    if pd.api.types.is_bool_dtype(series):
        return series.to_numpy(dtype=bool)
    return series.astype("boolean").fillna(False).to_numpy(dtype=bool)


def _nonneg_preserve_nan(arr: np.ndarray) -> np.ndarray:
    return np.where(np.isnan(arr), np.nan, np.maximum(arr, 0.0))


def _sanitize_numeric_array(arr: np.ndarray) -> np.ndarray:
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


class LogisticFeatureEngineer(BaseEstimator, TransformerMixin):
    """Tạo đặc trưng cho Logistic Regression, chỉ học thống kê trên training fold."""

    def __init__(self, feature_set: str = "fe_all"):
        self.feature_set = feature_set

    def _use_fe1(self) -> bool:
        return self.feature_set in {"fe1", "fe1_fe2", "fe_all"}

    def _use_fe2(self) -> bool:
        return self.feature_set in {"fe2", "fe1_fe2", "fe_all"}

    def _use_fe3(self) -> bool:
        return self.feature_set in {"fe3", "fe_all"}

    def _validate_feature_set(self) -> None:
        if self.feature_set not in VALID_FEATURE_SETS:
            raise ValueError(
                f"feature_set không hợp lệ: {self.feature_set!r}. Cần thuộc {VALID_FEATURE_SETS}"
            )

    def _clean_base(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=self.feature_names_in_)

        cleaned: Dict[str, object] = {}
        for col in self.schema_columns_:
            series = X[col]
            if col in NUMERIC_FEATURES:
                arr = _to_float_array(series)
                arr = np.where(np.isfinite(arr), arr, np.nan)
                fill_val = self.numeric_medians_.get(col, 0.0)
                cleaned[col] = np.where(np.isnan(arr), fill_val, arr).astype(np.float64)
            elif col in BOOL_FEATURES:
                cleaned[col] = _to_bool_array(series)
            else:
                cleaned[col] = series.where(series.notna(), "__MISSING__").astype(str)
        return pd.DataFrame(cleaned, index=X.index)

    def _fit_fe2_stats(self, X: pd.DataFrame) -> None:
        self.merch_amt_median_: Optional[Dict[str, float]] = None
        self.merch_log_amt_mean_: Optional[Dict[str, float]] = None
        self.merch_log_amt_std_: Optional[Dict[str, float]] = None
        self.global_amt_median_: float = 0.0
        self.global_log_amt_mean_: float = 0.0
        self.global_log_amt_std_: float = 1.0

        if not ("merchant_category" in X.columns and "amount_usd" in X.columns):
            return

        amt_pos = _nonneg_preserve_nan(_to_float_array(X["amount_usd"]))
        log_amt = np.log1p(amt_pos)

        global_med = float(np.nanmedian(amt_pos)) if np.isfinite(amt_pos).any() else 0.0
        global_mean = float(np.nanmean(log_amt)) if np.isfinite(log_amt).any() else 0.0
        global_std = float(np.nanstd(log_amt, ddof=0)) if np.isfinite(log_amt).any() else 1.0

        self.global_amt_median_ = global_med if np.isfinite(global_med) else 0.0
        self.global_log_amt_mean_ = global_mean if np.isfinite(global_mean) else 0.0
        self.global_log_amt_std_ = max(global_std, 1e-6) if np.isfinite(global_std) else 1.0

        cats = X["merchant_category"].where(X["merchant_category"].notna(), np.nan)
        tmp = pd.DataFrame(
            {
                "cat": cats.map(lambda v: str(v) if pd.notna(v) else np.nan),
                "amt_pos": amt_pos,
                "log_amt": log_amt,
            }
        )

        grp_med = tmp.groupby("cat", dropna=True)["amt_pos"].median()
        grp_mean = tmp.groupby("cat", dropna=True)["log_amt"].mean()
        grp_std = tmp.groupby("cat", dropna=True)["log_amt"].std(ddof=0)

        self.merch_amt_median_ = {
            str(k): (float(v) if pd.notna(v) else self.global_amt_median_)
            for k, v in grp_med.items()
        }
        self.merch_log_amt_mean_ = {
            str(k): (float(v) if pd.notna(v) else self.global_log_amt_mean_)
            for k, v in grp_mean.items()
        }
        self.merch_log_amt_std_ = {
            str(k): (max(float(v), 1e-6) if pd.notna(v) else self.global_log_amt_std_)
            for k, v in grp_std.items()
        }

    def _fit_fe3_stats(self, X: pd.DataFrame) -> None:
        self.known_merchant_categories_: List[str] = []
        self.global_log_amt_center_: float = 0.0
        if not ("merchant_category" in X.columns and "amount_usd" in X.columns):
            return

        self.known_merchant_categories_ = sorted(
            X["merchant_category"].dropna().astype(str).unique().tolist()
        )
        amt_pos = _nonneg_preserve_nan(_to_float_array(X["amount_usd"]))
        log_amt = np.log1p(amt_pos)
        center = float(np.nanmedian(log_amt)) if np.isfinite(log_amt).any() else 0.0
        self.global_log_amt_center_ = center if np.isfinite(center) else 0.0

    def _apply_fe1(self, X: pd.DataFrame) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {}
        if "amount_usd" in X.columns:
            amt_pos = np.maximum(X["amount_usd"].to_numpy(dtype=np.float64), 0.0)
            log_amt = np.log1p(amt_pos)
            out["log_amount_usd"] = log_amt
            out["log_amount_usd_sq"] = log_amt ** 2
        if "account_balance_usd" in X.columns:
            bal_pos = np.maximum(X["account_balance_usd"].to_numpy(dtype=np.float64), 0.0)
            out["log_account_balance_usd"] = np.log1p(bal_pos)
        if "hours_since_last_txn" in X.columns:
            hrs_pos = np.maximum(X["hours_since_last_txn"].to_numpy(dtype=np.float64), 0.0)
            out["log_hours_since_last_txn"] = np.log1p(hrs_pos)
            out["inv_hours_since_last_txn"] = 1.0 / (hrs_pos + 0.1)
        if "distance_from_home_km" in X.columns:
            dist_pos = np.maximum(X["distance_from_home_km"].to_numpy(dtype=np.float64), 0.0)
            out["log_distance_from_home_km"] = np.log1p(dist_pos)
        if "customer_age" in X.columns:
            age = X["customer_age"].to_numpy(dtype=np.float64)
            out["customer_age_sq"] = (age / 50.0) ** 2
        if "velocity_score" in X.columns:
            vel = X["velocity_score"].to_numpy(dtype=np.float64)
            out["velocity_score_sq"] = (vel / 20.0) ** 2
        if "merchant_risk_score" in X.columns:
            mrisk = X["merchant_risk_score"].to_numpy(dtype=np.float64)
            out["merchant_risk_score_sq"] = (mrisk / 35.0) ** 2
        if "cvv_retry_count" in X.columns:
            cvv = X["cvv_retry_count"].to_numpy(dtype=np.float64)
            out["cvv_retry_eq1"] = (cvv == 1).astype(np.float64)
            out["cvv_retry_ge2"] = (cvv >= 2).astype(np.float64)
        if "prior_disputes" in X.columns:
            disputes = X["prior_disputes"].to_numpy(dtype=np.float64)
            out["has_prior_disputes"] = (disputes >= 1).astype(np.float64)
        if "time_of_day_hour" in X.columns:
            hour = X["time_of_day_hour"].to_numpy(dtype=np.float64)
            out["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
            out["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
        return out

    def _apply_fe2(self, X: pd.DataFrame) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {}
        if "amount_usd" in X.columns and "account_balance_usd" in X.columns:
            amt = X["amount_usd"].to_numpy(dtype=np.float64)
            amt_pos = np.maximum(amt, 0.0)
            bal_pos = np.maximum(X["account_balance_usd"].to_numpy(dtype=np.float64), 0.0)
            out["amount_to_balance_ratio"] = amt / (bal_pos + 1.0)
            out["log_amount_to_balance"] = np.log1p(amt_pos) - np.log1p(bal_pos)
        if "txn_count_last_24h" in X.columns and "hours_since_last_txn" in X.columns:
            txn24 = X["txn_count_last_24h"].to_numpy(dtype=np.float64)
            hrs_pos = np.maximum(X["hours_since_last_txn"].to_numpy(dtype=np.float64), 0.0)
            out["txn_velocity_ratio"] = txn24 / (hrs_pos + 0.1)
        if "distance_from_home_km" in X.columns and "hours_since_last_txn" in X.columns:
            dist = X["distance_from_home_km"].to_numpy(dtype=np.float64)
            hrs_pos = np.maximum(X["hours_since_last_txn"].to_numpy(dtype=np.float64), 0.0)
            out["distance_per_hour"] = dist / (hrs_pos + 0.5)
        if (
            self.merch_amt_median_ is not None
            and "merchant_category" in X.columns
            and "amount_usd" in X.columns
        ):
            cats_str = X["merchant_category"].astype(str)
            mapped_med = (
                cats_str.map(self.merch_amt_median_)
                .fillna(self.global_amt_median_)
                .to_numpy(dtype=np.float64)
            )
            mapped_mean = (
                cats_str.map(self.merch_log_amt_mean_)
                .fillna(self.global_log_amt_mean_)
                .to_numpy(dtype=np.float64)
            )
            mapped_std = (
                cats_str.map(self.merch_log_amt_std_)
                .fillna(self.global_log_amt_std_)
                .to_numpy(dtype=np.float64)
            )
            amt = X["amount_usd"].to_numpy(dtype=np.float64)
            log_amt = np.log1p(np.maximum(amt, 0.0))
            out["amount_to_merch_median"] = amt / (mapped_med + 1.0)
            out["log_amount_merch_zscore"] = (log_amt - mapped_mean) / (mapped_std + 1e-6)
        return out

    def _apply_fe3(self, X: pd.DataFrame) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {}
        present_risk_cols = [c for c in BOOL_FEATURES if c in X.columns]
        total_risk_flags: Optional[np.ndarray] = None

        if present_risk_cols:
            total_risk_flags = np.zeros(len(X), dtype=np.float64)
            for col in present_risk_cols:
                total_risk_flags += X[col].to_numpy(dtype=np.float64)
            out["total_risk_flags"] = total_risk_flags
            out["has_any_risk_flag"] = (total_risk_flags >= 1.0).astype(np.float64)
            out["has_multi_risk_flags"] = (total_risk_flags >= 2.0).astype(np.float64)
            out["has_3plus_risk_flags"] = (total_risk_flags >= 3.0).astype(np.float64)

        if "auth_method" in X.columns:
            auth_str = X["auth_method"].astype(str)
            is_no_auth = (auth_str == "No Authentication").to_numpy(dtype=np.float64)
            is_strong_auth = auth_str.isin(["Biometric", "PIN"]).to_numpy(dtype=np.float64)
            out["is_no_auth"] = is_no_auth
            out["is_strong_auth"] = is_strong_auth
            if total_risk_flags is not None:
                out["no_auth_x_risk_flags"] = is_no_auth * total_risk_flags
            if "cvv_retry_count" in X.columns:
                cvv = X["cvv_retry_count"].to_numpy(dtype=np.float64)
                out["cvv_retry_x_no_auth"] = cvv * is_no_auth

        if "is_foreign_transaction" in X.columns and "ip_country_mismatch" in X.columns:
            out["foreign_x_ip_mismatch"] = (
                X["is_foreign_transaction"].to_numpy(dtype=np.float64)
                * X["ip_country_mismatch"].to_numpy(dtype=np.float64)
            )
        if "used_vpn" in X.columns and "ip_country_mismatch" in X.columns:
            out["vpn_x_ip_mismatch"] = (
                X["used_vpn"].to_numpy(dtype=np.float64)
                * X["ip_country_mismatch"].to_numpy(dtype=np.float64)
            )
        if "is_ai_generated_scam_attempt" in X.columns and "customer_age" in X.columns:
            scam = X["is_ai_generated_scam_attempt"].to_numpy(dtype=np.float64)
            age = X["customer_age"].to_numpy(dtype=np.float64)
            out["scam_x_customer_age"] = scam * (age / 50.0)
        if "velocity_score" in X.columns and "merchant_risk_score" in X.columns:
            vel = X["velocity_score"].to_numpy(dtype=np.float64)
            mrisk = X["merchant_risk_score"].to_numpy(dtype=np.float64)
            out["velocity_x_merch_risk"] = (vel * mrisk) / 1000.0

        if (
            self.known_merchant_categories_
            and "merchant_category" in X.columns
            and "amount_usd" in X.columns
        ):
            mcc_str = X["merchant_category"].astype(str)
            amt_pos = np.maximum(X["amount_usd"].to_numpy(dtype=np.float64), 0.0)
            centered_log_amt = np.log1p(amt_pos) - self.global_log_amt_center_
            for cat in self.known_merchant_categories_:
                slug = cat.lower().replace(" ", "_")
                is_cat = (mcc_str == cat).to_numpy(dtype=np.float64)
                out[f"mcc_{slug}_x_log_amt"] = is_cat * centered_log_amt

        return out

    def _compute_new_features(self, X: pd.DataFrame) -> Dict[str, np.ndarray]:
        new_cols: Dict[str, np.ndarray] = {}
        if self._use_fe1():
            new_cols.update(self._apply_fe1(X))
        if self._use_fe2():
            new_cols.update(self._apply_fe2(X))
        if self._use_fe3():
            new_cols.update(self._apply_fe3(X))
        return {name: _sanitize_numeric_array(arr) for name, arr in new_cols.items()}

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None):
        self._validate_feature_set()
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
        self.feature_names_in_ = list(X.columns)
        schema_order = NUMERIC_FEATURES + BOOL_FEATURES + CATEGORICAL_FEATURES
        self.schema_columns_ = [c for c in schema_order if c in X.columns]

        self.numeric_medians_: Dict[str, float] = {}
        for col in NUMERIC_FEATURES:
            if col in X.columns:
                arr = _to_float_array(X[col])
                finite = arr[np.isfinite(arr)]
                med = float(np.median(finite)) if finite.size > 0 else 0.0
                self.numeric_medians_[col] = med if np.isfinite(med) else 0.0

        if self._use_fe2():
            self._fit_fe2_stats(X)
        else:
            self.merch_amt_median_ = None
            self.merch_log_amt_mean_ = None
            self.merch_log_amt_std_ = None
            self.global_amt_median_ = 0.0
            self.global_log_amt_mean_ = 0.0
            self.global_log_amt_std_ = 1.0

        if self._use_fe3():
            self._fit_fe3_stats(X)
        else:
            self.known_merchant_categories_ = []
            self.global_log_amt_center_ = 0.0

        if self.feature_set == "baseline":
            self.generated_features_: List[str] = []
        else:
            empty_clean = self._clean_base(X.iloc[:0])
            self.generated_features_ = list(self._compute_new_features(empty_clean).keys())
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "feature_names_in_")
        base_df = self._clean_base(X)
        if self.feature_set == "baseline":
            return base_df

        new_cols = self._compute_new_features(base_df)
        if not new_cols:
            return base_df
        new_df = pd.DataFrame(new_cols, index=base_df.index)
        return pd.concat([base_df, new_df], axis=1)


def build_pipeline(
    c: float = 0.3,
    max_iter: int = 1000,
    random_state: int = 42,
    solver: str = "lbfgs",
    class_weight: Optional[str | dict] = None,
    feature_set: str = "fe_all",
) -> Pipeline:
    """Khởi tạo pipeline FE, tiền xử lý và Logistic Regression mới, chưa fit."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), make_column_selector(dtype_include=np.number)),
            ("boolean", StandardScaler(), BOOL_FEATURES),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )

    classifier = LogisticRegression(
        C=c,
        max_iter=max_iter,
        random_state=random_state,
        solver=solver,
        class_weight=class_weight,
    )

    return Pipeline(
        steps=[
            ("features", LogisticFeatureEngineer(feature_set=feature_set)),
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )
