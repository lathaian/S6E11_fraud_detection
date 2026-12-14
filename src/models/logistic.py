"""Thành viên A — Logistic Regression pipeline. Feature Engineering ở logistic_features.py."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import FE_NUMERIC_COLUMNS, feature_step
from src.models.logistic_features import (
    BOOL_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    VALID_FEATURE_SETS,
    LogisticFeatureEngineer,
)

# Mặc định = baseline; FE bật bằng tham số.
BASELINE_PARAMS = dict(
    C=1.0,
    max_iter=1000,
    random_state=42,
    solver="lbfgs",
)

# C tìm bằng tune, không FE (run logistic_tuned_nofe).
TUNED_PARAMS: dict[str, Any] = dict(C=0.0745934328572655)
TUNED_USE_FE = False


def build_pipeline(
    use_fe: bool = False,
    feature_set: str = "baseline",
    c: Optional[float] = None,
    **model_params: Any,
) -> Pipeline:
    """Khởi tạo pipeline FE, tiền xử lý và Logistic Regression mới, chưa fit.

    feature_set: nhóm FE của A (VALID_FEATURE_SETS). use_fe: FE chung (src/features.py).
    c là tên cũ của C. model_params ghi đè BASELINE_PARAMS.
    """
    if use_fe and feature_set != "baseline":
        raise ValueError("Chỉ chọn một: use_fe (FE chung) hoặc feature_set (FE của A).")
    if c is not None:
        if "C" in model_params:
            raise ValueError("Chỉ truyền C hoặc c, không truyền cả hai.")
        model_params["C"] = c

    if use_fe:
        features = feature_step()
        numeric = NUMERIC_FEATURES + FE_NUMERIC_COLUMNS
    else:
        features = LogisticFeatureEngineer(feature_set=feature_set)
        numeric = make_column_selector(dtype_include=np.number)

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
    return Pipeline(
        steps=[
            ("features", features),
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )
