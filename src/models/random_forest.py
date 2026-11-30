"""Thành viên B — Random Forest baseline với các feature gốc."""

from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from src.features import feature_step

# random_state điều khiển tính ngẫu nhiên của rừng, độc lập với seed của holdout.
BASELINE_PARAMS = dict(
    n_estimators=100,
    max_depth=14,
    min_samples_split=2,
    min_samples_leaf=10,
    max_features="sqrt",
    random_state=42,
    n_jobs=4,
)

# RandomizedSearchCV, 20 cấu hình x 3-fold trên 30% train (OOF 5-fold 0.93460).
TUNED_PARAMS: dict[str, Any] = dict(
    n_estimators=328,
    max_depth=None,
    min_samples_leaf=97,
    max_features=0.18354778965589685,
    max_samples=0.7934434683002587,
)
TUNED_USE_FE = False

_NON_FEATURE_COLUMNS = {"id", "is_fraud"}


def _numeric_boolean_columns(X: pd.DataFrame) -> list[str]:
    """Chọn cột số và cờ boolean từ kiểu dữ liệu lúc fit."""
    return [
        name
        for name, dtype in X.dtypes.items()
        if name not in _NON_FEATURE_COLUMNS
        and (is_numeric_dtype(dtype) or is_bool_dtype(dtype))
    ]


def _categorical_columns(X: pd.DataFrame) -> list[str]:
    """Chọn cột phân loại còn lại từ schema của loader."""
    return [
        name
        for name, dtype in X.dtypes.items()
        if name not in _NON_FEATURE_COLUMNS
        and not (is_numeric_dtype(dtype) or is_bool_dtype(dtype))
    ]


def _to_float32(X: pd.DataFrame) -> np.ndarray:
    """Đổi boolean thành 0/1 và đưa cột số về kiểu mà cây sử dụng."""
    return X.to_numpy(dtype=np.float32, na_value=np.nan)


def build_pipeline(use_fe: bool = False, **model_params: Any) -> Pipeline:
    """Trả pipeline mới, chưa fit, với tham số có thể ghi đè từ BASELINE_PARAMS."""
    preprocessor = ColumnTransformer(
        transformers=[
            # Cây tách theo ngưỡng nên các cột số không cần scaling.
            (
                "numeric_boolean",
                FunctionTransformer(_to_float32, feature_names_out="one-to-one"),
                _numeric_boolean_columns,
            ),
            # EDA cho thấy 35 mức phân loại, phù hợp với ma trận dense float32.
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32),
                _categorical_columns,
            ),
        ],
        remainder="drop",
    )
    classifier = RandomForestClassifier(**{**BASELINE_PARAMS, **model_params})
    steps = [("features", feature_step())] if use_fe else []
    steps += [("preprocess", preprocessor), ("classifier", classifier)]
    return Pipeline(steps)
