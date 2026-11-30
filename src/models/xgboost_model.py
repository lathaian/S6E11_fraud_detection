"""XGBoost pipeline: one-hot categorical, numeric/boolean giữ nguyên."""

from typing import Any

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder
from xgboost import XGBClassifier

from src.features import feature_step
from src.models.random_forest import _categorical_columns, _numeric_boolean_columns, _to_float32

BASELINE_PARAMS = dict(
    n_estimators=600,
    learning_rate=0.05,
    max_depth=4,
    min_child_weight=1.0,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    tree_method="hist",
    eval_metric="auc",
    random_state=42,
    n_jobs=-1,
)

# Từ scripts.tune, 20 cấu hình x 3-fold trên 30% train.
TUNED_PARAMS: dict[str, Any] = dict(
    n_estimators=1386,
    learning_rate=0.0427,
    max_depth=2,
    min_child_weight=1.04,
    subsample=0.883,
    colsample_bytree=0.508,
    reg_lambda=7.52,
)
TUNED_USE_FE = True

# Vòng tune 2 (cây 1 tầng), thành viên thứ hai của ensemble: --config depth1.
DEPTH1_PARAMS: dict[str, Any] = dict(
    n_estimators=3198,
    learning_rate=0.078,
    max_depth=1,
    min_child_weight=0.76,
    subsample=0.878,
    colsample_bytree=0.886,
    reg_lambda=6.05,
)
DEPTH1_USE_FE = True


def build_pipeline(use_fe: bool = False, **model_params: Any) -> Pipeline:
    """Trả Pipeline mới, chưa fit; `model_params` ghi đè BASELINE_PARAMS."""
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric_boolean",
                FunctionTransformer(_to_float32, feature_names_out="one-to-one"),
                _numeric_boolean_columns,
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32),
                _categorical_columns,
            ),
        ],
        remainder="drop",
    )
    classifier = XGBClassifier(**{**BASELINE_PARAMS, **model_params})
    steps = [("features", feature_step())] if use_fe else []
    steps += [("preprocess", preprocessor), ("classifier", classifier)]
    return Pipeline(steps)
