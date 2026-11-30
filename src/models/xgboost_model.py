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

TUNED_PARAMS: dict[str, Any] = {}
TUNED_USE_FE = False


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
