"""Thành viên C — HistGradientBoostingClassifier.

Cấu trúc theo docs/MODEL_GUIDE.md: Pipeline([("preprocess", preprocessor),
("classifier", classifier)]); không fit trong hàm factory.

Quyết định của C về category:
- `preprocessor` đổi cột chữ sang kiểu pandas `category`. Bước này KHÔNG học gì từ
  dữ liệu nên không gây leakage dù đặt trong Pipeline.
- `classifier` dùng categorical_features="from_dtype": HistGradientBoosting tự học
  danh mục trên tập training trong fit, không cần one-hot; giá trị lạ lúc dự đoán
  được coi như missing, không gây lỗi.
- Cột số và boolean giữ nguyên (cây không cần scale, chịu được NaN).
- Giới hạn: mỗi cột category tối đa max_bins (mặc định 255) mức; nhiều hơn thì
  sklearn báo lỗi, khi đó gộp nhóm hiếm và ghi lại trong PR.
- Không bỏ is_ai_generated_scam_attempt (README yêu cầu điều tra trước).

Không fit hay đọc CSV ở cấp module.
"""
from __future__ import annotations

import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.features import feature_step
from src.features_encoding import ENCODING_GROUPS, encoding_step, tree_preprocessor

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


# RandomizedSearchCV, 20 cấu hình x 3-fold trên 30% train (OOF 5-fold 0.94610).
TUNED_PARAMS: dict = dict(
    learning_rate=0.049572913069962324,
    max_iter=473,
    max_leaf_nodes=10,
    min_samples_leaf=108,
    l2_regularization=0.5262961031076743,
)
TUNED_USE_FE = False

# scripts.tune --use-enc --n-iter 20 (OOF 5-fold 0.94772).
ENC_PARAMS = dict(
    encoding=ENCODING_GROUPS,
    l2_regularization=13.534621231243996,
    learning_rate=0.05703130469840032,
    max_iter=1651,
    max_leaf_nodes=2,
    min_samples_leaf=287,
)
ENC_USE_FE = False


def _strings_to_category(X: pd.DataFrame) -> pd.DataFrame:
    """Đổi cột không phải số/boolean sang `category`; không học gì từ dữ liệu."""
    X = X.copy()
    for column in X.columns:
        dtype = X[column].dtype
        if not is_numeric_dtype(dtype) and not is_bool_dtype(dtype):
            X[column] = X[column].astype("category")
    return X


def build_pipeline(use_fe: bool = False, encoding: tuple = (), **model_params) -> Pipeline:
    """Trả Pipeline mới, chưa fit, có fit() và predict_proba().

    `model_params` ghi đè BASELINE_PARAMS, ví dụ
    build_pipeline(learning_rate=0.05, max_iter=500).
    encoding: nhóm trong ENCODING_GROUPS (src/features_encoding.py).
    """
    preprocessor = FunctionTransformer(_strings_to_category, validate=False)
    classifier = HistGradientBoostingClassifier(**{**BASELINE_PARAMS, **model_params})
    steps = [("features", feature_step())] if use_fe else []
    if encoding:
        steps.append(("encoding", encoding_step(encoding)))
        preprocessor = tree_preprocessor(encoding)
    steps += [("preprocess", preprocessor), ("classifier", classifier)]
    return Pipeline(steps)