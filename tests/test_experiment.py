import json

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from src.data_loader import load_data
from src.experiment import run_experiment
from src.split import get_split


class FitRecorder(TransformerMixin, BaseEstimator):
    seen = []

    def fit(self, X, y=None):
        type(self).seen.append(X.index.tolist())
        return self

    def transform(self, X):
        return X


class ReversedClasses(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        self.classes_ = np.array([1, 0])
        return self

    def predict_proba(self, X):
        p = X["signal"].to_numpy()
        return np.column_stack([p, 1 - p])


def test_training_only_fit_clone_and_log(csv_data):
    folder, *_ = csv_data
    X, y, *_ = load_data(folder)
    a, b = get_split(X, y)
    FitRecorder.seen = []
    pipeline = Pipeline([("record", FitRecorder()), ("demo", DummyClassifier())])
    path = folder / "run.json"
    report = run_experiment(pipeline, X, y, a, b, model_name="demo", output_path=path)
    assert FitRecorder.seen == [X.iloc[a].index.tolist()]
    assert set(FitRecorder.seen[0]).isdisjoint(X.iloc[b].index)
    assert not hasattr(pipeline[-1], "classes_")  # Caller không bị fit in-place.
    assert report["roc_auc"] == .5
    assert report["evaluation_set"] == "holdout"
    assert report["fit_seconds"] >= 0
    assert json.loads(path.read_text(encoding="utf-8"))["parameters"]
    with pytest.raises(FileExistsError):
        run_experiment(pipeline, X, y, a, b, model_name="demo", output_path=path)


def test_positive_class_column_discovered():
    y = pd.Series([0, 1] * 30)
    X = pd.DataFrame({"signal": y * .8 + .1})
    a, b = get_split(X, y)
    report = run_experiment(ReversedClasses(), X, y, a, b, model_name="reversed")
    assert report["roc_auc"] == 1.


def test_rejects_leakage_columns_and_misalignment(csv_data):
    folder, *_ = csv_data
    X, y, *_ = load_data(folder)
    a, b = get_split(X, y)
    for column in ("id", "is_fraud"):
        with pytest.raises(ValueError):
            run_experiment(DummyClassifier(), X.assign(**{column: y}), y, a, b, model_name="bad")
    with pytest.raises(ValueError):
        run_experiment(DummyClassifier(), X, y.iloc[::-1], a, b, model_name="bad")


def _check_pipeline_factory(build_pipeline):
    """Chấp nhận TODO; khi đã triển khai, kiểm tra hợp đồng factory chưa fit."""
    assert callable(build_pipeline)
    try:
        pipeline = build_pipeline()
    except NotImplementedError:
        pytest.skip("Model còn ở giai đoạn template; chưa triển khai build_pipeline().")

    another_pipeline = build_pipeline()
    assert another_pipeline is not pipeline, "Factory phải trả instance mới mỗi lần gọi."
    for estimator in (pipeline, another_pipeline):
        assert callable(getattr(estimator, "fit", None)), "Thiếu phương thức fit()."
        assert callable(getattr(estimator, "predict_proba", None)), "Thiếu predict_proba()."
        assert clone(estimator) is not estimator  # Shared runner cần clone được estimator.
        with pytest.raises(NotFittedError):
            check_is_fitted(estimator)


@pytest.mark.parametrize(
    "module", ["logistic", "random_forest", "boosting", "xgboost_model", "logistic_spline"]
)
def test_model_pipeline_factory_contract(module):
    from importlib import import_module
    _check_pipeline_factory(import_module(f"src.models.{module}").build_pipeline)


@pytest.mark.parametrize("as_pipeline", [False, True])
def test_factory_contract_accepts_completed_estimators(as_pipeline):
    # Chỉ kiểm tra hợp đồng bằng dummy; không triển khai/fit model thi đấu.
    def build_demo():
        estimator = DummyClassifier()
        return Pipeline([("demo", estimator)]) if as_pipeline else estimator

    _check_pipeline_factory(build_demo)
