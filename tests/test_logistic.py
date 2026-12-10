"""Kiểm thử pipeline Logistic Regression, Feature Engineering và chống leakage."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from src.experiment import run_experiment
from src.models.logistic import (
    BOOL_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    VALID_FEATURE_SETS,
    LogisticFeatureEngineer,
    build_pipeline,
)


def _make_sample_df(n_rows: int = 24, seed: int = 42) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    data = {}
    for col in NUMERIC_FEATURES:
        if col == "time_of_day_hour":
            data[col] = rng.integers(0, 24, size=n_rows).astype(float)
        elif col == "day_of_week":
            data[col] = rng.integers(0, 7, size=n_rows).astype(float)
        elif col in {"cvv_retry_count", "prior_disputes", "txn_count_last_24h"}:
            data[col] = rng.integers(0, 5, size=n_rows).astype(float)
        else:
            data[col] = rng.uniform(1.0, 500.0, size=n_rows)

    for col in BOOL_FEATURES:
        data[col] = rng.choice([True, False], size=n_rows)

    cat_choices = {
        "merchant_category": ["Groceries", "Online Retail", "Streaming"],
        "card_type": ["Visa", "Mastercard"],
        "auth_method": ["No Authentication", "OTP", "Biometric"],
        "channel": ["Online", "POS"],
        "device_type": ["Mobile", "Desktop"],
    }
    for col in CATEGORICAL_FEATURES:
        data[col] = rng.choice(cat_choices[col], size=n_rows)

    X = pd.DataFrame(data)
    y = pd.Series([0, 1] * (n_rows // 2), name="is_fraud")
    return X, y


@pytest.mark.parametrize("feature_set", VALID_FEATURE_SETS)
def test_factory_contract_all_feature_sets(feature_set):
    p1 = build_pipeline(feature_set=feature_set)
    p2 = build_pipeline(feature_set=feature_set)
    assert p1 is not p2
    cloned = clone(p1)
    assert cloned is not p1
    with pytest.raises(NotFittedError):
        check_is_fitted(p1)


def test_invalid_feature_set_raises():
    fe = LogisticFeatureEngineer(feature_set="unknown_set")
    X, _ = _make_sample_df(10)
    with pytest.raises(ValueError):
        fe.fit(X)


def test_fe_learns_stats_from_train_only_no_leakage():
    X_train, _ = _make_sample_df(20, seed=7)
    X_train["merchant_category"] = ["Groceries"] * 10 + ["Streaming"] * 10
    X_train.loc[X_train["merchant_category"] == "Groceries", "amount_usd"] = 100.0
    X_train.loc[X_train["merchant_category"] == "Streaming", "amount_usd"] = 50.0

    X_val, _ = _make_sample_df(8, seed=99)
    X_val["merchant_category"] = ["Groceries"] * 4 + ["UnseenMerchant"] * 4
    X_val["amount_usd"] = 999999.0

    fe = LogisticFeatureEngineer(feature_set="fe_all")
    fe.fit(X_train)

    assert fe.merch_amt_median_["Groceries"] == pytest.approx(100.0)
    assert fe.merch_amt_median_["Streaming"] == pytest.approx(50.0)
    assert fe.known_merchant_categories_ == ["Groceries", "Streaming"]

    X_val_t = fe.transform(X_val)
    assert fe.merch_amt_median_["Groceries"] == pytest.approx(100.0)
    assert "UnseenMerchant" not in fe.known_merchant_categories_
    assert X_val_t["amount_to_merch_median"].iloc[0] == pytest.approx(999999.0 / 101.0)
    assert np.isfinite(X_val_t.select_dtypes(include=np.number).to_numpy()).all()


def test_handles_missing_values_and_unseen_categories():
    X_train, y_train = _make_sample_df(24, seed=11)
    X_val, _ = _make_sample_df(6, seed=12)

    X_val.loc[0, "amount_usd"] = np.nan
    X_val.loc[1, "hours_since_last_txn"] = np.nan
    X_val.loc[2, "merchant_category"] = None
    X_val.loc[3, "merchant_category"] = "BrandNewCategory"
    X_val["is_foreign_transaction"] = pd.Series([True, None, False, True, False, None], dtype="object")

    pipe = build_pipeline(feature_set="fe_all")
    pipe.fit(X_train, y_train)
    probs = pipe.predict_proba(X_val)

    assert probs.shape == (6, 2)
    assert np.isfinite(probs).all()
    assert ((probs >= 0.0) & (probs <= 1.0)).all()


def test_run_experiment_json_serialization_no_nan(tmp_path):
    X, y = _make_sample_df(40, seed=5)
    train_idx = np.arange(0, 30)
    val_idx = np.arange(30, 40)
    out_path = tmp_path / "logistic_fe_test.json"

    report = run_experiment(
        build_pipeline(feature_set="fe_all", c=1.0),
        X,
        y,
        train_idx,
        val_idx,
        model_name="A_logistic_test",
        seed=42,
        output_path=out_path,
    )

    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert 0.0 <= report["roc_auc"] <= 1.0
    assert loaded["parameters"]["features__feature_set"] == "fe_all"
