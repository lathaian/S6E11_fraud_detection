"""Kiểm thử pipeline Logistic Regression (baseline và Spline-GAM v2)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from src.models.logistic_v2 import (
    BOOL_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    LogFrequencyEncoder,
    build_pipeline,
)
from src.registry import get_model


def _make_sample_df(n_rows: int = 320, seed: int = 42) -> tuple[pd.DataFrame, pd.Series]:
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


@pytest.mark.parametrize("use_fe", [False, True])
def test_pipeline_factory_unfitted_and_clonable(use_fe):
    p1 = build_pipeline(use_fe=use_fe)
    p2 = build_pipeline(use_fe=use_fe)
    assert p1 is not p2
    assert clone(p1) is not p1
    with pytest.raises(NotFittedError):
        check_is_fitted(p1)


def test_log_frequency_encoder_no_leakage_and_unseen():
    enc = LogFrequencyEncoder(["merchant_category", "amount_usd"])
    assert clone(enc) is not enc
    with pytest.raises(NotFittedError):
        check_is_fitted(enc)

    X_train = pd.DataFrame({"merchant_category": ["A", "A", "B"], "amount_usd": [10.0, 10.0, 20.0]})
    X_val = pd.DataFrame({"merchant_category": ["A", "NewCat"], "amount_usd": [10.0, 999.0]})

    enc.fit(X_train)
    assert enc.maps_["merchant_category"]["A"] == 2
    assert "NewCat" not in enc.maps_["merchant_category"]

    transformed = enc.transform(X_val)
    assert transformed.shape == (2, 2)
    assert transformed[0, 0] == pytest.approx(np.log1p(2))
    assert transformed[1, 0] == pytest.approx(0.0)
    assert transformed[1, 1] == pytest.approx(0.0)
    assert "NewCat" not in enc.maps_["merchant_category"]


@pytest.mark.parametrize("use_fe", [False, True])
def test_pipeline_fit_predict_and_unseen_categories(use_fe):
    X_train, y_train = _make_sample_df(320, seed=11)
    X_val, _ = _make_sample_df(12, seed=99)
    X_val.loc[0, "merchant_category"] = "UnseenCategory"
    X_val.loc[1, "auth_method"] = "UnseenAuth"
    X_val.loc[2, "day_of_week"] = 9.0

    pipe = build_pipeline(use_fe=use_fe)
    pipe.fit(X_train, y_train)
    probs = pipe.predict_proba(X_val)

    assert probs.shape == (12, 2)
    assert np.isfinite(probs).all()
    assert ((probs >= 0.0) & (probs <= 1.0)).all()


@pytest.mark.parametrize("config", ["baseline", "tuned"])
def test_registry_logistic_configs_compatible(config):
    X, y = _make_sample_df(320, seed=7)
    pipe = get_model("logistic_v2").build(config)
    pipe.fit(X, y)
    probs = pipe.predict_proba(X.iloc[:6])
    assert probs.shape == (6, 2)
    assert np.isfinite(probs).all()


def test_v2_tree_preprocessor_and_logit_weights():
    from scripts.run_v2_logit_ensemble import (
        TREE_TE_COLUMNS,
        build_tree_frame,
        build_tree_preprocessor,
        optimize_logit_weights,
    )

    X_train, y_train = _make_sample_df(120, seed=1)
    X_val, _ = _make_sample_df(20, seed=2)
    X_val.loc[0, "merchant_category"] = "UnseenMerchant"

    fe_tr = build_tree_frame(X_train)
    fe_va = build_tree_frame(X_val)
    assert "k_velocity_score" not in TREE_TE_COLUMNS
    assert "k_merchant_risk_score" not in TREE_TE_COLUMNS

    prep = build_tree_preprocessor()
    Z_tr = prep.fit_transform(fe_tr, y_train)
    Z_va = prep.transform(fe_va)
    assert Z_tr.shape[1] == Z_va.shape[1]
    assert np.isfinite(Z_tr).all()
    assert np.isfinite(Z_va).all()

    rng = np.random.default_rng(0)
    y_bin = rng.integers(0, 2, size=500)
    oof_logits = {
        "m1": (y_bin - 0.5) * 2.0 + rng.normal(0, 0.5, size=500),
        "m2": rng.normal(0, 1.0, size=500),
    }
    weights = optimize_logit_weights(oof_logits, y_bin, ["m1", "m2"], seed=42)
    assert abs(sum(weights.values()) - 1.0) < 1e-6
    assert weights["m1"] > weights["m2"]
