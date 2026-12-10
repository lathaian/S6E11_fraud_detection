import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from scripts.tune import search_space
from src.cv import get_folds, load_run, run_cv
from src.ensemble import blend, evaluate_blends, find_weights, to_rank
from src.features import FE_NUMERIC_COLUMNS, add_features
from src.features_encoding import (ENCODING_GROUPS, FrequencyEncoder, add_encoding_columns,
                                   encoding_transformers, tree_preprocessor)
from src.models.logistic import BOOL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES
from src.models.logistic import build_pipeline as build_logistic
from src.models.logistic_spline import CONTINUOUS_FEATURES, DISCRETE_FEATURES
from src.registry import EXTRA_MODELS, MODELS, get_model, resolve_names

CATEGORY_LEVELS = {
    "merchant_category": ["Groceries", "Gift Cards", "Travel"],
    "card_type": ["Visa", "Amex"],
    "auth_method": ["PIN", "OTP", "No Authentication"],
    "channel": ["Online", "POS"],
    "device_type": ["iPhone", "Windows PC"],
}


def make_frame(n: int, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    data = {}
    for col in NUMERIC_FEATURES:
        data[col] = rng.integers(0, 24, n) if col == "time_of_day_hour" else rng.gamma(2.0, 10.0, n)
    data["cvv_retry_count"] = rng.integers(0, 4, n)
    for col in CATEGORICAL_FEATURES:
        data[col] = rng.choice(CATEGORY_LEVELS[col], n)
    for col in BOOL_FEATURES:
        data[col] = rng.random(n) < 0.2
    X = pd.DataFrame(data)[NUMERIC_FEATURES + CATEGORICAL_FEATURES + BOOL_FEATURES]
    logit = -2.5 + 0.8 * X["cvv_retry_count"] + 1.2 * (X["auth_method"] == "No Authentication")
    y = pd.Series((rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int), name="is_fraud")
    return X, y


@pytest.fixture
def frame():
    return make_frame(400)


def test_add_features_is_row_wise_and_does_not_mutate(frame):
    X, _ = frame
    before = X.copy()
    out = add_features(X)
    pd.testing.assert_frame_equal(X, before)
    assert set(FE_NUMERIC_COLUMNS).issubset(out.columns)
    assert np.isfinite(out[FE_NUMERIC_COLUMNS].to_numpy(dtype=float)).all()
    pd.testing.assert_frame_equal(add_features(X.iloc[:50]), out.iloc[:50])
    assert (out["no_auth"] == (X["auth_method"] == "No Authentication")).all()


def test_folds_are_stratified_partition():
    _, y = make_frame(500)
    folds = get_folds(y, n_splits=5, seed=42)
    val = np.concatenate([va for _, va in folds])
    assert sorted(val.tolist()) == list(range(len(y)))
    for tr, va in folds:
        assert not set(tr) & set(va)
        assert abs(y.iloc[va].mean() - y.mean()) < 0.05
    again = get_folds(y, n_splits=5, seed=42)
    assert all(np.array_equal(a[1], b[1]) for a, b in zip(folds, again))


def test_resolve_names():
    assert resolve_names(["all"]) == list(MODELS)
    with pytest.raises(ValueError):
        resolve_names(["unknown"])


@pytest.mark.parametrize("name", list(MODELS))
@pytest.mark.parametrize("use_fe", [False, True])
def test_registry_models_fit_and_predict(name, use_fe, frame):
    X, y = frame
    overrides = {"use_fe": use_fe}
    if name in {"random_forest", "xgboost"}:
        overrides["n_estimators"] = 20
    if name == "boosting":
        overrides["max_iter"] = 20
    model = get_model(name).build("baseline", **overrides).fit(X, y)
    proba = model.predict_proba(X.iloc[:10])
    assert proba.shape == (10, 2)
    assert get_model(name).build("tuned") is not None


def test_depth1_config_only_for_declaring_models():
    pipe = get_model("xgboost").build("depth1")
    assert pipe.named_steps["classifier"].get_params()["max_depth"] == 1
    assert "features" in pipe.named_steps
    with pytest.raises(ValueError):
        get_model("logistic").build("depth1")


def test_logistic_spline_is_opt_in_and_fits(frame):
    X, y = frame
    assert "logistic_spline" not in resolve_names(["all"])
    assert resolve_names(["logistic_spline"]) == ["logistic_spline"]
    assert sorted(CONTINUOUS_FEATURES + DISCRETE_FEATURES) == sorted(NUMERIC_FEATURES)
    model = get_model("logistic_spline").build("tuned").fit(X, y)
    assert model.predict_proba(X.iloc[:10]).shape == (10, 2)
    assert model.named_steps["preprocess"].get_params()["continuous__spline__n_knots"] == 39
    with pytest.raises(ValueError):
        get_model("logistic_spline").build("baseline", use_fe=True)


def test_logistic_defaults_to_baseline():
    pipe = get_model("logistic").build("baseline")
    assert pipe.named_steps["features"].feature_set == "baseline"
    assert pipe.named_steps["classifier"].C == 1.0
    assert build_logistic(feature_set="fe_all", c=0.1).named_steps["classifier"].C == 0.1
    with pytest.raises(ValueError):
        build_logistic(use_fe=True, feature_set="fe_all")
    with pytest.raises(ValueError):
        build_logistic(c=0.1, C=0.2)


@pytest.mark.parametrize("name", [*MODELS, *EXTRA_MODELS])
def test_tune_search_space_matches_pipeline(name):
    spec = get_model(name)
    space = search_space(spec.build("baseline"), spec.search_space)
    assert len(space) == len(spec.search_space)  # không tham số nào bị gõ sai tên


def test_tune_search_space_skips_feature_set_with_shared_fe():
    spec = get_model("logistic")
    space = search_space(spec.build("baseline", use_fe=True), spec.search_space)
    assert set(space) == {"classifier__C", "classifier__class_weight"}


def test_frequency_encoder_counts_come_from_fit_data_only():
    encoder = FrequencyEncoder().fit(pd.DataFrame({"a": ["x", "x", "y"]}))
    out = encoder.transform(pd.DataFrame({"a": ["x", "y", "unseen"]}))
    np.testing.assert_allclose(out[:, 0], np.log1p([2, 1, 0]))


def test_encoding_columns_are_row_wise_and_validated(frame):
    X, _ = frame
    before = X.copy()
    out = add_encoding_columns(X)
    pd.testing.assert_frame_equal(X, before)
    pd.testing.assert_frame_equal(add_encoding_columns(X.iloc[:20]), out.iloc[:20])
    with pytest.raises(ValueError):
        encoding_transformers(("typo",))


def test_target_encoding_is_cross_fitted_on_train():
    X, _ = make_frame(2000)
    y = pd.Series(np.random.default_rng(1).integers(0, 2, len(X)))  # nhãn ngẫu nhiên
    keyed = add_encoding_columns(X, ("te",))
    prep = tree_preprocessor(("te",))
    train_out = prep.fit_transform(keyed, y)
    refit_out = prep.transform(keyed)
    column = prep.output_indices_["te"].start + 5  # val_amount_usd, gần như duy nhất
    assert abs(roc_auc_score(y, train_out[:, column]) - 0.5) < 0.06  # không lộ nhãn
    assert roc_auc_score(y, refit_out[:, column]) > 0.9  # không chia fold thì sẽ lộ


@pytest.mark.parametrize("name", ["xgboost", "boosting", "logistic_spline"])
def test_models_fit_with_encoding(name, frame):
    X, y = frame
    small = {"xgboost": {"n_estimators": 10}, "boosting": {"max_iter": 10}}.get(name, {})
    spec = get_model(name)
    model = spec.build("baseline", encoding=ENCODING_GROUPS, **small).fit(X, y)
    assert model.predict_proba(X.iloc[:10]).shape == (10, 2)
    assert len(search_space(model, spec.enc_search_space)) == len(spec.enc_search_space)


def test_run_cv_saves_and_reloads(tmp_path, frame):
    X, y = frame
    X_test = X.iloc[:30].reset_index(drop=True)
    pipeline = get_model("logistic").build("baseline")
    run = run_cv(pipeline, X, y, X_test, name="lr", n_splits=3, out_dir=tmp_path, verbose=False)
    assert len(run["fold_auc"]) == 3
    assert not np.isnan(run["oof"]).any()
    assert run["test_pred"].shape == (30,)
    assert 0.5 < run["oof_auc"] <= 1.0
    loaded = load_run("lr", tmp_path)
    np.testing.assert_allclose(loaded["oof"], run["oof"])
    with pytest.raises(FileExistsError):
        run_cv(pipeline, X, y, X_test, name="lr", n_splits=3, out_dir=tmp_path, verbose=False)


def test_run_cv_rejects_target_in_features(frame):
    X, y = frame
    with pytest.raises(ValueError):
        run_cv(get_model("logistic").build(), X.assign(is_fraud=y), y, name="bad", out_dir=None)


def test_ensemble_weights_and_blend():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 2000)
    good = y + rng.normal(0, 0.8, len(y))
    noise = rng.normal(0, 1, len(y))
    weights = find_weights({"good": good, "noise": noise}, y)
    assert abs(sum(weights.values()) - 1) < 1e-9
    assert weights["good"] > weights["noise"]
    report = evaluate_blends({"good": good, "noise": noise}, y)
    assert report["optimized_auc"] >= report["equal_weights_auc"] - 1e-9
    mixed = blend({"a": good, "b": noise}, {"a": 1, "b": 0})
    np.testing.assert_allclose(mixed, to_rank(good))
    assert mixed.min() >= 0 and mixed.max() <= 1
