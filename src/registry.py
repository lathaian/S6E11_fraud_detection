"""Danh mục model, cấu hình baseline/tuned và không gian tìm kiếm hyperparameter."""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib import import_module
from typing import Any

from scipy.stats import loguniform, randint, uniform

from src.models.logistic_features import VALID_FEATURE_SETS


CONFIGS = ("baseline", "tuned", "depth1", "enc")


@dataclass(frozen=True)
class ModelSpec:
    name: str
    module: str
    owner: str
    search_space: dict[str, Any]
    # Vùng tìm khi bật encoding (scripts.tune --use-enc).
    enc_search_space: dict[str, Any] = field(default_factory=dict)

    def _module(self):
        return import_module(self.module)

    def build(self, config: str = "baseline", **overrides: Any):
        """Pipeline mới, chưa fit, theo config trong CONFIGS."""
        params, use_fe = self._config(config)
        use_fe = overrides.pop("use_fe", use_fe)
        return self._module().build_pipeline(use_fe=use_fe, **{**params, **overrides})

    def describe(self, config: str) -> dict[str, Any]:
        params, use_fe = self._config(config)
        return {
            "params": {**self._module().BASELINE_PARAMS, **params},
            "use_fe": use_fe,
            "is_tuned": bool(params or use_fe),
        }

    def _config(self, config: str) -> tuple[dict[str, Any], bool]:
        """(tham số ghi đè baseline, use_fe). "depth1", "enc" chỉ model khai báo mới có."""
        if config not in CONFIGS:
            raise ValueError(f"config phải thuộc {CONFIGS}, không phải {config!r}.")
        if config == "baseline":
            return {}, False
        mod, prefix = self._module(), config.upper()
        if not hasattr(mod, f"{prefix}_PARAMS"):
            raise ValueError(f"Model {self.name!r} không có config {config!r}.")
        return dict(getattr(mod, f"{prefix}_PARAMS")), bool(getattr(mod, f"{prefix}_USE_FE"))


MODELS: dict[str, ModelSpec] = {
    "logistic": ModelSpec(
        name="logistic", module="src.models.logistic", owner="A",
        search_space={
            "C": loguniform(1e-3, 100),
            "class_weight": [None, "balanced"],
            # Bỏ qua khi --use-fe (FE chung).
            "features__feature_set": list(VALID_FEATURE_SETS),
        },
    ),
    "random_forest": ModelSpec(
        name="random_forest", module="src.models.random_forest", owner="B",
        search_space={
            "n_estimators": randint(200, 501),
            "max_depth": [10, 14, 18, 24, None],
            "min_samples_leaf": randint(10, 201),
            "max_features": uniform(0.15, 0.45),
            "max_samples": uniform(0.3, 0.5),
        },
    ),
    "boosting": ModelSpec(
        name="boosting", module="src.models.boosting", owner="C",
        search_space={
            "learning_rate": loguniform(0.02, 0.15),
            "max_iter": randint(200, 1201),
            "max_leaf_nodes": randint(7, 48),
            "min_samples_leaf": randint(20, 501),
            "l2_regularization": loguniform(1e-3, 10),
        },
        enc_search_space={
            "learning_rate": loguniform(0.02, 0.1),
            "max_iter": randint(600, 2001),
            "max_leaf_nodes": [2, 3, 4, 6, 8, 12],
            "min_samples_leaf": randint(20, 301),
            "l2_regularization": loguniform(0.1, 20),
        },
    ),
    "xgboost": ModelSpec(
        name="xgboost", module="src.models.xgboost_model", owner="Leader",
        search_space={
            # Vòng 2: tập trung vào cây nông, nhiều cây hơn.
            "n_estimators": randint(1000, 4001),
            "learning_rate": loguniform(0.02, 0.15),
            "max_depth": randint(1, 4),
            "min_child_weight": loguniform(0.5, 20),
            "subsample": uniform(0.6, 0.4),
            "colsample_bytree": uniform(0.3, 0.7),
            "reg_lambda": loguniform(0.5, 50),
        },
        enc_search_space={
            "n_estimators": randint(800, 2501),
            "learning_rate": loguniform(0.02, 0.08),
            "max_depth": randint(1, 4),
            "min_child_weight": loguniform(0.5, 20),
            "subsample": uniform(0.6, 0.4),
            "colsample_bytree": uniform(0.3, 0.5),
            "reg_lambda": loguniform(1, 50),
            "max_bin": [256, 1024],
        },
    ),
}


# Thử nghiệm thêm: không nằm trong "all", chỉ chạy khi gọi đích danh.
EXTRA_MODELS: dict[str, ModelSpec] = {
    "logistic_v2": ModelSpec(
        name="logistic_v2", module="src.models.logistic_v2", owner="A",
        search_space={"C": loguniform(1e-3, 100)},
    ),
    "logistic_spline": ModelSpec(
        name="logistic_spline", module="src.models.logistic_spline", owner="Leader",
        search_space={
            "C": loguniform(1e-3, 100),
            "class_weight": [None, "balanced"],
            "preprocess__continuous__spline__n_knots": randint(5, 61),
            "preprocess__continuous__spline__degree": [1, 2, 3],
            "preprocess__continuous__spline__knots": ["uniform", "quantile"],
        },
        enc_search_space={
            "C": loguniform(1e-3, 10),
            "preprocess__continuous__spline__n_knots": randint(8, 41),
        },
    ),
}


def get_model(name: str) -> ModelSpec:
    known = {**MODELS, **EXTRA_MODELS}
    if name not in known:
        raise ValueError(f"Model không tồn tại: {name!r}. Chọn một trong {sorted(known)}.")
    return known[name]


def resolve_names(names: list[str]) -> list[str]:
    if names == ["all"]:
        return list(MODELS)
    return [get_model(n).name for n in names]
