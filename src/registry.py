"""Danh mục model, cấu hình baseline/tuned và không gian tìm kiếm hyperparameter."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from typing import Any

from scipy.stats import loguniform, randint, uniform


@dataclass(frozen=True)
class ModelSpec:
    name: str
    module: str
    owner: str
    search_space: dict[str, Any]

    def _module(self):
        return import_module(self.module)

    def build(self, config: str = "baseline", **overrides: Any):
        """Pipeline mới, chưa fit, theo config "baseline" hoặc "tuned"."""
        mod = self._module()
        if config == "baseline":
            params, use_fe = {}, False
        elif config == "tuned":
            params, use_fe = dict(mod.TUNED_PARAMS), bool(mod.TUNED_USE_FE)
        else:
            raise ValueError(f"config phải là 'baseline' hoặc 'tuned', không phải {config!r}.")
        use_fe = overrides.pop("use_fe", use_fe)
        return mod.build_pipeline(use_fe=use_fe, **{**params, **overrides})

    def describe(self, config: str) -> dict[str, Any]:
        mod = self._module()
        tuned = config == "tuned"
        return {
            "params": {**mod.BASELINE_PARAMS, **(mod.TUNED_PARAMS if tuned else {})},
            "use_fe": bool(mod.TUNED_USE_FE) if tuned else False,
            "is_tuned": bool(mod.TUNED_PARAMS or mod.TUNED_USE_FE) if tuned else False,
        }


MODELS: dict[str, ModelSpec] = {
    "logistic": ModelSpec(
        name="logistic", module="src.models.logistic", owner="A",
        search_space={
            "C": loguniform(1e-3, 10),
            "class_weight": [None, "balanced"],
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
    ),
    "xgboost": ModelSpec(
        name="xgboost", module="src.models.xgboost_model", owner="Leader",
        search_space={
            "n_estimators": randint(300, 1501),
            "learning_rate": loguniform(0.02, 0.12),
            "max_depth": randint(2, 7),
            "min_child_weight": loguniform(0.5, 20),
            "subsample": uniform(0.6, 0.4),
            "colsample_bytree": uniform(0.5, 0.5),
            "reg_lambda": loguniform(0.1, 20),
        },
    ),
}


def get_model(name: str) -> ModelSpec:
    if name not in MODELS:
        raise ValueError(f"Model không tồn tại: {name!r}. Chọn một trong {sorted(MODELS)}.")
    return MODELS[name]


def resolve_names(names: list[str]) -> list[str]:
    if names == ["all"]:
        return list(MODELS)
    return [get_model(n).name for n in names]
