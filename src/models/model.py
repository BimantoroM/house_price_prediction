from typing import Any
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge


def build_model(model_config: dict[str, Any]):
    model_type = str(model_config.get("type", "ridge")).lower()

    if model_type == "ridge":
        return Ridge(alpha=float(model_config.get("alpha", 10.0)))

    if model_type == "random_forest":
        n_estimators = int(model_config.get("n_estimators") or 200)
        max_depth = int(model_config.get("max_depth") or 8)
        return RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42,
            n_jobs=-1,
        )

    if model_type == "gradient_boosting":
        n_estimators = int(model_config.get("n_estimators") or 200)
        max_depth = int(model_config.get("max_depth") or 4)
        return GradientBoostingRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42,
        )

    raise ValueError(f"Tipe model tidak didukung: {model_type}")