import time
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data.data_loader import load_csv_data
from src.data.data_preprocessor import build_preprocessor, prepare_features_and_target
from src.models.model import build_model
from src.utils.config import load_config
from src.utils.logger import get_logger, log_event


def train_pipeline(config_path: str = "config/config.yaml") -> dict[str, Any]:
    cfg = load_config(config_path)
    log_cfg = cfg.get("logging", {})
    data_cfg = cfg.get("data", {})
    model_cfg = cfg.get("model", {})
    mlflow_cfg = cfg.get("mlflow", {})

    logger = get_logger(
        name="house_price_mlops",
        level=log_cfg.get("level", "INFO"),
        log_file=log_cfg.get("log_file", "logs/app.log"),
    )

    target_col = data_cfg.get("target_column", "SalePrice")
    train_path = data_cfg.get("train_path", "data/raw/train.csv")
    test_size = float(data_cfg.get("test_size", 0.2))
    random_state = int(data_cfg.get("random_state", 42))

    # 1. Load & Preprocess Data
    t0 = time.perf_counter()
    log_event(logger, "preprocessing_started", step="data_loading", train_path=train_path)

    df = load_csv_data(train_path, required_columns=[target_col])
    X, y = prepare_features_and_target(df, target_col=target_col, log_target=True)
    if y is None:
        raise ValueError(f"Target '{target_col}' tidak tersedia untuk training.")

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    preprocessor = build_preprocessor(X_train)
    model = build_model(model_cfg)

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )

    preprocess_ms = round((time.perf_counter() - t0) * 1000, 2)
    log_event(
        logger,
        "preprocessing_completed",
        step="data_preprocessing",
        rows_total=len(df),
        train_rows=len(X_train),
        val_rows=len(X_val),
        duration_ms=preprocess_ms,
    )

    # 2. MLflow Tracking & Training
    mlflow.set_tracking_uri(mlflow_cfg.get("tracking_uri", "mlruns"))
    mlflow.set_experiment(mlflow_cfg.get("experiment_name", "house_price_prediction"))

    t_train = time.perf_counter()
    with mlflow.start_run(run_name=f"{model_cfg.get('type', 'ridge')}_run"):
        log_event(
            logger,
            "training_started",
            step="model_training",
            model_type=model_cfg.get("type", "ridge"),
        )

        mlflow.log_params(
            {
                "model_type": model_cfg.get("type", "ridge"),
                "alpha": model_cfg.get("alpha"),
                "n_estimators": model_cfg.get("n_estimators"),
                "max_depth": model_cfg.get("max_depth"),
                "test_size": test_size,
                "random_state": random_state,
            }
        )

        pipeline.fit(X_train, y_train)

        # Prediksi pada validation set & kembalikan ke skala harga asli (expm1)
        y_val_pred_log = pipeline.predict(X_val)
        y_val_true = np.expm1(y_val)
        y_val_pred = np.clip(np.expm1(y_val_pred_log), a_min=0.0, a_max=None)

        rmse = float(np.sqrt(mean_squared_error(y_val_true, y_val_pred)))
        mae = float(mean_absolute_error(y_val_true, y_val_pred))
        r2 = float(r2_score(y_val_true, y_val_pred))

        metrics = {"rmse": rmse, "mae": mae, "r2": r2}
        mlflow.log_metrics(metrics)

        # Simpan artifact pipeline lokal + log ke MLflow
        artifact_dir = Path("artifacts")
        artifact_dir.mkdir(parents=True, exist_ok=True)
        model_file = artifact_dir / "model_pipeline.joblib"
        joblib.dump(pipeline, model_file)

        mlflow.sklearn.log_model(
            sk_model=pipeline,
            artifact_path=mlflow_cfg.get("artifact_path", "model"),
        )

        train_ms = round((time.perf_counter() - t_train) * 1000, 2)
        log_event(
            logger,
            "training_completed",
            step="model_training",
            model_type=model_cfg.get("type", "ridge"),
            rmse=round(rmse, 2),
            mae=round(mae, 2),
            r2=round(r2, 4),
            duration_ms=train_ms,
        )

    return {"metrics": metrics, "model_path": str(model_file)}


if __name__ == "__main__":
    result = train_pipeline()
    print("Training selesai. Metrik:", result["metrics"])