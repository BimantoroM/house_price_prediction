import os
try:
    import resource  # hanya ada di Linux/macOS
except ImportError:
    resource = None
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field
from pathlib import Path
from fastapi.responses import FileResponse

from src.utils.config import load_config
from src.utils.logger import get_logger, log_event

cfg = load_config("config/config.yaml")
log_cfg = cfg.get("logging", {})
logger = get_logger(
    name="house_price_api",
    level=log_cfg.get("level", "INFO"),
    log_file=log_cfg.get("log_file", "logs/app.log"),
)

MODEL_PATH = os.getenv("MODEL_PATH", "artifacts/model_pipeline.joblib")

app = FastAPI(
    title="House Price Prediction API",
    description="API inferensi harga rumah berbasis MLflow & scikit-learn pipeline.",
    version="1.0.0",
)


class HouseFeatures(BaseModel):
    model_config = ConfigDict(extra="allow")

    GrLivArea: float | None = Field(default=None, ge=0)
    OverallQual: int | None = Field(default=None, ge=1, le=10)
    YearBuilt: int | None = Field(default=None, ge=1800, le=2100)
    Neighborhood: str | None = Field(default=None)


class PredictRequest(BaseModel):
    instances: list[HouseFeatures] = Field(
        ...,
        min_length=1,
        description="Daftar objek fitur rumah untuk diprediksi.",
    )


class PredictionItem(BaseModel):
    index: int
    predicted_sale_price: float


class PredictResponse(BaseModel):
    model_path: str
    count: int
    latency_ms: float
    predictions: list[PredictionItem]


def _get_system_metrics(latency_ms: float, row_count: int) -> dict[str, Any]:
    rss_mb = None
    if resource is not None:
        rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 2)
    load_1m = None
    try:
        load_1m = round(os.getloadavg()[0], 2)
    except (OSError, AttributeError):
        load_1m = None

    return {
        "step": "inference_serving",
        "rows_processed": row_count,
        "latency_ms": latency_ms,
        "peak_memory_mb": rss_mb,
        "load_avg_1m": load_1m,
    }


def _load_pipeline(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model pipeline tidak ditemukan di '{path}'.")
    return joblib.load(path)


@app.on_event("startup")
def startup_event() -> None:
    t0 = time.perf_counter()
    try:
        app.state.pipeline = _load_pipeline(MODEL_PATH)
        app.state.model_error = None
        load_ms = round((time.perf_counter() - t0) * 1000, 2)
        log_event(
            logger,
            "model_loaded",
            step="api_startup",
            model_path=MODEL_PATH,
            duration_ms=load_ms,
        )
    except Exception as exc:
        app.state.pipeline = None
        app.state.model_error = str(exc)
        log_event(
            logger,
            "model_load_failed",
            step="api_startup",
            model_path=MODEL_PATH,
            error=str(exc),
        )


@app.get("/health")
def health_check() -> dict[str, Any]:
    model_ready = getattr(app.state, "pipeline", None) is not None
    return {
        "status": "ok" if model_ready else "degraded",
        "model_loaded": model_ready,
        "model_path": MODEL_PATH,
        "detail": getattr(app.state, "model_error", None),
    }


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest, request: Request) -> PredictResponse:
    t_start = time.perf_counter()
    client_host = request.client.host if request.client else "unknown"

    log_event(
        logger,
        "prediction_request_received",
        step="inference_serving",
        client=client_host,
        instances_count=len(payload.instances),
    )

    pipeline = getattr(app.state, "pipeline", None)
    if pipeline is None:
        try:
            pipeline = _load_pipeline(MODEL_PATH)
            app.state.pipeline = pipeline
        except Exception as exc:
            log_event(
                logger,
                "prediction_failed",
                step="inference_serving",
                reason="model_unavailable",
                error=str(exc),
            )
            raise HTTPException(
                status_code=503,
                detail=f"Model belum siap digunakan: {exc}",
            ) from exc

    try:
        rows = [item.model_dump() for item in payload.instances]
        df_input = pd.DataFrame(rows)

        # Samakan urutan & kelengkapan kolom fitur dengan saat training jika tersedia
        if hasattr(pipeline, "feature_names_in_"):
            expected_cols = list(pipeline.feature_names_in_)
            for col in expected_cols:
                if col not in df_input.columns:
                    df_input[col] = np.nan
            df_input = df_input[expected_cols]

        preds_log = pipeline.predict(df_input)
        preds_price = np.clip(np.expm1(preds_log), a_min=0.0, a_max=None)

        latency_ms = round((time.perf_counter() - t_start) * 1000, 2)
        items = [
            PredictionItem(index=idx, predicted_sale_price=round(float(val), 2))
            for idx, val in enumerate(preds_price)
        ]

        log_event(
            logger,
            "prediction_completed",
            step="inference_serving",
            count=len(items),
            latency_ms=latency_ms,
        )
        log_event(
            logger,
            "system_performance_metrics",
            **_get_system_metrics(latency_ms=latency_ms, row_count=len(items)),
        )

        return PredictResponse(
            model_path=MODEL_PATH,
            count=len(items),
            latency_ms=latency_ms,
            predictions=items,
        )
    except HTTPException:
        raise
    except Exception as exc:
        latency_ms = round((time.perf_counter() - t_start) * 1000, 2)
        log_event(
            logger,
            "prediction_failed",
            step="inference_serving",
            latency_ms=latency_ms,
            error=str(exc),
        )
        raise HTTPException(
            status_code=400,
            detail=f"Gagal melakukan prediksi: {exc}",
        ) from exc

STATIC_DIR = Path(__file__).resolve().parent / "static"


@app.get("/", include_in_schema=False)
def serve_ui():
    return FileResponse(STATIC_DIR / "index.html")