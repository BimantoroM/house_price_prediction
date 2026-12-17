from pathlib import Path
import numpy as np
import pandas as pd

from src.data.data_preprocessor import build_preprocessor, prepare_features_and_target
from src.monitoring.monitor import parse_log_entries, summarize_logs


def test_prepare_features_and_target_log1p():
    df = pd.DataFrame(
        {
            "Id": [1, 2],
            "GrLivArea": [1500.0, 2000.0],
            "Neighborhood": ["CollgCr", "NoRidge"],
            "SalePrice": [200000.0, 300000.0],
        }
    )
    X, y = prepare_features_and_target(df, target_col="SalePrice", log_target=True)
    assert "Id" not in X.columns
    assert "SalePrice" not in X.columns
    assert y is not None
    assert np.allclose(np.expm1(y), [200000.0, 300000.0])


def test_preprocessor_handles_missing_and_unseen_categories():
    train_df = pd.DataFrame(
        {
            "GrLivArea": [1200.0, np.nan, 1800.0],
            "Neighborhood": ["NAmes", "CollgCr", np.nan],
        }
    )
    prep = build_preprocessor(train_df)
    transformed = prep.fit_transform(train_df)

    test_df = pd.DataFrame(
        {
            "GrLivArea": [1500.0],
            "Neighborhood": ["UnseenArea"],
        }
    )
    out = prep.transform(test_df)
    assert out.shape[0] == 1
    assert out.shape[1] == transformed.shape[1]
    assert not np.isnan(out).any()


def test_parse_and_summarize_logs(tmp_path: Path):
    log_file = tmp_path / "app.log"
    log_file.write_text(
        "\n".join(
            [
                '2026-12-16 10:00:00 | INFO | house_price_api | prediction_completed | {"step": "inference_serving", "count": 2, "latency_ms": 25.0}',
                '2026-12-16 10:00:00 | INFO | house_price_api | system_performance_metrics | {"step": "inference_serving", "rows_processed": 2, "latency_ms": 25.0, "peak_memory_mb": 120.5, "load_avg_1m": 0.1}',
                '2026-12-16 10:01:00 | ERROR | house_price_api | prediction_failed | {"step": "inference_serving", "error": "bad input"}',
            ]
        ),
        encoding="utf-8",
    )

    entries = parse_log_entries(log_file)
    summary = summarize_logs(entries)

    assert len(entries) == 3
    assert summary["prediction_requests_completed"] == 1
    assert summary["prediction_requests_failed"] == 1
    assert summary["total_predictions_served"] == 2
    assert summary["avg_latency_ms"] == 25.0
    assert summary["max_latency_ms"] == 25.0
    assert summary["latest_peak_memory_mb"] == 120.5
