import inspect
import numpy as np
import pytest

import src.api.main as api_main
from src.api.main import PredictRequest


class DummyPipeline:
    feature_names_in_ = np.array(["GrLivArea", "OverallQual", "YearBuilt", "Neighborhood"])

    def predict(self, df):
        return np.full(len(df), np.log1p(250000.0))


class DummyRequest:
    def __init__(self, app):
        self.app = app
        self.client = type("Client", (), {"host": "127.0.0.1"})()
        self.headers = {}


def _get_endpoint(path: str, method: str):
    for route in api_main.app.routes:
        if getattr(route, "path", None) == path and method.upper() in getattr(route, "methods", set()):
            return route.endpoint
    raise AssertionError(f"Route {method} {path} not found")


def _call_endpoint(endpoint, req_obj, payload=None):
    sig = inspect.signature(endpoint)
    kwargs = {}
    for name, param in sig.parameters.items():
        ann_name = (
            getattr(param.annotation, "__name__", str(param.annotation))
            if param.annotation is not inspect.Parameter.empty
            else ""
        )
        if name in {"request", "req"} or ann_name == "Request":
            kwargs[name] = req_obj
        elif payload is not None and (
            name in {"payload", "body", "data", "request_data"}
            or ann_name == "PredictRequest"
            or hasattr(payload, "instances")
        ):
            kwargs[name] = payload
    if not kwargs and payload is not None:
        return endpoint(payload)
    return endpoint(**kwargs)


def _as_dict(resp):
    if isinstance(resp, dict):
        return resp
    if hasattr(resp, "model_dump"):
        return resp.model_dump()
    if hasattr(resp, "dict"):
        return resp.dict()
    return dict(resp)


def test_health_endpoint(monkeypatch):
    monkeypatch.setattr(api_main.app.state, "pipeline", DummyPipeline(), raising=False)
    monkeypatch.setattr(api_main.app.state, "model_error", None, raising=False)

    health_fn = _get_endpoint("/health", "GET")
    resp = _as_dict(_call_endpoint(health_fn, DummyRequest(api_main.app)))

    assert resp.get("status") == "ok"
    assert resp.get("model_loaded") is True


def test_predict_endpoint_success(monkeypatch):
    monkeypatch.setattr(api_main.app.state, "pipeline", DummyPipeline(), raising=False)
    monkeypatch.setattr(api_main.app.state, "model_error", None, raising=False)

    req = PredictRequest(
        instances=[
            {
                "GrLivArea": 1710,
                "OverallQual": 7,
                "YearBuilt": 2003,
                "Neighborhood": "CollgCr",
            }
        ]
    )
    predict_fn = _get_endpoint("/predict", "POST")
    resp = _as_dict(_call_endpoint(predict_fn, DummyRequest(api_main.app), payload=req))

    assert resp["count"] == 1
    assert len(resp["predictions"]) == 1
    assert resp["predictions"][0]["predicted_sale_price"] == 250000.0


def test_predict_request_rejects_empty_instances():
    with pytest.raises(Exception):
        PredictRequest(instances=[])
