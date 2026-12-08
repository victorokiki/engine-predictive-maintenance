"""A small HTTP service that serves the exported gradient-boosted model.

    python -m rul.export                     # build models/rul_boosted_FD001.joblib first
    uvicorn rul.api:app --port 8000          # then open http://127.0.0.1:8000/docs

GET  /health          is the service up and is a model loaded
GET  /model           what the model is: subset, version, features, and its test RMSE from results/summary.json
POST /predict         one engine's recent cycles of sensor readings -> predicted remaining life in cycles
POST /predict/batch   several engines at once

The model was trained on NASA's C-MAPSS simulated engines. Its predictions mean nothing for real aircraft engines.
Set RUL_MODEL_PATH to serve a different bundle.
"""

from __future__ import annotations

import math
import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from . import features
from .data import SENSORS, SETTINGS
from .models import ALERT_CYCLES

DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "models" / "rul_boosted_FD001.joblib"
MIN_CYCLES = features.TREND  # the longest window a feature looks back over
MAX_CYCLES = 1000
MAX_ENGINES = 100


class Cycle(BaseModel):
    """One row of a C-MAPSS file: the cycle number, the three operational settings and the 21 sensor readings."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    cycle: int = Field(ge=1, description="Flight cycle number since the engine entered service (1, 2, 3 ...)")
    setting1: float
    setting2: float
    setting3: float
    s1: float
    s2: float
    s3: float
    s4: float
    s5: float
    s6: float
    s7: float
    s8: float
    s9: float
    s10: float
    s11: float
    s12: float
    s13: float
    s14: float
    s15: float
    s16: float
    s17: float
    s18: float
    s19: float
    s20: float
    s21: float


class EngineHistory(BaseModel):
    model_config = ConfigDict(extra="forbid")

    engine_id: str | None = Field(default=None, max_length=100, description="Any label; echoed back")
    cycles: list[Cycle] = Field(
        min_length=MIN_CYCLES, max_length=MAX_CYCLES,
        description=f"At least the engine's last {MIN_CYCLES} consecutive cycles, oldest first, ending at the latest cycle")

    @model_validator(mode="after")
    def consecutive(self) -> "EngineHistory":
        numbers = [c.cycle for c in self.cycles]
        if any(b - a != 1 for a, b in zip(numbers, numbers[1:])):
            raise ValueError("cycles must be consecutive and in order, oldest first (e.g. 112, 113, 114 ...)")
        return self


class Prediction(BaseModel):
    engine_id: str | None
    last_cycle: int
    predicted_rul_cycles: float = Field(description="Predicted remaining useful life at the last cycle sent, in cycles")
    service_due: bool = Field(description="True when the prediction is at or under the service threshold")
    service_threshold_cycles: int
    rul_cap_cycles: int = Field(description="The model was trained on remaining life capped at this value, so it never predicts much more")
    model_version: str
    subset: str


class Batch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    engines: list[EngineHistory] = Field(min_length=1, max_length=MAX_ENGINES)


class BatchPrediction(BaseModel):
    predictions: list[Prediction]


def load_bundle(path: Path) -> dict:
    bundle = joblib.load(path)
    missing = {"model", "scaler", "features", "metadata"} - set(bundle)
    if missing:
        raise ValueError(f"{path}: not a model bundle, missing {sorted(missing)}")
    return bundle


def predict_one(bundle: dict, engine: EngineHistory) -> Prediction:
    """Rebuild the training features from the cycles sent and predict at the last one."""
    rows = pd.DataFrame([c.model_dump() for c in engine.cycles])
    rows.insert(0, "unit", 1)
    z = features.standardise(rows[["unit", "cycle", *SETTINGS, *SENSORS]], bundle["scaler"])
    x = features.window_features(z, bundle["scaler"].sensors).iloc[[-1]][bundle["features"]]
    rul = float(np.clip(bundle["model"].predict(x)[0], 0, None))
    meta = bundle["metadata"]
    threshold = meta.get("service_threshold_cycles", ALERT_CYCLES)
    return Prediction(engine_id=engine.engine_id, last_cycle=engine.cycles[-1].cycle, predicted_rul_cycles=round(rul, 1),
                      service_due=rul <= threshold, service_threshold_cycles=threshold, rul_cap_cycles=meta["rul_cap_cycles"],
                      model_version=meta["model_version"], subset=meta["subset"])


def _finite(obj):
    """NaN and infinity are not valid JSON, so echo them back in error messages as strings."""
    if isinstance(obj, float) and not math.isfinite(obj):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_finite(v) for v in obj]
    return obj


def create_app(model_path: Path | str | None = None) -> FastAPI:
    path = Path(model_path or os.environ.get("RUL_MODEL_PATH", DEFAULT_MODEL))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.bundle, app.state.load_error = None, None
        try:
            app.state.bundle = load_bundle(path)
        except Exception as e:  # serve /health with the reason instead of failing to start
            app.state.load_error = f"{type(e).__name__}: {e}"
        yield

    app = FastAPI(
        title="Turbofan remaining-useful-life predictor",
        version="1.0.0",
        description="Predicts the remaining useful life (RUL), in cycles, of a turbofan engine from its recent sensor readings. "
                    "Trained on NASA's C-MAPSS **simulated** engines: a portfolio demonstration, not for real aircraft.",
        lifespan=lifespan,
    )

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": _finite(jsonable_encoder(exc.errors()))})

    def bundle_or_503(request: Request) -> dict:
        if request.app.state.bundle is None:
            raise HTTPException(503, f"model not loaded ({request.app.state.load_error}). Build it with: python -m rul.export")
        return request.app.state.bundle

    @app.get("/health")
    def health(request: Request) -> dict:
        b = request.app.state.bundle
        return {"status": "ok" if b else "model_not_loaded", "model_loaded": b is not None,
                "model_version": b["metadata"]["model_version"] if b else None, "error": request.app.state.load_error}

    @app.get("/model")
    def model_info(request: Request) -> dict:
        return bundle_or_503(request)["metadata"]

    @app.post("/predict", response_model=Prediction)
    def predict(engine: EngineHistory, request: Request) -> Prediction:
        return predict_one(bundle_or_503(request), engine)

    @app.post("/predict/batch", response_model=BatchPrediction)
    def predict_batch(batch: Batch, request: Request) -> BatchPrediction:
        bundle = bundle_or_503(request)
        return BatchPrediction(predictions=[predict_one(bundle, e) for e in batch.engines])

    return app


app = create_app()
