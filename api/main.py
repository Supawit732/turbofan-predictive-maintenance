"""FastAPI service: ``GET /health`` and ``POST /predict``.

Run: ``uvicorn api.main:app --reload``  (model artifacts are read from ``config.MODELS_DIR``).
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from pm import config
from pm.predict import RulPredictor


class CycleRecord(BaseModel):
    """One operating cycle: the cycle number plus sensor readings (e.g. ``sensor_2``...``sensor_21``)."""

    model_config = ConfigDict(extra="allow")
    cycle: int = Field(ge=1, description="Cycle number (time in service)")


class PredictRequest(BaseModel):
    """Recent cycles for ONE unit, oldest to newest. The last 30 cycles are what matters."""

    unit_id: int | None = Field(default=None, description="Optional, echoed back")
    cycles: list[CycleRecord] = Field(min_length=1)


class SensorContribution(BaseModel):
    """A sensor's SHAP contribution (in RUL cycles) to this prediction."""

    sensor: str
    contribution: float
    effect: str


class PredictResponse(BaseModel):
    """Prediction for the unit's most recent cycle."""

    unit_id: int | None
    predicted_rul: float
    alert: bool
    alert_probability: float | None
    status: str
    top_sensors: list[SensorContribution]
    n_cycles_used: int
    warning: str | None = None


def status_for(rul: float) -> str:
    """Traffic-light status from predicted RUL (thresholds in config)."""
    return "red" if rul < config.STATUS_RED_RUL else "yellow" if rul < config.STATUS_YELLOW_RUL else "green"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model bundle once at start-up."""
    app.state.predictor = RulPredictor.load()
    yield


app = FastAPI(title="Turbofan Predictive Maintenance API", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, Any]:
    """Liveness + which model is loaded."""
    p: RulPredictor | None = getattr(app.state, "predictor", None)
    return {
        "status": "ok" if p else "model_not_loaded",
        "best_model": p.meta["best_model"] if p else None,
        "train_date": p.meta["train_date"] if p else None,
        "required_sensors": p.required_columns if p else None,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    """Predict RUL, alert flag and top contributing sensors from a unit's recent cycles."""
    p: RulPredictor = app.state.predictor
    df = pd.DataFrame([r.model_dump() for r in req.cycles])
    missing = [c for c in p.required_columns if c not in df.columns or df[c].isna().any()]
    if missing:
        raise HTTPException(status_code=422, detail=f"Missing sensor values: {missing}")
    if df["cycle"].duplicated().any():
        raise HTTPException(status_code=422, detail="Duplicate cycle numbers")
    out = p.predict_unit(df)
    n = min(len(df), p.max_window)
    warn = None
    if len(df) < p.max_window:
        warn = f"Only {len(df)} cycles supplied; rolling features use partial windows (best accuracy with >= {p.max_window})."
    return PredictResponse(
        unit_id=req.unit_id, status=status_for(out["predicted_rul"]), n_cycles_used=n, warning=warn, **out
    )
