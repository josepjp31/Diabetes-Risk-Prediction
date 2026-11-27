"""FastAPI application: diabetes risk inference with SHAP explanations."""
from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from .engine import InferenceEngine
from .schemas import HealthResponse, MetadataResponse, PatientFeatures, PredictResponse

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")

DEFAULT_ORIGINS = "http://localhost:5173,http://localhost:3000"


def allowed_origins() -> list[str]:
    raw = os.environ.get("ALLOWED_ORIGINS", DEFAULT_ORIGINS)
    return [o.strip().rstrip("/") for o in raw.split(",") if o.strip()]


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.engine = InferenceEngine.load()
    yield
    app.state.engine = None


app = FastAPI(
    title="Diabetes Risk Prediction API",
    description="LightGBM model trained on the CDC BRFSS Diabetes Health Indicators dataset, "
                "with per-prediction SHAP explanations. For demonstration only - not a medical device.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins(),
    # Optional, e.g. "https://.*\.vercel\.app" to accept Vercel preview deployments.
    allow_origin_regex=os.environ.get("ALLOWED_ORIGIN_REGEX") or None,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
    max_age=3600,
)


def get_engine(request: Request) -> InferenceEngine:
    engine = getattr(request.app.state, "engine", None)
    if engine is None:
        raise HTTPException(status_code=503, detail="Model is not loaded yet")
    return engine


@app.get("/", include_in_schema=False)
def root() -> dict:
    return {"service": "diabetes-risk-api", "docs": "/docs", "health": "/health"}


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    engine = getattr(request.app.state, "engine", None)
    if engine is None:
        return HealthResponse(status="loading", model_loaded=False, startup_ms=None, model_type=None)
    return HealthResponse(status="ok", model_loaded=True, startup_ms=engine.startup_ms,
                          model_type=engine.model_type)


@app.get("/metadata", response_model=MetadataResponse)
def metadata(engine: InferenceEngine = Depends(get_engine)) -> dict:
    m = engine.metrics
    return {
        "model_name": m["model"]["name"],
        "feature_names": engine.feature_names,
        "feature_metadata": engine.feature_metadata,
        "presets": engine.presets,
        "models_comparison": m["models_comparison"],
        "threshold_curve": m["threshold_curve"],
        "recommended_threshold": m["recommended_threshold"],
        "test_metrics_at_recommended": m["test_metrics_at_recommended"],
        "dataset": m["dataset"],
    }


@app.post("/predict", response_model=PredictResponse)
def predict(features: PatientFeatures, engine: InferenceEngine = Depends(get_engine)) -> dict:
    start = time.perf_counter()
    result = engine.predict(features.model_dump())
    result["latency_ms"] = round((time.perf_counter() - start) * 1000, 2)
    return result
