"""
app.py
REST API exposing the house price predict function via FastAPI.
Workshop 4 — King County house price project.

Model loading (Workshop 6):
    1. MODEL_URI (e.g. models:/house_price_gbr/latest) from the MLflow
       Model Registry, using MLFLOW_TRACKING_URI.
    2. Fallback: the joblib file at MODEL_PATH.
"""
import os
from typing import Optional

import pandas as pd
import time

from fastapi import BackgroundTasks, FastAPI, HTTPException
from pydantic import BaseModel, Field

from model_pipeline import load_model
from monitoring import log_prediction

MODEL_PATH = os.getenv("MODEL_PATH", "model.joblib")
MODEL_URI = os.getenv("MODEL_URI")  # e.g. models:/house_price_gbr/latest

app = FastAPI(
    title="House Price Prediction API",
    description="Predict King County house sale prices from 19 features.",
    version="1.0.0",
)


def _load():
    """Return (model, source). Prefer MLflow, fall back to joblib."""
    if MODEL_URI:
        try:
            import mlflow
            import mlflow.sklearn

            mlflow.set_tracking_uri(
                os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
            )
            return mlflow.sklearn.load_model(MODEL_URI), MODEL_URI
        except Exception as exc:  # registry empty, mlflow missing, ...
            print(f"MLflow load failed ({exc}); falling back to {MODEL_PATH}")
    return load_model(MODEL_PATH), MODEL_PATH


# Load model once at startup
try:
    model, model_source = _load()
except FileNotFoundError as exc:
    model, model_source = None, None
    _load_error = str(exc)
else:
    _load_error = None


class HouseFeatures(BaseModel):
    """The 19 features the model expects (id dropped, date -> 0/1)."""

    bedrooms: float = Field(..., ge=0, example=3)
    bathrooms: float = Field(..., ge=0, example=2.0)
    sqft_living: float = Field(..., gt=0, example=1800)
    sqft_lot: float = Field(..., gt=0, example=5000)
    floors: float = Field(..., ge=0, example=1.5)
    waterfront: int = Field(..., ge=0, le=1, example=0)
    view: int = Field(..., ge=0, le=4, example=0)
    condition: int = Field(..., ge=1, le=5, example=3)
    grade: int = Field(..., ge=1, le=13, example=7)
    sqft_above: float = Field(..., ge=0, example=1200)
    sqft_basement: float = Field(..., ge=0, example=600)
    yr_built: int = Field(..., ge=1800, example=1995)
    yr_renovated: int = Field(..., ge=0, example=0)
    zipcode: int = Field(..., example=98052)
    lat: float = Field(..., example=47.68)
    long: float = Field(..., example=-122.12)
    sqft_living15: float = Field(..., gt=0, example=1750)
    sqft_lot15: float = Field(..., gt=0, example=4800)
    date: int = Field(..., ge=0, le=1, example=1, description="1 if sold in 2014 else 0")


@app.get("/")
def root():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "model_source": model_source,
    }


@app.get("/health")
def health():
    if model is None:
        raise HTTPException(status_code=503, detail=f"Model not loaded: {_load_error}")
    return {"status": "healthy"}


@app.post("/predict")
def predict(features: HouseFeatures, background: BackgroundTasks):
    """Predict a house price; each call is logged to Elasticsearch."""
    if model is None:
        raise HTTPException(status_code=503, detail=f"Model not loaded: {_load_error}")
    data = features.model_dump()
    start = time.perf_counter()
    try:
        X = pd.DataFrame([data])
        # sklearn requires the exact column order used during training
        X = X[list(model.feature_names_in_)]
        prediction = float(model.predict(X)[0])
    except Exception as exc:
        background.add_task(log_prediction, data, model_source=model_source,
                            error=str(exc))
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")
    latency_ms = (time.perf_counter() - start) * 1000
    # sent after the response, so monitoring never slows the API down
    background.add_task(log_prediction, data, prediction, latency_ms, model_source)
    return {"prediction": round(prediction, 2), "currency": "USD"}
