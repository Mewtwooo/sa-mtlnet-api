"""FastAPI service for SA-MTLNet (terahertz wood classification + density estimation).

Run locally:
    uvicorn app.main:app --reload
Docs: http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .drift import DriftMonitor
from .inference import Predictor
from .schemas import BatchPredictRequest, BatchPredictResponse, PredictRequest, PredictResponse

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("sa_mtlnet")

ARTIFACT_DIR = os.getenv("ARTIFACT_DIR", os.path.join(os.path.dirname(__file__), "..", "artifacts"))
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    predictor = Predictor(ARTIFACT_DIR)
    ref = predictor.meta["feature_reference"]
    state["predictor"] = predictor
    state["drift"] = DriftMonitor(np.array(ref["mean"]), np.array(ref["std"]))
    state["latencies_ms"] = []
    log.info("Loaded SA-MTLNet %s from %s", predictor.version, os.path.abspath(ARTIFACT_DIR))
    yield
    state.clear()


app = FastAPI(title="SA-MTLNet Inference API", version="1.0.0", lifespan=lifespan,
              description="Non-destructive wood classification and density estimation from terahertz spectra. "
                          "The model source is shown at /model/info (synthetic-demo = not real data).")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    # Default handler echoes the bad input back; NaN/Inf there would break JSON encoding (500).
    errors = [{"loc": e.get("loc"), "msg": e.get("msg"), "type": e.get("type")} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": errors})


@app.middleware("http")
async def timing(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - start) * 1000
    response.headers["X-Process-Time-ms"] = f"{ms:.2f}"
    if request.url.path.startswith("/predict") and response.status_code == 200:
        lat = state.get("latencies_ms")
        if lat is not None:
            lat.append(ms)
            del lat[:-1000]  # keep the last 1000
    return response


def _run(spectra: list[list[float]]) -> list[dict]:
    predictor: Predictor = state["predictor"]
    arr = np.asarray(spectra, dtype=np.float64)
    try:
        preds, feats = predictor.predict(arr)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    state["drift"].update(feats, [p["wood_class"] for p in preds])
    return preds


def _check_lengths(spectra: list[list[float]]) -> None:
    n = state["predictor"].n_bands
    bad = [i for i, s in enumerate(spectra) if len(s) != n]
    if bad:
        raise HTTPException(status_code=422, detail=f"each spectrum must have {n} bands; bad indices: {bad[:10]}")


@app.get("/", include_in_schema=False)
def demo_page():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "predictor" in state}


@app.get("/model/info")
def model_info():
    m = state["predictor"].meta
    return {k: m[k] for k in ("model_version", "n_bands", "n_components", "class_names",
                              "explained_variance", "metrics", "trained_on")}


@app.post("/predict", response_model=PredictResponse)
async def predict(req: PredictRequest):
    _check_lengths([req.spectrum])
    preds = await run_in_threadpool(_run, [req.spectrum])
    return {"model_version": state["predictor"].version, "prediction": preds[0]}


@app.post("/predict/batch", response_model=BatchPredictResponse)
async def predict_batch(req: BatchPredictRequest):
    _check_lengths(req.spectra)
    preds = await run_in_threadpool(_run, req.spectra)
    return {"model_version": state["predictor"].version, "predictions": preds}


@app.get("/monitoring/drift")
def drift():
    return state["drift"].report()


@app.get("/monitoring/latency")
def latency():
    lat = state["latencies_ms"]
    if not lat:
        return {"count": 0}
    a = np.array(lat)
    return {"count": len(a), "p50_ms": round(float(np.percentile(a, 50)), 2),
            "p95_ms": round(float(np.percentile(a, 95)), 2), "max_ms": round(float(a.max()), 2)}
