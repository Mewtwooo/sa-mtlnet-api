from __future__ import annotations

import math

from pydantic import BaseModel, Field, field_validator


def _check_finite(values: list[float]) -> list[float]:
    if not all(math.isfinite(v) for v in values):
        raise ValueError("spectrum contains NaN or infinite values")
    return values


class PredictRequest(BaseModel):
    spectrum: list[float] = Field(..., description="Raw terahertz spectrum (one value per band)")

    _finite = field_validator("spectrum")(_check_finite)


class BatchPredictRequest(BaseModel):
    spectra: list[list[float]] = Field(..., min_length=1, max_length=256)

    @field_validator("spectra")
    @classmethod
    def _finite_all(cls, v: list[list[float]]) -> list[list[float]]:
        for row in v:
            _check_finite(row)
        return v


class ComponentWeight(BaseModel):
    component: int
    weight: float


class Prediction(BaseModel):
    wood_class: str
    confidence: float
    class_probabilities: dict[str, float]
    density_kg_m3: float
    top_attention_components: list[ComponentWeight]


class PredictResponse(BaseModel):
    model_version: str
    prediction: Prediction


class BatchPredictResponse(BaseModel):
    model_version: str
    predictions: list[Prediction]
