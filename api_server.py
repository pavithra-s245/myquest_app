"""
FastAPI Backend Service — Connects Android App to Scikit-learn ML Career Model.

Usage:
    pip install fastapi uvicorn joblib scikit-learn pydantic
    python train_career_model.py
    uvicorn api_server:app --host 0.0.0.0 --port 8000
"""

from typing import List
import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="Skill Intel ML API", version="1.0.0")
bundle = joblib.load("career_model.joblib")
pipeline = bundle["pipeline"]
label_encoder = bundle["label_encoder"]


class StudentFeaturePayload(BaseModel):
    cgpa: float = Field(..., ge=0.0, le=10.0)
    technical_score: float = Field(..., ge=0.0, le=100.0)
    soft_score: float = Field(..., ge=0.0, le=100.0)
    activity_score: float = Field(..., ge=0.0, le=100.0)
    assessment_score: float = Field(..., ge=0.0, le=100.0)
    coding_interest: int = Field(0, ge=0, le=1)
    design_interest: int = Field(0, ge=0, le=1)
    analytics_interest: int = Field(0, ge=0, le=1)
    people_interest: int = Field(0, ge=0, le=1)


class CareerRecommendation(BaseModel):
    career: str
    suitability_probability: float


class PredictionResponse(BaseModel):
    recommendations: List[CareerRecommendation]
    disclaimer: str


@app.get("/health")
def health():
    return {"status": "ok", "model": "RandomForestClassifier (prototype)"}


@app.post("/predict-career", response_model=PredictionResponse)
def predict_career(payload: StudentFeaturePayload):
    vector = np.array([[
        payload.cgpa,
        payload.technical_score,
        payload.soft_score,
        payload.activity_score,
        payload.assessment_score,
        payload.coding_interest,
        payload.design_interest,
        payload.analytics_interest,
        payload.people_interest,
    ]])
    probs = pipeline.predict_proba(vector)[0]
    ranked_idx = np.argsort(probs)[::-1]
    recs = [
        CareerRecommendation(
            career=str(label_encoder.inverse_transform([idx])[0]),
            suitability_probability=round(float(probs[idx]), 4),
        )
        for idx in ranked_idx
    ]
    return PredictionResponse(
        recommendations=recs,
        disclaimer="Prototype ML recommendation — not a guaranteed career outcome.",
    )
