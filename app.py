from pathlib import Path
from typing import Dict, Any, List
import json

import joblib
import numpy as np
import torch
import torch.nn as nn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


class PredictInput(BaseModel):
    Q_W: float = Field(...)
    m_dot_mod_kg_s: float = Field(...)
    n_gr: float = Field(...)
    AR: float = Field(...)
    CGR: float = Field(...)
    A_ms_mm2: float = Field(...)


class MLP(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.05),
            nn.Linear(128, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.05),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, output_dim),
        )

    def forward(self, x):
        return self.net(x)


def add_engineered_features(row: Dict[str, float]) -> Dict[str, float]:
    out = dict(row)
    eps = 1e-12
    out["A_per_groove_mm2"] = out["A_ms_mm2"] / (out["n_gr"] + eps)
    out["groove_density_1_mm2"] = out["n_gr"] / (out["A_ms_mm2"] + eps)
    out["massflow_per_area"] = out["m_dot_mod_kg_s"] / (out["A_ms_mm2"] + eps)
    out["Q_per_area_W_mm2"] = out["Q_W"] / (out["A_ms_mm2"] + eps)
    out["AR_times_CGR"] = out["AR"] * out["CGR"]
    out["AR_over_CGR"] = out["AR"] / (out["CGR"] + eps)
    out["flow_geom_index"] = out["m_dot_mod_kg_s"] / ((out["A_ms_mm2"] + eps) * (out["CGR"] + eps))
    out["thermal_load_index"] = out["Q_W"] / ((out["A_ms_mm2"] + eps) * (out["n_gr"] + eps))
    return out


MODEL_DIR = Path(__file__).resolve().parent / "outputs_nn"

app = FastAPI(title="ColdPlate AI Backend", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 部署后可以改成你的 Netlify 域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = None
x_scaler = None
y_scaler = None
feature_cols: List[str] = []
target_cols: List[str] = []


@app.on_event("startup")
def load_model() -> None:
    global model, x_scaler, y_scaler, feature_cols, target_cols

    required = [
        MODEL_DIR / "microanalytix_mlp.pt",
        MODEL_DIR / "x_scaler.joblib",
        MODEL_DIR / "y_scaler.joblib",
        MODEL_DIR / "feature_target_columns.json",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise RuntimeError("Missing model files: " + ", ".join(missing))

    with open(MODEL_DIR / "feature_target_columns.json", "r", encoding="utf-8") as f:
        cols = json.load(f)
    feature_cols = cols["feature_cols"]
    target_cols = cols["target_cols"]

    x_scaler = joblib.load(MODEL_DIR / "x_scaler.joblib")
    y_scaler = joblib.load(MODEL_DIR / "y_scaler.joblib")

    model = MLP(input_dim=len(feature_cols), output_dim=len(target_cols))
    state = torch.load(MODEL_DIR / "microanalytix_mlp.pt", map_location="cpu")
    model.load_state_dict(state)
    model.eval()


@app.get("/")
def root() -> Dict[str, Any]:
    return {"status": "ok", "message": "ColdPlate AI backend is running.", "endpoints": ["/health", "/api/predict"]}


@app.get("/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "model_loaded": model is not None, "features": feature_cols, "targets": target_cols}


@app.post("/api/predict")
def predict(inp: PredictInput) -> Dict[str, Any]:
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    raw = inp.model_dump()
    feat = add_engineered_features(raw)
    missing = [c for c in feature_cols if c not in feat]
    if missing:
        raise HTTPException(status_code=500, detail=f"Missing engineered features: {missing}")

    X = np.array([[feat[c] for c in feature_cols]], dtype=np.float32)
    Xs = x_scaler.transform(X).astype(np.float32)

    with torch.no_grad():
        pred_s = model(torch.tensor(Xs)).numpy()

    pred = y_scaler.inverse_transform(pred_s)[0]
    result = {name: float(value) for name, value in zip(target_cols, pred)}

    Tmax_C = result.get("Tmax_C")
    deltaP_Pa = result.get("deltaP_mod_Pa")
    alpha = result.get("alpha_avg_W_m2K")
    Rth_from_Tmax = (Tmax_C - 20.0) / raw["Q_W"] if Tmax_C is not None and raw["Q_W"] != 0 else result.get("Rth_Tmax_vs_Tin_K_W")

    return {
        "input": raw,
        "raw_outputs": result,
        "Tmax_C": Tmax_C,
        "deltaP_Pa": deltaP_Pa,
        "deltaP_kPa": deltaP_Pa / 1000.0 if deltaP_Pa is not None else None,
        "Rth_K_W": Rth_from_Tmax,
        "alpha_avg_W_m2K": alpha,
        "scope": "microchannel cold plate only",
        "note": "Surrogate prediction. Final designs should be verified by MicroAnalytix/CFD.",
    }
