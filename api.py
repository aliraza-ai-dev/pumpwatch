from functools import lru_cache
import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field
from collect import ROOT
from pipeline import FEATURES

app = FastAPI(title="PumpWatch", description="Retrospective test-rig classification only.")


class Cycle(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    flow: float
    flow_sd: float = Field(ge=0)
    pressure: float
    pressure_sd: float = Field(ge=0)
    power: float
    power_sd: float = Field(ge=0)
    vibration: float
    vibration_sd: float = Field(ge=0)
    temperature: float
    temperature_sd: float = Field(ge=0)


@lru_cache
def load():
    return joblib.load(ROOT / "results/model.joblib")


@app.get("/")
def dashboard():
    return FileResponse(ROOT / "web/index.html")


@app.post("/score")
def score(cycle: Cycle):
    model, threshold = load()
    row = pd.DataFrame([cycle.model_dump()])[FEATURES]
    value = float(model.predict_proba(row)[0, 1])
    return {"score": value, "threshold": threshold, "flag": value >= threshold}
