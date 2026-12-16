from contextlib import asynccontextmanager
from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

MODEL_PATH = Path("model.joblib")
FEATURE_COLUMNS = [
    "air_temp_k",
    "process_temp_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
]

ml_models: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    ml_models["model"] = joblib.load(MODEL_PATH)
    yield
    ml_models.clear()


app = FastAPI(title="CNC Machine Failure Prediction API", lifespan=lifespan)


class MachineFeatures(BaseModel):
    air_temp_k: float
    process_temp_k: float
    rotational_speed_rpm: float
    torque_nm: float
    tool_wear_min: float


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/predict")
def predict_failure(features: MachineFeatures):
    model = ml_models["model"]
    df = pd.DataFrame([[getattr(features, col) for col in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)
    prediction = int(model.predict(df)[0])
    failure_probability = float(model.predict_proba(df)[0][1])
    return {
        "prediction": prediction,
        "failure_probability": failure_probability,
    }
