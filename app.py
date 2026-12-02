
from pathlib import Path

import mlflow.sklearn
import numpy as np

from fastapi import FastAPI
from pydantic import BaseModel, Field


app = FastAPI(
    title="Handwritten Digit Classifier",
    docs_url=None,
    redoc_url=None,
    openapi_url=None
)

# Load the model already downloaded during Docker build.
model = mlflow.sklearn.load_model("./model")

model_version = Path(
    "model_version.txt"
).read_text().strip()


class PredictionInput(BaseModel):
    pixels: list[float] = Field(
        min_length=64,
        max_length=64
    )


@app.post("/predict")
def predict(data: PredictionInput):

    features = np.array(
        data.pixels,
        dtype=float
    ).reshape(1, 64)

    prediction = model.predict(features)

    return {
        "prediction": int(prediction[0]),
        "model_version": model_version
    }
