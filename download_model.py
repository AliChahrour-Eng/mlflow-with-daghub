
import os
import shutil
from pathlib import Path

import mlflow
from mlflow import MlflowClient


tracking_uri = os.environ["MLFLOW_TRACKING_URI"]

mlflow.set_tracking_uri(tracking_uri)
mlflow.set_registry_uri(tracking_uri)

MODEL_NAME = "DigitsClassifier"

client = MlflowClient()

versions = client.search_model_versions(
    f"name = '{MODEL_NAME}'"
)

ready_versions = [
    v for v in versions
    if v.status == "READY"
]

if not ready_versions:
    raise RuntimeError("No registered models are ready.")

latest = max(
    ready_versions,
    key=lambda v: int(v.version)
)

model_uri = f"models:/{MODEL_NAME}/{latest.version}"

print(f"Downloading model: {model_uri}")

downloaded_path = mlflow.artifacts.download_artifacts(
    artifact_uri=model_uri
)

destination = Path("model")

shutil.copytree(
    downloaded_path,
    destination,
    dirs_exist_ok=True
)

Path("model_version.txt").write_text(
    str(latest.version),
    encoding="utf-8"
)

print(f"Model version {latest.version} downloaded successfully.")
