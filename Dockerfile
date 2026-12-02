
# syntax=docker/dockerfile:1

FROM python:3.12-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY download_model.py .
COPY app.py .

ARG MLFLOW_TRACKING_URI
ARG MLFLOW_TRACKING_USERNAME

RUN --mount=type=secret,id=mlflow_token,required=true \
    MLFLOW_TRACKING_URI="$MLFLOW_TRACKING_URI" \
    MLFLOW_TRACKING_USERNAME="$MLFLOW_TRACKING_USERNAME" \
    MLFLOW_TRACKING_PASSWORD="$(cat /run/secrets/mlflow_token)" \
    python download_model.py

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
