# Workshop 6 - Containerization with Docker
# FastAPI house price API serving the model from the MLflow Model Registry.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MLFLOW_TRACKING_URI=sqlite:////app/mlflow.db \
    MODEL_URI=models:/house_price_gbr/latest \
    MODEL_PATH=/app/model.joblib

WORKDIR /app

# 1) Install dependencies first (cached layer while only the code changes)
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Workshop 7 monitoring client, separate layer so the big layer above stays cached
COPY requirements-monitoring.txt .
RUN pip install -r requirements-monitoring.txt

# 2) Copy the project into the image
COPY . .

# 3) Produce the MLflow artifacts inside the image: train once, which logs the
#    run (params, metrics, model) and registers "house_price_gbr" in mlflow.db
#    and ./mlruns. The API then loads models:/house_price_gbr/latest.
RUN python main.py --train --evaluate

EXPOSE 8000

# 4) Launch the web service
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
