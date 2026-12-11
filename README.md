# House Price Prediction - MLOps Workshops

King County house price model (Gradient Boosting) built step by step.

| Workshop | Topic | Files |
|---|---|---|
| 2 | Modular pipeline | `model_pipeline.py`, `main.py` |
| - | Prefect orchestration | `pipeline_prefect.py`, `deployment_prefect.py` |
| 3 | MLflow tracking, projects, models, registry | `model_pipeline.py` (`train_and_log`), `MLproject`, `python_env.yaml` |
| 4 | FastAPI predict endpoint | `app.py` |
| 6 | Docker containerization | `Dockerfile`, `.dockerignore`, `Makefile` |
| 7 | Monitoring: MLflow + Elasticsearch + Kibana | `docker-compose.yml`, `monitoring.py`, `kibana/` |

## Setup
    pip install -r requirements.txt

## MLflow

**Tracking** - every training run logs its hyperparameters, metrics (R2, MAE, RMSE),
the sklearn model and `model.joblib` as an artifact to the
`house_price_prediction` experiment:

    python main.py --train --evaluate
    python main.py --train --n-estimators 200 --max-depth 4   # compare a second run

**UI** - open http://localhost:5000 to view and compare runs:

    mlflow ui --backend-store-uri sqlite:///mlflow.db

**Model Registry** - each run registers a new version of `house_price_gbr`
(see the *Models* tab in the UI).

**Projects** - the `MLproject` file makes the whole training reproducible with one command:

    mlflow run . -P n_estimators=300 -P max_depth=4 --env-manager=local

**Models** - serve a logged model through MLflow's standard format:

    mlflow models serve -m "models:/house_price_gbr/latest" -p 5001 --env-manager=local

To log to a running tracking server instead of the local SQLite file,
set `MLFLOW_TRACKING_URI=http://localhost:5000`.

## Prefect
    python pipeline_prefect.py --flow train    # also logs the run to MLflow

## API
    uvicorn app:app --reload

## Docker (Workshop 6)
Image `ahmed_younsi_4das1_mlops`. The build trains the model once, so the MLflow
run and the registered model `house_price_gbr` live inside the image; the API
loads `models:/house_price_gbr/latest` (fallback: `model.joblib`).

    make build        # docker build -t ahmed_younsi_4das1_mlops .
    make run          # container on http://127.0.0.1:8000/docs
    make mlflow-docker  # MLflow UI :5000 + Prefect UI :4200 from the image
    make prefect-deploy # register the 9 Prefect deployments (UI: Deployments)
    make prefect-docker # run the Prefect train flow -> new MLflow run/model version
    make demo         # build + run + mlflow-docker
    make test-api     # /health + /predict
    make login        # docker login
    make push         # tag + push to younsiahmed/ahmed_younsi_4das1_mlops:latest

Docker Hub: https://hub.docker.com/r/younsiahmed/ahmed_younsi_4das1_mlops
    make push DOCKER_USER=<your_hub_user>

Without `make` (Windows):

    docker build -t ahmed_younsi_4das1_mlops .
    docker run -d --name ahmed_younsi_4das1_mlops -p 8000:8000 ahmed_younsi_4das1_mlops
    docker tag ahmed_younsi_4das1_mlops <hub_user>/ahmed_younsi_4das1_mlops:latest
    docker push <hub_user>/ahmed_younsi_4das1_mlops:latest

## Monitoring (Workshop 7)
`docker-compose.yml` runs Elasticsearch, Kibana, an MLflow tracking server and the API.

- Every training run is read back from MLflow and indexed in Elasticsearch
  (`mlflow-metrics`: params, r2/mae/rmse, duration, status, model version, source cli/prefect).
- Every `/predict` call is indexed in `api-predictions` (inputs, prediction, latency).
- If Elasticsearch is down, training and the API still work (warning only).

```
docker compose up -d                                         # or: make monitoring-up
docker compose run --rm trainer                              # train -> MLflow + ES
docker compose run --rm trainer python pipeline_prefect.py --flow train
curl "http://127.0.0.1:9200/_cat/indices/mlflow-metrics,api-predictions?v"
```

Kibana (http://127.0.0.1:5601):
1. Dev Tools: paste `kibana/kibana_devtools.txt` (index mapping + search queries).
2. Stack Management > Data Views (Index Patterns): create `mlflow-metrics` and `api-predictions`
   with time field `@timestamp`.
3. Discover: explore the runs and predictions.
