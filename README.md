# House Price Prediction - MLOps Workshops

King County house price model (Gradient Boosting) built step by step.

| Workshop | Topic | Files |
|---|---|---|
| 2 | Modular pipeline | `model_pipeline.py`, `main.py` |
| - | Prefect orchestration | `pipeline_prefect.py`, `deployment_prefect.py` |
| 3 | MLflow tracking, projects, models, registry | `model_pipeline.py` (`train_and_log`), `MLproject`, `python_env.yaml` |
| 4 | FastAPI predict endpoint | `app.py` |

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
