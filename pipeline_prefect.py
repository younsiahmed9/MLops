"""
pipeline_prefect.py
Prefect pipeline for the King County house price project.
Wraps the existing model_pipeline.py functions as Prefect tasks/flows.

Usage:
    python pipeline_prefect.py --flow all
    python pipeline_prefect.py --flow install
    python pipeline_prefect.py --flow code
    python pipeline_prefect.py --flow prepare
    python pipeline_prefect.py --flow train
    python pipeline_prefect.py --flow evaluate
    python pipeline_prefect.py --flow predict
    python pipeline_prefect.py --flow test
    python pipeline_prefect.py --flow clean
    python pipeline_prefect.py --flow api
"""

import argparse
import subprocess
import sys

from prefect import flow, task

from model_pipeline import (
    prepare_data,
    train_and_log,
    evaluate_model,
    load_model,
)

CSV_PATH = "kc_house_data.csv"
MODEL_PATH = "model.joblib"


# ------------------------------------------------------------------
# Tasks
# ------------------------------------------------------------------
@task(retries=1, log_prints=True)
def install_dependencies():
    """Install Python dependencies from requirements.txt."""
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
        check=True,
    )
    print("Dependencies installed.")


@task(log_prints=True)
def format_code():
    """Format code with black."""
    subprocess.run([sys.executable, "-m", "black", "."], check=True)
    print("Code formatted with black.")


@task(log_prints=True)
def check_quality():
    """Static analysis with flake8."""
    subprocess.run(
        [sys.executable, "-m", "flake8", ".", "--max-line-length=100"],
        check=True,
    )
    print("flake8 passed.")


@task(log_prints=True)
def check_security():
    """Security scan with bandit."""
    subprocess.run(
        [sys.executable, "-m", "bandit", "-r", ".", "-ll"],
        check=True,
    )
    print("bandit passed.")


@task(log_prints=True)
def run_unit_tests():
    """Run unit tests with pytest."""
    subprocess.run([sys.executable, "-m", "pytest", "-q"], check=True)
    print("Unit tests passed.")


@task(log_prints=True)
def prepare_task():
    """Load, clean and split the data."""
    X_train, X_test, y_train, y_test = prepare_data(CSV_PATH)
    print(f"Train: {X_train.shape} | Test: {X_test.shape}")
    return X_train, X_test, y_train, y_test


@task(log_prints=True)
def train_task(X_train, y_train, X_test, y_test):
    """Train GradientBoosting model, save it and track the run in MLflow."""
    model, metrics = train_and_log(
        X_train, y_train, X_test, y_test, model_path=MODEL_PATH, source="prefect"
    )
    print(f"MLflow run logged (R2={metrics['r2']:.4f})")
    return model


@task(log_prints=True)
def evaluate_task(model, X_test, y_test):
    """Evaluate model on the test set."""
    metrics = evaluate_model(model, X_test, y_test)
    print(f"R2  : {metrics['r2']:.4f}")
    print(f"MAE : {metrics['mae']:.0f}")
    print(f"RMSE: {metrics['rmse']:.0f}")
    return metrics


@task(log_prints=True)
def predict_task():
    """Run a sample prediction with the saved model."""
    import pandas as pd

    model = load_model(MODEL_PATH)
    sample = pd.read_csv(CSV_PATH).drop(columns=["id"]).head(1)
    sample["date"] = (sample["date"].astype(str).str[:4] == "2014").astype(int)
    sample = sample.drop(columns=["price"])
    pred = model.predict(sample)[0]
    print(f"Predicted price: ${pred:,.0f}")
    return float(pred)


@task(log_prints=True)
def launch_api():
    """Launch the FastAPI/uvicorn server (blocking)."""
    subprocess.run(
        ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"],
        check=True,
    )


@task(log_prints=True)
def clean_artifacts():
    """Remove generated model file."""
    import os

    if os.path.exists(MODEL_PATH):
        os.remove(MODEL_PATH)
        print(f"Removed {MODEL_PATH}")
    else:
        print("Nothing to clean.")


# ------------------------------------------------------------------
# Flows
# ------------------------------------------------------------------
@flow(name="ml-pipeline-install")
def flow_install():
    install_dependencies()


@flow(name="ml-pipeline-code")
def flow_code():
    format_code()
    check_quality()
    check_security()
    run_unit_tests()


@flow(name="ml-pipeline-prepare")
def flow_prepare():
    prepare_task()


@flow(name="ml-pipeline-train")
def flow_train():
    data = prepare_task()
    train_task(data[0], data[2], data[1], data[3])


@flow(name="ml-pipeline-evaluate")
def flow_evaluate():
    data = prepare_task()
    model = load_model(MODEL_PATH)
    evaluate_task(model, data[1], data[3])


@flow(name="ml-pipeline-predict")
def flow_predict():
    predict_task()


@flow(name="ml-pipeline-test")
def flow_test():
    run_unit_tests()


@flow(name="ml-pipeline-clean")
def flow_clean():
    clean_artifacts()


@flow(name="ml-pipeline-api")
def flow_api():
    launch_api()


@flow(name="ml-pipeline-all")
def flow_all():
    install_dependencies()
    format_code()
    check_quality()
    check_security()
    run_unit_tests()
    data = prepare_task()
    model = train_task(data[0], data[2], data[1], data[3])
    evaluate_task(model, data[1], data[3])
    predict_task()
    # Note: launch_api() is blocking — run it as its own deployment


FLOWS = {
    "install": flow_install,
    "code": flow_code,
    "prepare": flow_prepare,
    "train": flow_train,
    "evaluate": flow_evaluate,
    "predict": flow_predict,
    "test": flow_test,
    "clean": flow_clean,
    "api": flow_api,
    "all": flow_all,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prefect pipeline runner")
    parser.add_argument(
        "--flow",
        choices=list(FLOWS.keys()),
        default="all",
        help="Which flow to run",
    )
    args = parser.parse_args()
    FLOWS[args.flow]()
