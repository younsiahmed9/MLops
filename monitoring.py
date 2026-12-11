"""
monitoring.py
Workshop 7 - send MLflow runs and API predictions to Elasticsearch so they can
be explored in Kibana.

Indices:
    mlflow-metrics   one document per MLflow run (params, metrics, status, ...)
    api-predictions  one document per /predict call (inputs, prediction, latency)

Every function is best effort: if Elasticsearch is down, training and the API
keep working and only a warning is printed.
"""

import os
import time
from datetime import datetime, timezone

ES_URL = os.getenv("ELASTICSEARCH_URL", "http://localhost:9200")
RUNS_INDEX = os.getenv("ES_RUNS_INDEX", "mlflow-metrics")
PREDICTIONS_INDEX = os.getenv("ES_PREDICTIONS_INDEX", "api-predictions")

RUNS_MAPPING = {
    "properties": {
        "@timestamp": {"type": "date"},
        "run_id": {"type": "keyword"},
        "run_name": {"type": "keyword"},
        "experiment_id": {"type": "keyword"},
        "experiment_name": {"type": "keyword"},
        "status": {"type": "keyword"},
        "source": {"type": "keyword"},
        "duration_seconds": {"type": "float"},
        "metric_r2": {"type": "float"},
        "metric_mae": {"type": "float"},
        "metric_rmse": {"type": "float"},
        "param_n_estimators": {"type": "keyword"},
        "param_max_depth": {"type": "keyword"},
        "param_learning_rate": {"type": "keyword"},
        "param_min_samples_split": {"type": "keyword"},
        "model_name": {"type": "keyword"},
        "model_version": {"type": "keyword"},
        "params": {"type": "object"},
        "metrics": {"type": "object"},
    }
}

PREDICTIONS_MAPPING = {
    "properties": {
        "@timestamp": {"type": "date"},
        "metric_prediction": {"type": "float"},
        "latency_ms": {"type": "float"},
        "model_source": {"type": "keyword"},
        "status": {"type": "keyword"},
        "error": {"type": "text"},
        "features": {"type": "object"},
    }
}

_client = None
_ready_indices = set()  # indices already checked/created in this process


def get_client():
    """Return a cached Elasticsearch client, or None if unavailable."""
    global _client
    if _client is None:
        try:
            from elasticsearch import Elasticsearch

            _client = Elasticsearch(ES_URL, request_timeout=5)
        except Exception as exc:  # package missing, bad URL, ...
            print(f"[monitoring] Elasticsearch client unavailable: {exc}")
            return None
    return _client


def ensure_index(name, mapping):
    """Create the index with its mapping if it does not exist yet."""
    if name in _ready_indices:
        return True
    es = get_client()
    if es is None:
        return False
    try:
        if not es.indices.exists(index=name):
            es.indices.create(
                index=name,
                settings={"number_of_shards": 1, "number_of_replicas": 0},
                mappings=mapping,
            )
            print(f"[monitoring] created index {name}")
    except Exception as exc:
        # several requests may race to create it: "already exists" is fine
        if "resource_already_exists_exception" not in str(exc):
            print(f"[monitoring] cannot reach Elasticsearch at {ES_URL}: {exc}")
            return False
    _ready_indices.add(name)
    return True


def _now():
    return datetime.now(timezone.utc).isoformat()


def log_run_to_es(run_id, source="training", model_version=None):
    """Read a finished run back from MLflow and index it in Elasticsearch."""
    if not ensure_index(RUNS_INDEX, RUNS_MAPPING):
        return None
    try:
        from mlflow.tracking import MlflowClient

        client = MlflowClient()
        run = client.get_run(run_id)
        exp = client.get_experiment(run.info.experiment_id)
        info, data = run.info, run.data
        end = info.end_time or int(time.time() * 1000)
        doc = {
            "@timestamp": datetime.fromtimestamp(
                end / 1000, tz=timezone.utc
            ).isoformat(),
            "run_id": info.run_id,
            "run_name": info.run_name,
            "experiment_id": info.experiment_id,
            "experiment_name": exp.name if exp else None,
            "status": info.status,
            "source": source,
            "duration_seconds": (end - info.start_time) / 1000.0,
            "model_name": os.getenv("REGISTERED_MODEL_NAME", "house_price_gbr"),
            "model_version": model_version,
            "params": dict(data.params),
            "metrics": dict(data.metrics),
        }
        doc.update({f"metric_{k}": v for k, v in data.metrics.items()})
        doc.update({f"param_{k}": v for k, v in data.params.items()})
        get_client().index(index=RUNS_INDEX, id=info.run_id, document=doc)
        print(f"[monitoring] run {info.run_id} sent to {RUNS_INDEX}")
        return doc
    except Exception as exc:
        print(f"[monitoring] failed to send run {run_id}: {exc}")
        return None


def log_prediction(features, prediction=None, latency_ms=None,
                   model_source=None, error=None):
    """Index one API prediction (or failed prediction)."""
    if not ensure_index(PREDICTIONS_INDEX, PREDICTIONS_MAPPING):
        return
    try:
        get_client().index(
            index=PREDICTIONS_INDEX,
            document={
                "@timestamp": _now(),
                "metric_prediction": prediction,
                "latency_ms": latency_ms,
                "model_source": model_source,
                "status": "error" if error else "ok",
                "error": error,
                "features": features,
            },
        )
    except Exception as exc:
        print(f"[monitoring] failed to send prediction: {exc}")
