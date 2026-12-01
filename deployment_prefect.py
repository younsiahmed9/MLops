"""
deployment_prefect.py
Registers deployments for each flow on the local Prefect server,
including a daily schedule for the full pipeline.

Run this in Terminal 2 (the "worker") while `prefect server start`
is running in Terminal 1.

    prefect config set PREFECT_API_URL="http://127.0.0.1:4200/api"
    python deployment_prefect.py
"""

from prefect import serve

from pipeline_prefect import (
    flow_all,
    flow_install,
    flow_code,
    flow_prepare,
    flow_train,
    flow_evaluate,
    flow_predict,
    flow_test,
    flow_clean,
    # flow_api,   # blocking — keep it out of `serve`; run it standalone
)

if __name__ == "__main__":
    serve(
        # Full pipeline: every day at 02:00
        flow_all.to_deployment(
            name="ml-pipeline-all",
            cron="0 2 * * *",
            tags=["full-pipeline", "mlops"],
        ),
        flow_install.to_deployment(
            name="ml-pipeline-install",
            tags=["setup", "mlops"],
        ),
        flow_code.to_deployment(
            name="ml-pipeline-code",
            tags=["quality", "mlops"],
        ),
        flow_prepare.to_deployment(
            name="ml-pipeline-prepare",
            tags=["data", "mlops"],
        ),
        flow_train.to_deployment(
            name="ml-pipeline-train",
            tags=["training", "mlops"],
        ),
        flow_evaluate.to_deployment(
            name="ml-pipeline-evaluate",
            tags=["evaluation", "mlops"],
        ),
        flow_predict.to_deployment(
            name="ml-pipeline-predict",
            tags=["inference", "mlops"],
        ),
        flow_test.to_deployment(
            name="ml-pipeline-test",
            tags=["testing", "mlops"],
        ),
        flow_clean.to_deployment(
            name="ml-pipeline-clean",
            tags=["maintenance", "mlops"],
        ),
    )
