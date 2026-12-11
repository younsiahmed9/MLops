"""
main.py
Runs the steps of the pipeline from the command line.

Examples:
    python main.py --prepare
    python main.py --train
    python main.py --evaluate
    python main.py --train --evaluate
    python main.py --train --n-estimators 200 --max-depth 4   # new MLflow run

Every --train run is tracked in MLflow (params, metrics, model, artifact).
View the runs with:
    mlflow ui --backend-store-uri sqlite:///mlflow.db
"""

import argparse

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    train_and_log,
)


def parse_args():
    parser = argparse.ArgumentParser(description="House price ML pipeline")
    parser.add_argument("--data", default="kc_house_data.csv", help="CSV path")
    parser.add_argument("--model-path", default="model.joblib", help="model file")
    parser.add_argument("--prepare", action="store_true", help="load and split data")
    parser.add_argument(
        "--train", action="store_true", help="train, save and log the model to MLflow"
    )
    parser.add_argument("--evaluate", action="store_true", help="evaluate saved model")
    # Hyperparameters (each combination becomes a separate MLflow run)
    parser.add_argument("--n-estimators", type=int, default=400)
    parser.add_argument("--max-depth", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--min-samples-split", type=int, default=2)
    return parser.parse_args()


def main():
    args = parse_args()

    if not (args.prepare or args.train or args.evaluate):
        print("Nothing to do. Use --prepare, --train and/or --evaluate.")
        return

    # Same seed in prepare_data() -> same split on every run,
    # so --evaluate always tests on rows the model never saw.
    X_train, X_test, y_train, y_test = prepare_data(args.data)

    if args.prepare:
        print(f"Train set: {X_train.shape} | Test set: {X_test.shape}")

    if args.train:
        print("Training model (tracked in MLflow)...")
        _, metrics = train_and_log(
            X_train,
            y_train,
            X_test,
            y_test,
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            learning_rate=args.learning_rate,
            min_samples_split=args.min_samples_split,
            model_path=args.model_path,
        )
        print(f"Logged run -> R2={metrics['r2']:.4f}")

    if args.evaluate:
        try:
            model = load_model(args.model_path)
        except FileNotFoundError as err:
            print(err)
            return
        metrics = evaluate_model(model, X_test, y_test)
        print(f"R2   : {metrics['r2']:.4f}")
        print(f"MAE  : {metrics['mae']:,.0f}")
        print(f"RMSE : {metrics['rmse']:,.0f}")


if __name__ == "__main__":
    main()
