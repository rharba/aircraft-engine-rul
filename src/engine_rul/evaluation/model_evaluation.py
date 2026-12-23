"""Reusable model evaluation framework for engine RUL prediction."""

from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    r2_score
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..features.pipeline import EngineFeaturePipeline


def evaluate_model(
    model,
    model_name,
    X,
    y,
    cv_splits,
    operating_features,
    sensor_features,
    experiment_id,
    metrics_dir,
    scale_features=False
):
    """Evaluate a regression model using engine-level cross-validation."""

    # Validate inputs
    if not X.index.equals(y.index):
        raise ValueError("X and y indices must match.")

    if "RUL" in X.columns:
        raise ValueError("Target leakage detected.")

    if not np.isfinite(y.to_numpy()).all():
        raise ValueError("Invalid target values.")

    metrics_dir = Path(metrics_dir)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    # Initialize prediction storage
    oof_predictions = np.full(len(y), np.nan)

    validation_counts = np.zeros(len(y), dtype=int)

    fold_results = []

    # Build feature engineering pipeline
    feature_pipeline = EngineFeaturePipeline(
        operating_features=operating_features,
        sensor_features=sensor_features
    )

    # Build complete machine learning pipeline
    pipeline = Pipeline(
        steps=[
            ("features", feature_pipeline),

            ("imputer", SimpleImputer(strategy="median")),

            (
                "scaler",
                StandardScaler() if scale_features
                else "passthrough"
            ),

            ("model", model)
        ]
    )

    # Start MLflow experiment run
    with mlflow.start_run(
        run_name=model_name,
        experiment_id=experiment_id
    ) as run:

        # Log experiment configuration
        mlflow.log_params({
            "model": model.__class__.__name__,
            "dataset": "NASA N-CMAPSS DS02",
            "validation": "LeaveOneGroupOut",
            "n_folds": len(cv_splits),
            "n_samples": len(X),
            "n_engines": X["unit"].nunique(),
            "scaling": scale_features,
            "imputation": "median"
        })

        # Log model hyperparameters
        model_params = {
            f"model_{key}": str(value)
            for key, value in model.get_params(
                deep=False
            ).items()
            if isinstance(
                value,
                (str, int, float, bool, type(None))
            )
        }

        mlflow.log_params(model_params)

        # Cross-validation loop
        for fold, (train_idx, val_idx) in enumerate(
            cv_splits, start=1
        ):

            X_train = X.iloc[train_idx]
            X_val = X.iloc[val_idx]

            y_train = y.iloc[train_idx]
            y_val = y.iloc[val_idx]

            # Verify engine separation
            train_engines = set(X_train["unit"])
            val_engines = set(X_val["unit"])

            if not train_engines.isdisjoint(val_engines):
                raise ValueError("Engine leakage detected.")

            if len(val_engines) != 1:
                raise ValueError(
                    "Each fold must contain one validation engine."
                )

            # Create an independent pipeline
            fold_pipeline = clone(pipeline)

            # Fit exclusively on training engines
            fold_pipeline.fit(X_train, y_train)

            # Predict validation engine RUL
            predictions = fold_pipeline.predict(X_val)

            if not np.isfinite(predictions).all():
                raise ValueError("Invalid model predictions.")

            # Store out-of-fold predictions
            oof_predictions[val_idx] = predictions

            np.add.at(validation_counts, val_idx, 1)

            # Compute fold metrics
            mae = mean_absolute_error(
                y_val, predictions
            )

            rmse = root_mean_squared_error(
                y_val, predictions
            )

            r2 = r2_score(
                y_val, predictions
            )

            # Store engine-level results
            fold_results.append({
                "Fold": fold,
                "Engine": X_val["unit"].iloc[0],
                "Training_Cycles": len(train_idx),
                "Validation_Cycles": len(val_idx),
                "MAE": mae,
                "RMSE": rmse,
                "R2": r2
            })

            # Log fold metrics
            mlflow.log_metrics(
                {
                    "fold_mae": mae,
                    "fold_rmse": rmse,
                    "fold_r2": r2
                },
                step=fold
            )

        # Validate prediction coverage
        if not np.all(validation_counts == 1):
            raise ValueError(
                "Each observation must be validated exactly once."
            )

        if not np.isfinite(oof_predictions).all():
            raise ValueError("Incomplete OOF predictions.")

        # Build evaluation report
        evaluation_report = pd.DataFrame(fold_results)

        # Calculate global metrics
        metrics = {
            "oof_mae": mean_absolute_error(
                y, oof_predictions
            ),

            "oof_rmse": root_mean_squared_error(
                y, oof_predictions
            ),

            "oof_r2": r2_score(
                y, oof_predictions
            ),

            "mean_engine_mae": (
                evaluation_report["MAE"].mean()
            ),

            "std_engine_mae": (
                evaluation_report["MAE"].std()
            )
        }

        # Log global performance
        mlflow.log_metrics(metrics)

        # Build prediction report
        prediction_report = X[["unit", "cycle"]].copy()

        prediction_report["Actual_RUL"] = y.to_numpy()

        prediction_report["Predicted_RUL"] = oof_predictions

        prediction_report["Absolute_Error"] = np.abs(
            y.to_numpy() - oof_predictions
        )

        # Define output paths
        evaluation_path = (
            metrics_dir / f"{model_name}_evaluation.csv"
        )

        prediction_path = (
            metrics_dir / f"{model_name}_predictions.csv"
        )

        # Save reports locally
        evaluation_report.to_csv(
            evaluation_path,
            index=False
        )

        prediction_report.to_csv(
            prediction_path,
            index=False
        )

        # Upload reports to MLflow
        mlflow.log_artifact(
            str(evaluation_path),
            artifact_path="evaluation"
        )

        mlflow.log_artifact(
            str(prediction_path),
            artifact_path="predictions"
        )

        run_id = run.info.run_id

    # Return structured results
    return {
        "model_name": model_name,
        "run_id": run_id,
        "metrics": metrics,
        "evaluation_report": evaluation_report,
        "prediction_report": prediction_report,
        "oof_predictions": oof_predictions
    }