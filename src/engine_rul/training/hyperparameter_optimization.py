"""Hyperparameter optimization for aircraft engine RUL prediction."""

import numpy as np
import optuna

from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

import mlflow
from optuna.trial import FixedTrial, TrialState


def suggest_random_forest_params(
    trial: optuna.trial.BaseTrial
) -> dict:
    """Define the Random Forest search space."""

    return {
        "n_estimators": trial.suggest_int(
            "n_estimators", 100, 500, step=50
        ),
        "max_depth": trial.suggest_int(
            "max_depth", 3, 15
        ),
        "min_samples_split": trial.suggest_int(
            "min_samples_split", 2, 20
        ),
        "min_samples_leaf": trial.suggest_int(
            "min_samples_leaf", 1, 10
        ),
        "max_features": trial.suggest_float(
            "max_features", 0.3, 1.0
        ),
    }


def suggest_xgboost_params(
    trial: optuna.trial.BaseTrial
) -> dict:
    """Define the XGBoost search space."""

    return {
        "n_estimators": trial.suggest_int(
            "n_estimators", 100, 500, step=50
        ),
        "max_depth": trial.suggest_int(
            "max_depth", 2, 6
        ),
        "learning_rate": trial.suggest_float(
            "learning_rate", 0.01, 0.2, log=True
        ),
        "min_child_weight": trial.suggest_int(
            "min_child_weight", 1, 15
        ),
        "subsample": trial.suggest_float(
            "subsample", 0.6, 1.0
        ),
        "colsample_bytree": trial.suggest_float(
            "colsample_bytree", 0.5, 1.0
        ),
        "reg_alpha": trial.suggest_float(
            "reg_alpha", 1e-4, 10.0, log=True
        ),
        "reg_lambda": trial.suggest_float(
            "reg_lambda", 0.01, 100.0, log=True
        ),
    }


def objective(
    trial: optuna.trial.BaseTrial,
    model_type: str,
    cached_folds: list,
    random_state: int = 42,
) -> float:
    """Minimize pooled MAE across the inner validation folds."""

    if not cached_folds:
        raise ValueError("Cached folds cannot be empty.")

    # Select model and search space
    if model_type == "random_forest":

        model_class = RandomForestRegressor

        params = suggest_random_forest_params(trial)

        params["bootstrap"] = True

    elif model_type == "xgboost":

        model_class = XGBRegressor

        params = suggest_xgboost_params(trial)

        params.update(
            objective="reg:squarederror",
            tree_method="hist",
            verbosity=0
        )

    else:
        raise ValueError(
            f"Unsupported model type: {model_type}"
        )

    # Initialize error tracking
    total_error = 0.0
    total_samples = 0
    fold_maes = []

    # Evaluate independent inner folds
    for step, fold in enumerate(cached_folds):

        # Validate target values
        y_val = np.asarray(
            fold["y_val"],
            dtype=float
        )

        if (
            y_val.ndim != 1
            or y_val.size == 0
            or not np.isfinite(y_val).all()
        ):
            raise ValueError(
                f"Invalid validation targets in fold {step + 1}."
            )

        # Create a fresh model for each fold
        model = model_class(
            **params,
            random_state=random_state,
            n_jobs=-1
        )

        # Train model
        model.fit(
            fold["X_train"],
            fold["y_train"]
        )

        # Generate validation predictions
        predictions = model.predict(
            fold["X_val"]
        )

        # Validate predictions
        if (
            predictions.shape != y_val.shape
            or not np.isfinite(predictions).all()
        ):
            raise ValueError(
                f"Invalid predictions in fold {step + 1}."
            )

        # Compute absolute errors
        errors = np.abs(y_val - predictions)

        total_error += float(errors.sum())
        total_samples += y_val.size

        fold_maes.append(
            float(errors.mean())
        )

        # Report intermediate performance
        trial.report(
            total_error / total_samples,
            step=step
        )

        # Stop unpromising trials when pruning is enabled
        if trial.should_prune():
            raise optuna.TrialPruned()

    # Store additional diagnostic metrics
    trial.set_user_attr(
        "mean_engine_mae",
        float(np.mean(fold_maes))
    )

    trial.set_user_attr(
        "std_engine_mae",
        float(np.std(fold_maes, ddof=1))
        if len(fold_maes) > 1 else 0.0
    )

    # Return pooled out-of-fold MAE
    return total_error / total_samples

def run_optimization_study(
    model_type: str,
    outer_fold: int,
    cached_folds: list,
    initial_params: dict,
    storage: str,
    experiment_id: str,
    n_trials: int = 20,
    n_startup_trials: int = 5,
    random_state: int = 42,
    study_version: str = "v1"
) -> optuna.study.Study:
    """Run and track an independent Optuna study."""

    if not cached_folds:
        raise ValueError("Cached folds cannot be empty.")

    if n_trials <= 0:
        raise ValueError("n_trials must be positive.")

    # Extract initial search-space parameters
    fixed_trial = FixedTrial(initial_params)

    if model_type == "random_forest":
        baseline_params = suggest_random_forest_params(
            fixed_trial
        )

    elif model_type == "xgboost":
        baseline_params = suggest_xgboost_params(
            fixed_trial
        )

    else:
        raise ValueError(
            f"Unsupported model type: {model_type}"
        )

    # Define a unique study name
    study_name = (
        f"DS02_{model_type}_"
        f"outer_fold_{outer_fold}_{study_version}"
    )

    # Configure Bayesian optimization
    sampler = optuna.samplers.TPESampler(
        seed=random_state + outer_fold,
        n_startup_trials=n_startup_trials
    )

    # Create or reload persistent study
    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        direction="minimize",
        sampler=sampler,
        pruner=optuna.pruners.NopPruner(),
        load_if_exists=True
    )

    # Include initial model configuration
    if len(study.trials) == 0:
        study.enqueue_trial(baseline_params)

    # Count completed trials
    completed_trials = len(
        study.get_trials(
            deepcopy=False,
            states=(TrialState.COMPLETE,)
        )
    )

    remaining_trials = max(
        0,
        n_trials - completed_trials
    )

    # Track optimization with MLflow
    with mlflow.start_run(
        experiment_id=experiment_id,
        run_name=study_name
    ) as run:

        mlflow.log_params({
            "dataset": "NASA N-CMAPSS DS02",
            "model_type": model_type,
            "outer_fold": outer_fold,
            "inner_folds": len(cached_folds),
            "sampler": "TPESampler",
            "pruner": "NopPruner",
            "target_trials": n_trials,
            "startup_trials": n_startup_trials,
            "random_state": random_state,
            "sampler_seed": random_state + outer_fold,
            "objective": "minimize_inner_mae",
            "study_version": study_version
        })

        # Execute remaining trials
        if remaining_trials > 0:

            study.optimize(
                lambda trial: objective(
                    trial=trial,
                    model_type=model_type,
                    cached_folds=cached_folds,
                    random_state=random_state
                ),
                n_trials=remaining_trials,
                n_jobs=1,
                show_progress_bar=True
            )

        # Retrieve completed trials
        completed = study.get_trials(
            deepcopy=False,
            states=(TrialState.COMPLETE,)
        )

        if not completed:
            raise RuntimeError(
                "No completed trials available."
            )

        # Record optimization history
        for trial in completed:

            mlflow.log_metric(
                "trial_inner_mae",
                trial.value,
                step=trial.number
            )

        # Log best hyperparameters
        mlflow.log_params({
            f"best_{key}": value
            for key, value in study.best_params.items()
        })

        # Log best validation metrics
        mlflow.log_metrics({
            "best_inner_mae": study.best_value,
            "completed_trials": len(completed),
            "best_trial_number": study.best_trial.number,
            "best_mean_engine_mae": (
                study.best_trial.user_attrs["mean_engine_mae"]
            ),
            "best_std_engine_mae": (
                study.best_trial.user_attrs["std_engine_mae"]
            )
        })

        # Save optimization history as CSV artifact
        trials_report = study.trials_dataframe()

        mlflow.log_text(
            trials_report.to_csv(index=False),
            "optimization/trials_history.csv"
        )

        # Save best parameters as JSON artifact
        mlflow.log_dict(
            study.best_params,
            "optimization/best_parameters.json"
        )

        print(f"\nStudy: {study_name}")
        print(f"Completed trials: {len(completed)}")
        print(f"Best inner MAE: {study.best_value:.4f}")
        print(f"MLflow Run ID: {run.info.run_id}")

    return study