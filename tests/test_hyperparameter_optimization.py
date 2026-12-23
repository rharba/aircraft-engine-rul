"""Optuna search spaces and validation metrics."""

import numpy as np
import pytest

from optuna.distributions import FloatDistribution, IntDistribution
from optuna.trial import FixedTrial
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor

from engine_rul.training import hyperparameter_optimization as hpo


RF = dict(
    n_estimators=100,
    max_depth=4,
    min_samples_split=2,
    min_samples_leaf=1,
    max_features=0.7
)

XGB = dict(
    n_estimators=100,
    max_depth=3,
    learning_rate=0.05,
    min_child_weight=1,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=1.0
)


@pytest.fixture
def fold():
    X = np.random.default_rng(42).normal(size=(30, 4))
    y = 12 + 2 * X[:, 0] - X[:, 1]

    return dict(
        X_train=X[:24],
        y_train=y[:24],
        X_val=X[24:],
        y_val=y[24:]
    )


def test_rf_search_space():
    trial = FixedTrial(RF.copy())

    assert hpo.suggest_random_forest_params(trial) == RF

    assert trial.distributions == {
        "n_estimators": IntDistribution(100, 500, step=50),
        "max_depth": IntDistribution(3, 15),
        "min_samples_split": IntDistribution(2, 20),
        "min_samples_leaf": IntDistribution(1, 10),
        "max_features": FloatDistribution(0.3, 1.0),
    }


def test_xgb_search_space():
    trial = FixedTrial(XGB.copy())

    assert hpo.suggest_xgboost_params(trial) == XGB

    assert trial.distributions == {
        "n_estimators": IntDistribution(100, 500, step=50),
        "max_depth": IntDistribution(2, 6),
        "learning_rate": FloatDistribution(0.01, 0.2, log=True),
        "min_child_weight": IntDistribution(1, 15),
        "subsample": FloatDistribution(0.6, 1.0),
        "colsample_bytree": FloatDistribution(0.5, 1.0),
        "reg_alpha": FloatDistribution(1e-4, 10.0, log=True),
        "reg_lambda": FloatDistribution(0.01, 100.0, log=True),
    }


@pytest.mark.parametrize("name,params,cls", [
    ("random_forest", RF, RandomForestRegressor),
    ("xgboost", XGB, XGBRegressor),
])
def test_objective_matches_mae(fold, name, params, cls):
    trial = FixedTrial(params.copy())

    score = hpo.objective(
        trial, name, [fold], random_state=42
    )

    model = cls(**params, random_state=42, n_jobs=-1)

    if name == "xgboost":
        model.set_params(
            tree_method="hist",
            objective="reg:squarederror"
        )

    model.fit(fold["X_train"], fold["y_train"])

    expected = mean_absolute_error(
        fold["y_val"],
        model.predict(fold["X_val"])
    )

    assert score == pytest.approx(expected)

    assert trial.user_attrs[
        "mean_engine_mae"
    ] == pytest.approx(expected)

    assert trial.user_attrs["std_engine_mae"] == 0.0


def test_invalid_model(fold):
    with pytest.raises(ValueError, match="Unsupported model type"):
        hpo.objective(FixedTrial({}), "unknown", [fold])


def test_empty_cache():
    with pytest.raises(ValueError, match="Cached folds cannot be empty"):
        hpo.objective(FixedTrial(RF), "random_forest", [])


def test_invalid_targets(fold):
    fold["y_val"][0] = np.nan

    with pytest.raises(ValueError, match="Invalid validation targets"):
        hpo.objective(FixedTrial(RF), "random_forest", [fold])


def test_weighted_mae(fold):

    def constant_fold(n, target, error):
        return dict(
            fold,
            y_train=np.full(24, target),
            X_val=fold["X_val"][:n],
            y_val=np.full(n, target - error)
        )

    folds = [
        constant_fold(1, 10, 1),
        constant_fold(3, 20, 3)
    ]

    trial = FixedTrial(RF)

    score = hpo.objective(trial, "random_forest", folds)

    assert score == pytest.approx(2.5)

    assert trial.user_attrs[
        "mean_engine_mae"
    ] == pytest.approx(2.0)

    assert trial.user_attrs[
        "std_engine_mae"
    ] == pytest.approx(np.sqrt(2))
