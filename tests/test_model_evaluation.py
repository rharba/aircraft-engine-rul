"""Tests for engine-level RUL evaluation."""

from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from sklearn.dummy import DummyRegressor
from sklearn.model_selection import LeaveOneGroupOut

from engine_rul.evaluation import model_evaluation as ev


@pytest.fixture
def tracking(monkeypatch):
    mock = MagicMock()

    mock.start_run.return_value.__enter__.return_value.info.run_id = "test-run"

    monkeypatch.setattr(ev, "mlflow", mock)

    return mock


@pytest.fixture
def case(tmp_path, tracking):
    lengths = [7, 9, 12]

    units = np.repeat([2, 5, 10], lengths)

    cycles = np.concatenate([
        np.arange(1, n + 1)
        for n in lengths
    ])

    rng = np.random.default_rng(42)
    n = len(units)

    X = pd.DataFrame({
        "unit": units,
        "cycle": cycles,
        "alt": rng.uniform(0, 10000, n),
        "Mach": rng.uniform(0.2, 0.8, n),
        "T50": 500 + cycles + rng.normal(size=n),
        "P50": 100 - cycles + rng.normal(size=n),
    }, index=np.arange(100, 100 + n))

    y = pd.Series(
        np.repeat(lengths, lengths) - cycles,
        index=X.index,
        dtype=float,
        name="RUL"
    )

    splits = list(
        LeaveOneGroupOut().split(X, y, groups=units)
    )

    return dict(
        model=DummyRegressor(strategy="mean"),
        model_name="Dummy",
        X=X,
        y=y,
        cv_splits=splits[::-1],
        experiment_id="1",
        operating_features=["alt", "Mach"],
        sensor_features=["T50", "P50"],
        metrics_dir=tmp_path / "metrics"
    )


@pytest.mark.parametrize("scale", [False, True])
def test_oof_metrics(case, scale):
    result = ev.evaluate_model(
        **case, scale_features=scale
    )

    units = case["X"]["unit"].to_numpy()
    y = case["y"].to_numpy()

    expected = np.array([
        y[units != u].mean()
        for u in units
    ])

    np.testing.assert_allclose(
        result["oof_predictions"],
        expected
    )

    errors = np.abs(y - expected)

    report = result["evaluation_report"]

    assert report["Engine"].tolist() == [10, 5, 2]

    assert report["Training_Cycles"].tolist() == [
        16, 19, 21
    ]

    assert report["Validation_Cycles"].tolist() == [
        12, 9, 7
    ]

    maes = [
        errors[units == u].mean()
        for u in [10, 5, 2]
    ]

    np.testing.assert_allclose(report["MAE"], maes)

    assert result["metrics"] == pytest.approx({
        "oof_mae": errors.mean(),
        "oof_rmse": np.sqrt(np.mean(errors ** 2)),
        "oof_r2": 1 - np.sum(errors ** 2) / np.sum((y - y.mean()) ** 2),
        "mean_engine_mae": np.mean(maes),
        "std_engine_mae": np.std(maes, ddof=1),
    })


def test_training_engines_only(case, monkeypatch):
    seen = []

    original = ev.EngineFeaturePipeline.fit

    def record(self, X, y=None):
        seen.append(set(X["unit"]))
        return original(self, X, y)

    monkeypatch.setattr(
        ev.EngineFeaturePipeline,
        "fit",
        record
    )

    ev.evaluate_model(**case)

    assert seen == [
        {2, 5},
        {2, 10},
        {5, 10}
    ]


def test_csv_exports(case):
    result = ev.evaluate_model(**case)

    frame = case["X"][["unit", "cycle"]].copy()

    frame["Actual_RUL"] = case["y"]
    frame["Predicted_RUL"] = result["oof_predictions"]

    frame["Absolute_Error"] = (
        frame["Actual_RUL"] - frame["Predicted_RUL"]
    ).abs()

    pd.testing.assert_frame_equal(
        result["prediction_report"],
        frame
    )

    for name, data in [
        ("evaluation", result["evaluation_report"]),
        ("predictions", frame)
    ]:
        path = case["metrics_dir"] / f"Dummy_{name}.csv"

        pd.testing.assert_frame_equal(
            pd.read_csv(path),
            data.reset_index(drop=True),
            check_dtype=False
        )


def test_mlflow_logging(case, tracking):
    result = ev.evaluate_model(**case)

    assert result["run_id"] == "test-run"

    tracking.start_run.assert_called_once_with(
        run_name="Dummy",
        experiment_id="1"
    )

    calls = tracking.log_metrics.call_args_list

    assert [
        c.kwargs.get("step") for c in calls
    ] == [1, 2, 3, None]

    tracking.log_metrics.assert_called_with(
        result["metrics"]
    )

    for name in ["evaluation", "predictions"]:
        path = case["metrics_dir"] / f"Dummy_{name}.csv"

        tracking.log_artifact.assert_any_call(
            str(path),
            artifact_path=name
        )


def test_wrong_index(case):
    case["y"] = case["y"].iloc[::-1]

    with pytest.raises(ValueError, match="indices must match"):
        ev.evaluate_model(**case)


def test_target_leakage(case):
    case["X"]["RUL"] = case["y"]

    with pytest.raises(ValueError, match="Target leakage"):
        ev.evaluate_model(**case)


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_invalid_target(case, value):
    case["y"].iloc[0] = value

    with pytest.raises(ValueError, match="Invalid target values"):
        ev.evaluate_model(**case)


def test_engine_leakage(case):
    train, val = case["cv_splits"][0]

    case["cv_splits"][0] = (
        np.append(train, val[0]),
        val[1:]
    )

    with pytest.raises(ValueError, match="Engine leakage"):
        ev.evaluate_model(**case)


def test_multiple_validation_engines(case):
    train, val = case["cv_splits"][0]

    case["cv_splits"][0] = (val, train)

    with pytest.raises(ValueError, match="one validation engine"):
        ev.evaluate_model(**case)


@pytest.mark.parametrize("problem", ["missing", "duplicate"])
def test_validation_coverage(case, problem):
    splits = case["cv_splits"]

    if problem == "missing":
        splits.pop()
    else:
        splits.append(splits[0])

    with pytest.raises(ValueError, match="validated exactly once"):
        ev.evaluate_model(**case)


def test_invalid_predictions(case):

    class InvalidRegressor(DummyRegressor):

        def predict(self, X):
            return np.full(len(X), np.nan)

    case["model"] = InvalidRegressor()

    with pytest.raises(ValueError, match="Invalid model predictions"):
        ev.evaluate_model(**case)
