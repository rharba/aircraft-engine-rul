"""Integration tests for the DS02 feature pipeline."""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from pandas.testing import assert_frame_equal
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


# Configure project imports
ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from engine_rul.features.pipeline import EngineFeaturePipeline


# Feature configuration
OPS = ["alt", "Mach", "TRA", "T2"]

SENSORS = [
    "T24", "T30", "T48", "T50",
    "P15", "P2", "P21", "P24",
    "Ps30", "P40", "P50",
    "Nf", "Nc", "Wf"
]

RESIDUALS = [f"{s}_residual" for s in SENSORS]


# ============================================================
# Fixtures
# ============================================================

@pytest.fixture
def data():
    """Generate reproducible synthetic engine data."""

    rng = np.random.default_rng(42)

    df = pd.DataFrame(
        rng.normal(size=(24, 18)),
        columns=OPS + SENSORS
    )

    df["unit"] = np.repeat([2, 5, 10], 8)
    df["cycle"] = np.tile(np.arange(1, 9), 3)

    return df


@pytest.fixture
def pipe():
    """Initialize an independent feature pipeline."""

    return EngineFeaturePipeline(
        operating_features=OPS,
        sensor_features=SENSORS
    )


# ============================================================
# Integration tests
# ============================================================

def test_requires_fit(pipe, data):
    """Reject transformation before fitting."""

    with pytest.raises(NotFittedError):
        pipe.transform(data)


def test_schema_and_target_exclusion(pipe, data):
    """Validate output dimensions and target exclusion."""

    expected = pipe.fit_transform(data)

    assert expected.shape == (24, 126)

    assert expected.columns.is_unique

    assert list(expected.columns) == list(
        pipe.get_feature_names_out()
    )

    assert set(expected.columns).isdisjoint(
        ["unit", "cycle", "RUL", *OPS, *SENSORS]
    )

    # Adding the target must not change any feature
    with_target = data.assign(RUL=8 - data["cycle"])

    assert_frame_equal(
        pipe.fit_transform(with_target),
        expected
    )


def test_temporal_features_use_residuals(pipe, data):
    """Validate temporal calculations on normalized sensors."""

    result = pipe.fit_transform(data)

    assert result.isna().sum().sum() == 3 * 350

    for _, block in result.groupby(data["unit"]):

        residual = block["T50_residual"]

        # Validate lag features
        np.testing.assert_allclose(
            block["T50_residual_lag_5"],
            residual.shift(5)
        )

        # Validate rolling mean
        np.testing.assert_allclose(
            block["T50_residual_rolling_mean_3"],
            residual.rolling(3).mean()
        )

        # Validate rolling standard deviation
        np.testing.assert_allclose(
            block["T50_residual_rolling_std_3"],
            residual.rolling(3).std()
        )

        # Validate regression slope
        slope = np.polyfit(
            np.arange(5),
            residual.iloc[-5:],
            1
        )[0]

        assert (
            block["T50_residual_slope_5"].iloc[-1]
            == pytest.approx(slope)
        )


def test_engine_isolation_and_row_order(pipe, data):
    """Verify engine independence and index preservation."""

    pipe.fit(data[data.unit == 2])

    batch = data[data.unit != 2].sample(
        frac=1,
        random_state=42
    )

    result = pipe.transform(batch)

    assert result.index.equals(batch.index)

    for _, engine in batch.groupby("unit"):

        assert_frame_equal(
            result.loc[engine.index],
            pipe.transform(engine)
        )


def test_future_cycles_cannot_change_past(pipe, data):
    """Ensure future observations cannot affect past features."""

    pipe.fit(data[data.unit != 10])

    engine = data[data.unit == 10].copy()

    before = pipe.transform(engine)

    # Artificially modify future sensor measurements
    engine.loc[engine.cycle > 6, "T50"] += 1000

    after = pipe.transform(engine)

    # Historical features must remain unchanged
    assert_frame_equal(
        before.iloc[:6],
        after.iloc[:6]
    )

    # Modified observations must produce different features
    assert not before.iloc[6:].equals(after.iloc[6:])


def test_joblib_round_trip(pipe, data, tmp_path):
    """Verify pipeline serialization and deserialization."""

    pipe.fit(data[data.unit != 10])

    validation = data[data.unit == 10]

    expected = pipe.transform(validation)

    path = tmp_path / "pipeline.joblib"

    joblib.dump(pipe, path)

    loaded_pipeline = joblib.load(path)

    assert_frame_equal(
        loaded_pipeline.transform(validation),
        expected
    )


# ============================================================
# Cross-validation verification
# ============================================================

def check_folds(X):
    """Verify normalization against an independent Ridge model."""

    folds = LeaveOneGroupOut().split(
        X,
        groups=X["unit"]
    )

    outputs = []

    for train_idx, val_idx in folds:

        train = X.iloc[train_idx]
        val = X.iloc[val_idx]

        assert set(train.unit).isdisjoint(val.unit)

        pipe = EngineFeaturePipeline(
            OPS,
            SENSORS
        ).fit(train)

        result = pipe.transform(val)

        assert result.index.equals(val.index)

        # Independent normalization reference
        reference = make_pipeline(
            StandardScaler(),
            Ridge(alpha=1.0)
        )

        reference.fit(
            train[OPS],
            train[SENSORS]
        )

        expected = (
            val[SENSORS].to_numpy()
            - reference.predict(val[OPS])
        )

        np.testing.assert_allclose(
            result[RESIDUALS],
            expected,
            atol=1e-8
        )

        outputs.append(result)

    return pd.concat(
        outputs,
        verify_integrity=True
    ).loc[X.index]


def test_fold_normalization(data):
    """Verify normalization across held-out engines."""

    assert check_folds(data).shape == (24, 126)


def test_ds02_development_cycles():
    """Validate the pipeline on the actual DS02 dataset."""

    path = ROOT / "data/interim/DS02/DS02_dev_cycles.parquet"

    if not path.is_file():
        pytest.skip("Local DS02 development parquet unavailable")

    X = pd.read_parquet(
        path,
        columns=["unit", "cycle", *OPS, *SENSORS]
    )

    assert X["unit"].nunique() == 6

    result = check_folds(X)

    assert result.shape == (446, 126)

    assert result.isna().sum().sum() == 2100