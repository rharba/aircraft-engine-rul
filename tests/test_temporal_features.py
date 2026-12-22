
"""Unit tests for temporal feature engineering."""

import numpy as np
import pandas as pd
import pytest

from engine_rul.features.temporal_features import (
    TemporalFeatureTransformer
)


@pytest.fixture
def engine_data():
    """Create two independent synthetic engine histories."""

    return pd.DataFrame({
        "unit": [1] * 8 + [2] * 8,
        "cycle": list(range(1, 9)) * 2,
        "sensor": list(range(1, 9))
        + list(range(101, 109))
    })


@pytest.fixture
def transformer():
    """Initialize the temporal feature transformer."""

    return TemporalFeatureTransformer(
        sensor_features=["sensor"],
        lag_periods=(1, 3, 5),
        rolling_windows=(3, 5),
        trend_window=5
    )


def test_feature_dimensions(engine_data, transformer):
    """Verify the expected number of generated features."""

    result = transformer.fit_transform(engine_data)

    assert result.shape == (16, 8)


def test_lag_values(engine_data, transformer):
    """Verify historical lag calculations."""

    result = transformer.fit_transform(engine_data)

    assert result.loc[5, "sensor_lag_1"] == 5
    assert result.loc[5, "sensor_lag_3"] == 3
    assert result.loc[5, "sensor_lag_5"] == 1


def test_rolling_statistics(engine_data, transformer):
    """Verify rolling mean and standard deviation."""

    result = transformer.fit_transform(engine_data)

    assert result.loc[4, "sensor_rolling_mean_5"] == 3

    assert result.loc[
        4, "sensor_rolling_std_5"
    ] == pytest.approx(np.sqrt(2.5))


def test_trend_slope(engine_data, transformer):
    """Verify the slope of a linear sensor trajectory."""

    result = transformer.fit_transform(engine_data)

    assert result.loc[4, "sensor_slope_5"] == pytest.approx(1.0)


def test_engine_isolation(engine_data, transformer):
    """Ensure that engine histories remain independent."""

    result = transformer.fit_transform(engine_data)

    assert pd.isna(result.loc[8, "sensor_lag_1"])
    assert result.loc[9, "sensor_lag_1"] == 101


def test_temporal_causality(engine_data, transformer):
    """Ensure future observations cannot affect past features."""

    full_result = transformer.fit_transform(engine_data)

    historical_data = engine_data[
        engine_data["cycle"] <= 6
    ]

    historical_result = transformer.transform(
        historical_data
    )

    pd.testing.assert_frame_equal(
        historical_result,
        full_result.loc[historical_data.index]
    )


def test_row_alignment(engine_data, transformer):
    """Verify output alignment after input shuffling."""

    reference = transformer.fit_transform(engine_data)

    shuffled = engine_data.sample(
        frac=1,
        random_state=42
    )

    result = transformer.transform(shuffled)

    assert result.index.equals(shuffled.index)

    pd.testing.assert_frame_equal(
        result.reindex(engine_data.index),
        reference
    )


def test_structural_missing_values(engine_data, transformer):
    """Verify the expected warm-up missing values."""

    result = transformer.fit_transform(engine_data)

    assert result.isna().sum().sum() == 50


def test_duplicate_cycles(engine_data, transformer):
    """Reject duplicate engine-cycle observations."""

    invalid_data = pd.concat(
        [engine_data, engine_data.iloc[[0]]],
        ignore_index=True
    )

    with pytest.raises(ValueError, match="Duplicate"):
        transformer.fit_transform(invalid_data)


def test_non_consecutive_cycles(engine_data, transformer):
    """Reject discontinuous engine histories."""

    invalid_data = engine_data.drop(index=2)

    with pytest.raises(ValueError, match="Non-consecutive"):
        transformer.fit_transform(invalid_data)
