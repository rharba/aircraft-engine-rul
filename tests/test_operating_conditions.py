"""Unit tests for operating condition normalization."""

import numpy as np
import pandas as pd
import pytest

from sklearn.exceptions import NotFittedError

from engine_rul.features.operating_conditions import (
    OperatingConditionNormalizer
)


@pytest.fixture
def operating_data():
    """Create synthetic operating conditions and sensor data."""

    altitude = np.linspace(0, 10000, 20)
    mach = np.linspace(0.2, 0.8, 20)

    return pd.DataFrame({
        "alt": altitude,
        "Mach": mach,
        "T50": 500 + 0.02 * altitude + 30 * mach,
        "P50": 100 + 0.01 * altitude + 10 * mach
    })


@pytest.fixture
def normalizer():
    """Initialize the operating condition normalizer."""

    return OperatingConditionNormalizer(
        operating_features=["alt", "Mach"],
        sensor_features=["T50", "P50"],
        alpha=1.0
    )


def test_feature_dimensions(operating_data, normalizer):
    """Verify output dimensionality."""

    result = normalizer.fit_transform(operating_data)

    assert result.shape == (20, 2)


def test_feature_names(operating_data, normalizer):
    """Verify residual feature names."""

    result = normalizer.fit_transform(operating_data)

    expected = ["T50_residual", "P50_residual"]

    assert result.columns.tolist() == expected
    assert normalizer.get_feature_names_out().tolist() == expected


def test_index_preservation(operating_data, normalizer):
    """Ensure observation indices are preserved."""

    data = operating_data.sample(
        frac=1,
        random_state=42
    )

    result = normalizer.fit_transform(data)

    assert result.index.equals(data.index)


def test_numerical_integrity(operating_data, normalizer):
    """Ensure residual values are finite."""

    result = normalizer.fit_transform(operating_data)

    assert np.isfinite(result.to_numpy()).all()


def test_residual_calculation(operating_data, normalizer):
    """Verify residual calculation against model predictions."""

    normalizer.fit(operating_data)

    predictions = normalizer.model_.predict(
        operating_data[["alt", "Mach"]]
    )

    expected = (
        operating_data[["T50", "P50"]].to_numpy()
        - predictions
    )

    result = normalizer.transform(operating_data)

    np.testing.assert_allclose(
        result.to_numpy(),
        expected
    )


def test_operating_effect_reduction(
    operating_data,
    normalizer
):
    """Verify reduction of operating-driven sensor variance."""

    result = normalizer.fit_transform(operating_data)

    for sensor in ["T50", "P50"]:

        original_variance = operating_data[sensor].var()
        residual_variance = result[f"{sensor}_residual"].var()

        assert residual_variance < original_variance


def test_no_refitting_on_validation(
    operating_data,
    normalizer
):
    """Ensure validation data cannot modify fitted parameters."""

    train = operating_data.iloc[:15]
    validation = operating_data.iloc[15:].copy()

    normalizer.fit(train)

    scaler = normalizer.model_.named_steps["standardscaler"]
    ridge = normalizer.model_.named_steps["ridge"]

    original_mean = scaler.mean_.copy()
    original_scale = scaler.scale_.copy()
    original_coef = ridge.coef_.copy()
    original_intercept = ridge.intercept_.copy()

    validation["T50"] += 1000

    normalizer.transform(validation)

    np.testing.assert_array_equal(
        scaler.mean_,
        original_mean
    )

    np.testing.assert_array_equal(
        scaler.scale_,
        original_scale
    )

    np.testing.assert_array_equal(
        ridge.coef_,
        original_coef
    )

    np.testing.assert_array_equal(
        ridge.intercept_,
        original_intercept
    )


def test_transform_before_fit(operating_data, normalizer):
    """Reject transformation before fitting."""

    with pytest.raises(NotFittedError):
        normalizer.transform(operating_data)


def test_missing_features(operating_data, normalizer):
    """Reject missing required features."""

    invalid_data = operating_data.drop(columns=["alt"])

    with pytest.raises(ValueError, match="Missing"):
        normalizer.fit(invalid_data)


def test_duplicate_columns(operating_data, normalizer):
    """Reject duplicate input column names."""

    invalid_data = pd.concat(
        [operating_data, operating_data[["T50"]]],
        axis=1
    )

    with pytest.raises(ValueError, match="unique"):
        normalizer.fit(invalid_data)