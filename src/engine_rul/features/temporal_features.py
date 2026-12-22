"""Temporal feature engineering for aircraft engine data."""

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class TemporalFeatureTransformer(TransformerMixin, BaseEstimator):
    """Generate historical features independently for each engine."""

    def __init__(
        self,
        sensor_features,
        group_column="unit",
        time_column="cycle",
        lag_periods=(1, 3, 5),
        rolling_windows=(3, 5),
        trend_window=5
    ):
        self.sensor_features = sensor_features
        self.group_column = group_column
        self.time_column = time_column
        self.lag_periods = lag_periods
        self.rolling_windows = rolling_windows
        self.trend_window = trend_window

    def _validate_input(self, X):
        """Validate input structure and temporal integrity."""

        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame.")

        required = [
            self.group_column,
            self.time_column,
            *self.sensor_features
        ]

        if not X.columns.is_unique or not X.index.is_unique:
            raise ValueError("Columns and index must be unique.")

        missing = set(required) - set(X.columns)

        if missing:
            raise ValueError(f"Missing columns: {missing}")

        if X[required].isna().any().any():
            raise ValueError("Missing input values detected.")

        if not np.isfinite(X[list(self.sensor_features)].to_numpy()).all():
            raise ValueError("Non-finite sensor values detected.")

        if X.duplicated(
            subset=[self.group_column, self.time_column]
        ).any():
            raise ValueError("Duplicate engine-cycle pairs detected.")

    def fit(self, X, y=None):
        """Validate configuration and initialize the transformer."""

        self._validate_input(X)

        if not self.sensor_features:
            raise ValueError("At least one sensor is required.")

        if len(set(self.sensor_features)) != len(self.sensor_features):
            raise ValueError("Sensor names must be unique.")

        if any(lag < 1 for lag in self.lag_periods):
            raise ValueError("Lag periods must be positive.")

        if any(window < 2 for window in self.rolling_windows):
            raise ValueError("Rolling windows must be at least 2.")

        if self.trend_window < 2:
            raise ValueError("Trend window must be at least 2.")

        self.sensor_features_ = list(self.sensor_features)

        return self

    def _generate_lags(self, grouped):
        """Generate lag features."""

        return pd.concat(
            [
                grouped.shift(lag).add_suffix(f"_lag_{lag}")
                for lag in self.lag_periods
            ],
            axis=1
        )

    def _generate_rolling(self, grouped):
        """Generate rolling mean and standard deviation."""

        blocks = []

        for window in self.rolling_windows:

            stats = (
                grouped
                .rolling(window=window, min_periods=window)
                .agg(["mean", "std"])
                .droplevel(0)
            )

            stats.columns = [
                f"{sensor}_rolling_{stat}_{window}"
                for sensor, stat in stats.columns
            ]

            blocks.append(stats)

        return pd.concat(blocks, axis=1)

    def _generate_trends(self, grouped):
        """Generate rolling linear regression slopes."""

        time_index = np.arange(self.trend_window, dtype=float)

        centered_time = time_index - time_index.mean()

        denominator = np.sum(centered_time ** 2)

        def calculate_slope(values):
            return np.dot(centered_time, values) / denominator

        return (
            grouped
            .rolling(
                window=self.trend_window,
                min_periods=self.trend_window
            )
            .apply(calculate_slope, raw=True)
            .droplevel(0)
            .add_suffix(f"_slope_{self.trend_window}")
        )

    def transform(self, X):
        """Generate all temporal features without future observations."""

        check_is_fitted(self, "sensor_features_")

        self._validate_input(X)

        # Preserve original row ordering
        original_index = X.index

        # Sort observations chronologically
        data = X.sort_values(
            [self.group_column, self.time_column]
        )

        # Validate cycle continuity
        differences = (
            data.groupby(self.group_column)[self.time_column]
            .diff()
            .dropna()
        )

        if not differences.eq(1).all():
            raise ValueError("Non-consecutive cycles detected.")

        # Group observations independently by engine
        grouped = data.groupby(
            self.group_column
        )[self.sensor_features_]

        # Generate temporal feature families
        temporal_features = pd.concat(
            [
                self._generate_lags(grouped),
                self._generate_rolling(grouped),
                self._generate_trends(grouped)
            ],
            axis=1
        )

        if not temporal_features.columns.is_unique:
            raise ValueError("Duplicate output features detected.")

        # Restore original row ordering
        return temporal_features.reindex(original_index)