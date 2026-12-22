
"""Feature engineering pipeline for aircraft engine RUL prediction."""

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from .operating_conditions import OperatingConditionNormalizer
from .temporal_features import TemporalFeatureTransformer


class EngineFeaturePipeline(TransformerMixin, BaseEstimator):
    """Combine operating condition normalization and temporal features."""

    def __init__(
        self,
        operating_features,
        sensor_features,
        group_column="unit",
        time_column="cycle",
        alpha=1.0,
        lag_periods=(1, 3, 5),
        rolling_windows=(3, 5),
        trend_window=5
    ):
        self.operating_features = operating_features
        self.sensor_features = sensor_features
        self.group_column = group_column
        self.time_column = time_column
        self.alpha = alpha
        self.lag_periods = lag_periods
        self.rolling_windows = rolling_windows
        self.trend_window = trend_window

    def _validate_input(self, X):
        """Validate the input DataFrame."""

        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame.")

        if not X.columns.is_unique or not X.index.is_unique:
            raise ValueError("Columns and index must be unique.")

        required = [
            self.group_column,
            self.time_column,
            *self.operating_features,
            *self.sensor_features
        ]

        missing = set(required) - set(X.columns)

        if missing:
            raise ValueError(f"Missing columns: {missing}")

        if X[required].isna().any().any():
            raise ValueError("Missing input values detected.")

        numeric_features = [
            self.time_column,
            *self.operating_features,
            *self.sensor_features
        ]

        if not np.isfinite(X[numeric_features].to_numpy()).all():
            raise ValueError("Non-finite input values detected.")

    def _prepare_temporal_input(self, X, residuals):
        """Combine engine identifiers with normalized sensors."""

        return pd.concat(
            [
                X[[self.group_column, self.time_column]],
                residuals
            ],
            axis=1
        )

    def fit(self, X, y=None):
        """Fit feature engineering components on training data."""

        self._validate_input(X)

        normalizer = OperatingConditionNormalizer(
            operating_features=self.operating_features,
            sensor_features=self.sensor_features,
            alpha=self.alpha
        )

        residuals = normalizer.fit_transform(X)

        temporal_input = self._prepare_temporal_input(
            X, residuals
        )

        temporal_transformer = TemporalFeatureTransformer(
            sensor_features=list(residuals.columns),
            group_column=self.group_column,
            time_column=self.time_column,
            lag_periods=self.lag_periods,
            rolling_windows=self.rolling_windows,
            trend_window=self.trend_window
        )

        temporal_transformer.fit(temporal_input)

        temporal_features = temporal_transformer.transform(
            temporal_input
        )

        self.normalizer_ = normalizer
        self.temporal_transformer_ = temporal_transformer

        self.feature_names_out_ = np.array(
            [
                *residuals.columns,
                *temporal_features.columns
            ],
            dtype=object
        )

        return self

    def transform(self, X):
        """Generate normalized and temporal sensor features."""

        check_is_fitted(self, "feature_names_out_")

        self._validate_input(X)

        residuals = self.normalizer_.transform(X)

        temporal_input = self._prepare_temporal_input(
            X, residuals
        )

        temporal_features = (
            self.temporal_transformer_.transform(
                temporal_input
            )
        )

        features = pd.concat(
            [residuals, temporal_features],
            axis=1
        )

        return features.loc[:, self.feature_names_out_]

    def get_feature_names_out(self, input_features=None):
        """Return the generated feature names."""

        check_is_fitted(self, "feature_names_out_")

        return self.feature_names_out_.copy()
