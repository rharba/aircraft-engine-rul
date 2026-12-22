"""Operating condition normalization for aircraft engine sensors."""

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted


class OperatingConditionNormalizer(TransformerMixin, BaseEstimator):
    """Remove estimated operating condition effects from sensor data."""

    def __init__(
        self,
        operating_features,
        sensor_features,
        alpha=1.0
    ):
        self.operating_features = operating_features
        self.sensor_features = sensor_features
        self.alpha = alpha

    def fit(self, X, y=None):
        """Learn sensor behavior from training operating conditions."""

        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame.")

        operating = list(self.operating_features)
        sensors = list(self.sensor_features)

        required = operating + sensors

        if not operating or not sensors:
            raise ValueError("Both feature groups must be non-empty.")

        if len(required) != len(set(required)):
            raise ValueError("Feature names must be unique.")

        if not X.columns.is_unique:
            raise ValueError("Input columns must be unique.")

        missing = set(required) - set(X.columns)

        if missing:
            raise ValueError(f"Missing features: {missing}")

        # Build the normalization model
        model = make_pipeline(
            StandardScaler(),
            Ridge(alpha=self.alpha)
        )

        # Learn exclusively from training data
        model.fit(
            X[operating],
            X[sensors]
        )

        self.model_ = model
        self.operating_features_ = operating
        self.sensor_features_ = sensors

        return self

    def transform(self, X):
        """Compute sensor residuals using the fitted model."""

        check_is_fitted(self, "model_")

        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame.")

        if not X.columns.is_unique:
            raise ValueError("Input columns must be unique.")

        # Estimate expected sensor measurements
        predictions = self.model_.predict(
            X[self.operating_features_]
        )

        # Compute residuals
        residuals = X[self.sensor_features_] - predictions

        # Rename output features
        residuals.columns = self.get_feature_names_out()

        return residuals

    def get_feature_names_out(self, input_features=None):
        """Return the names of the generated residual features."""

        check_is_fitted(self, "model_")

        return np.array([
            f"{sensor}_residual"
            for sensor in self.sensor_features_
        ], dtype=object)