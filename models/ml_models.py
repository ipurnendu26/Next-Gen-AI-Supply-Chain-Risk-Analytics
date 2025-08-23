import logging
from typing import Dict, Any
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from prophet import Prophet

logger = logging.getLogger(__name__)

class MLModels:
    """Collection of classical ML models"""

    def __init__(self):
        self.models = {
            "isolation_forest": IsolationForest(contamination=0.1, random_state=42),
            "logistic_regression": LogisticRegression(max_iter=500),
            "prophet_forecaster": None
        }

    def fit_isolation_forest(self, X: np.ndarray):
        logger.info("Training Isolation Forest...")
        self.models["isolation_forest"].fit(X)

    def predict_isolation_forest(self, X: np.ndarray) -> np.ndarray:
        return self.models["isolation_forest"].predict(X)

    def fit_logistic_regression(self, X: np.ndarray, y: np.ndarray):
        logger.info("Training Logistic Regression...")
        self.models["logistic_regression"].fit(X, y)

    def predict_logistic_regression(self, X: np.ndarray) -> np.ndarray:
        return self.models["logistic_regression"].predict_proba(X)[:, 1]

    def init_prophet(self, daily: bool = True) -> Prophet:
        logger.info("Initializing Prophet model...")
        self.models["prophet_forecaster"] = Prophet(daily_seasonality=daily)
        return self.models["prophet_forecaster"]

    def fit_prophet(self, df):
        if self.models["prophet_forecaster"] is None:
            self.init_prophet()
        logger.info("Fitting Prophet model...")
        self.models["prophet_forecaster"].fit(df)

    def forecast_prophet(self, periods: int = 7):
        if self.models["prophet_forecaster"] is None:
            raise ValueError("Prophet model not initialized")
        future = self.models["prophet_forecaster"].make_future_dataframe(periods=periods)
        return self.models["prophet_forecaster"].predict(future)
