import logging
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from .ml_models import MLModels
from .deep_learning_models import DeepLearningModels

logger = logging.getLogger(__name__)

def train_ml_example(features: np.ndarray, labels: np.ndarray):
    """Example training script for ML models"""
    X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.2, random_state=42)
    ml = MLModels()
    ml.fit_logistic_regression(X_train, y_train)
    preds = ml.predict_logistic_regression(X_test)
    logger.info(f"Logistic Regression Predictions: {preds[:5]}")
    return ml

def train_lstm_example(train_loader):
    """Example training script for LSTM"""
    dl = DeepLearningModels()
    lstm = dl.init_lstm(input_size=10, hidden_size=64, num_layers=2, output_size=1)
    dl.train_lstm(train_loader, num_epochs=5)
    return dl
