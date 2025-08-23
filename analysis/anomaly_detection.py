import numpy as np
from typing import Dict, Any
from sklearn.ensemble import IsolationForest
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

class AnomalyDetection:
    """Detects anomalies in feature vectors"""

    def __init__(self):
        self.model = IsolationForest(contamination=0.1, random_state=42)

    def detect_anomalies(self, feature_vector: np.ndarray) -> Dict[str, Any]:
        try:
            reshaped = feature_vector.reshape(1, -1)
            prediction = self.model.fit_predict(reshaped)[0]  # -1 means anomaly
            score = self.model.decision_function(reshaped)[0]

            return {
                "timestamp": datetime.now().isoformat(),
                "is_anomaly": (prediction == -1),
                "anomaly_score": float(score)
            }
        except Exception as e:
            logger.error(f"Anomaly detection error: {e}")
            return {"is_anomaly": False, "anomaly_score": 0}
