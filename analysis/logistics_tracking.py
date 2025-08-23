import numpy as np
from typing import Dict, Any
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

class LogisticsTracking:
    """Analyzes logistics, shipping, and port data"""

    def analyze_logistics(self, logistics_features: Dict[str, Any]) -> Dict[str, Any]:
        try:
            shipping_delay = logistics_features.get("avg_shipping_delay", 0)
            port_congestion = logistics_features.get("avg_port_congestion", 0)
            fuel_price = logistics_features.get("fuel_price", 3.0)
            risk_score = self._calculate_logistics_risk(logistics_features)

            return {
                "timestamp": datetime.now().isoformat(),
                "avg_shipping_delay": shipping_delay,
                "avg_port_congestion": port_congestion,
                "fuel_price": fuel_price,
                "logistics_risk_score": risk_score,
                "risk_level": self._risk_label(risk_score)
            }
        except Exception as e:
            logger.error(f"Logistics tracking error: {e}")
            return {"status": "error", "logistics_risk_score": 0.5}

    def _calculate_logistics_risk(self, features: Dict[str, Any]) -> float:
        delay_term = min(0.4, features.get("avg_shipping_delay", 0) * 0.1)
        congestion_term = features.get("avg_port_congestion", 0) * 0.4
        fuel_term = (features.get("fuel_price", 3.0) - 3) * 0.05
        return min(1.0, delay_term + congestion_term + max(0, fuel_term))

    def _risk_label(self, score: float) -> str:
        if score >= 0.7: return "critical"
        if score >= 0.5: return "high"
        if score >= 0.3: return "moderate"
        return "low"
