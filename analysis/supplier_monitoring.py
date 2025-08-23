import numpy as np
from typing import Dict, Any
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

class SupplierMonitoring:
    """Monitors supplier health and performance metrics"""

    def analyze_suppliers(self, supplier_features: Dict[str, Any]) -> Dict[str, Any]:
        """Generate supplier health analysis"""
        try:
            total_suppliers = supplier_features.get("total_suppliers", 0)
            avg_health = supplier_features.get("avg_supplier_health", 0.5)
            critical_count = supplier_features.get("critical_suppliers_count", 0)
            disrupted_count = supplier_features.get("disrupted_suppliers_count", 0)

            risk_score = self._calculate_supplier_risk(supplier_features)
            status = self._status_label(risk_score)

            return {
                "timestamp": datetime.now().isoformat(),
                "total_suppliers": total_suppliers,
                "avg_health": avg_health,
                "critical_suppliers": critical_count,
                "disrupted_suppliers": disrupted_count,
                "supplier_risk_score": risk_score,
                "status": status
            }
        except Exception as e:
            logger.error(f"Supplier monitoring error: {e}")
            return {"status": "error", "supplier_risk_score": 0.5}

    def _calculate_supplier_risk(self, features: Dict[str, Any]) -> float:
        health_term = (1 - features.get("avg_supplier_health", 0.5)) * 0.5
        critical_term = features.get("critical_suppliers_count", 0) * 0.15
        disrupted_term = features.get("disrupted_suppliers_count", 0) * 0.1
        return min(1.0, health_term + critical_term + disrupted_term)

    def _status_label(self, score: float) -> str:
        if score >= 0.7: return "critical"
        if score >= 0.5: return "high"
        if score >= 0.3: return "moderate"
        return "low"
