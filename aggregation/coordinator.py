import logging
from typing import Dict, Any
from datetime import datetime

logger = logging.getLogger(__name__)

class Coordinator:
    """Combines outputs from all analysis modules into a unified risk score"""

    def __init__(self):
        self.history = []

    def aggregate_results(self, analysis_outputs: Dict[str, Any]) -> Dict[str, Any]:
        """
        Combine multiple analysis results (risk_assessment, suppliers, logistics, market, anomaly, forecast)
        into a unified output
        """
        try:
            # Pull top-level risk score from risk_assessment if available
            if "risk_assessment" in analysis_outputs:
                overall_probability = analysis_outputs["risk_assessment"].get("overall_probability", 0.0)
            else:
                # Fallback: average available risk scores
                scores = []
                for key in ["supplier_monitoring", "logistics_tracking", "market_analysis"]:
                    score_key = [k for k in analysis_outputs.get(key, {}).keys() if "risk_score" in k]
                    if score_key:
                        scores.append(analysis_outputs[key][score_key[0]])
                overall_probability = sum(scores) / len(scores) if scores else 0.0

            aggregated = {
                "timestamp": datetime.now().isoformat(),
                "overall_probability": round(overall_probability, 3),
                "components": analysis_outputs
            }

            self.history.append(aggregated)
            return aggregated

        except Exception as e:
            logger.error(f"Aggregation error: {e}")
            return {"timestamp": datetime.now().isoformat(), "overall_probability": 0.0, "components": analysis_outputs}
