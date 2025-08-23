import logging
from typing import List, Dict, Any
from datetime import datetime

logger = logging.getLogger(__name__)

class Recommendations:
    """Generates mitigation suggestions based on aggregated risk results"""

    def generate(self, aggregated: Dict[str, Any]) -> List[Dict[str, Any]]:
        try:
            risk_score = aggregated.get("overall_probability", 0.0)
            
            if risk_score >= 0.8:
                return self._critical_recommendations()
            elif risk_score >= 0.6:
                return self._high_recommendations()
            elif risk_score >= 0.4:
                return self._medium_recommendations()
            elif risk_score >= 0.2:
                return self._low_recommendations()
            return self._minimal_recommendations()

        except Exception as e:
            logger.error(f"Recommendation generation error: {e}")
            return [{"priority": "low", "action": "Monitor normally"}]

    def _critical_recommendations(self):
        return [
            {"priority": "urgent", "action": "Activate emergency response team", "timeline": "Immediate"},
            {"priority": "urgent", "action": "Secure alternative suppliers and logistics routes", "timeline": "Within hours"},
            {"priority": "high", "action": "Increase stock reserves", "timeline": "1 day"}
        ]

    def _high_recommendations(self):
        return [
            {"priority": "high", "action": "Increase monitoring to hourly", "timeline": "Immediate"},
            {"priority": "high", "action": "Pre-alert suppliers and logistics partners", "timeline": "6 hours"}
        ]

    def _medium_recommendations(self):
        return [
            {"priority": "medium", "action": "Daily review of supply chain metrics", "timeline": "Ongoing"},
            {"priority": "medium", "action": "Test backup supply chain scenarios", "timeline": "Within 3 days"}
        ]

    def _low_recommendations(self):
        return [
            {"priority": "low", "action": "Weekly risk review", "timeline": "Ongoing"}
        ]
        
    def _minimal_recommendations(self):
        return [
            {"priority": "low", "action": "Maintain standard operating procedures", "timeline": "Ongoing"}
        ]
