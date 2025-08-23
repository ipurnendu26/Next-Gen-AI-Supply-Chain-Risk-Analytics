import logging
from typing import List, Dict, Any
import numpy as np
from datetime import datetime

logger = logging.getLogger(__name__)

class Validator:
    """Validates risk scores using historical patterns"""

    def validate(self, current_score: float, historical_scores: List[float], tolerance: float = 0.2) -> Dict[str, Any]:
        try:
            if not historical_scores:
                return {"status": "no_history", "adjusted_score": current_score}

            avg_history = np.mean(historical_scores)
            deviation = abs(current_score - avg_history)

            adjustment = 0.0
            status = "ok"
            if deviation > tolerance:
                adjustment = np.sign(avg_history - current_score) * min(0.05, deviation / 2)
                status = "adjusted"

            adjusted_score = np.clip(current_score + adjustment, 0, 1)

            return {
                "timestamp": datetime.now().isoformat(),
                "original_score": current_score,
                "adjusted_score": round(adjusted_score, 3),
                "status": status,
                "avg_historical": round(avg_history, 3)
            }

        except Exception as e:
            logger.error(f"Validation error: {e}")
            return {"status": "error", "adjusted_score": current_score}
