import numpy as np
from typing import Dict, Any
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

class MarketAnalysis:
    """Analyzes financial and commodity market indicators"""

    def assess_market_conditions(self, finance_features: Dict[str, Any]) -> Dict[str, Any]:
        try:
            commodity_vol = finance_features.get("commodity_volatility", 0.0)
            market_vol = finance_features.get("market_volatility", 0.0)
            oil_price = finance_features.get("oil_price", 80.0)

            market_risk_score = self._calculate_market_risk(finance_features)

            return {
                "timestamp": datetime.now().isoformat(),
                "commodity_volatility": commodity_vol,
                "market_volatility": market_vol,
                "oil_price": oil_price,
                "market_risk_score": market_risk_score,
                "trend": self._trend_label(market_risk_score)
            }
        except Exception as e:
            logger.error(f"Market analysis error: {e}")
            return {"status": "error", "market_risk_score": 0.5}

    def _calculate_market_risk(self, features: Dict[str, Any]) -> float:
        return min(1.0,
                   features.get("commodity_volatility", 0) * 0.05 +
                   features.get("market_volatility", 0) * 0.05 +
                   max(0, (features.get("oil_price", 80) - 90) * 0.01))

    def _trend_label(self, score: float) -> str:
        if score >= 0.7: return "negative"
        if score >= 0.4: return "neutral"
        return "positive"
