import numpy as np
from typing import Dict, Any, List, Tuple
import logging
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
import joblib
import os

logger = logging.getLogger(__name__)

class RiskAssessment:
    """Main risk assessment engine"""
    
    def __init__(self):
        self.risk_model = None
        self.feature_importance = {}
        self.historical_risks = []
        self.load_models()
        
    def load_models(self):
        """Load pre-trained risk assessment models"""
        try:
            # Try to load existing model
            model_path = "models/risk_assessment_model.joblib"
            if os.path.exists(model_path):
                self.risk_model = joblib.load(model_path)
                logger.info("Loaded existing risk assessment model")
            else:
                # Initialize new model
                self.risk_model = RandomForestClassifier(
                    n_estimators=100,
                    random_state=42,
                    max_depth=10
                )
                logger.info("Initialized new risk assessment model")
        except Exception as e:
            logger.error(f"Error loading risk model: {e}")
            self.risk_model = RandomForestClassifier(n_estimators=100, random_state=42)
            
    def assess_overall_risk(self, features: Dict[str, Any]) -> Dict[str, Any]:
        """Assess overall supply chain risk"""
        try:
            # Extract individual risk components
            weather_risk = self._assess_weather_risk(features.get("weather_features", {}))
            supplier_risk = self._assess_supplier_risk(features.get("supplier_features", {}))
            logistics_risk = self._assess_logistics_risk(features.get("logistics_features", {}))
            market_risk = self._assess_market_risk(features.get("finance_features", {}))
            news_risk = self._assess_news_risk(features.get("news_features", {}))
            
            # Calculate weighted overall risk
            risk_weights = {
                "weather": 0.15,
                "supplier": 0.30,
                "logistics": 0.25,
                "market": 0.15,
                "news": 0.15
            }
            
            overall_probability = (
                weather_risk["probability"] * risk_weights["weather"] +
                supplier_risk["probability"] * risk_weights["supplier"] +
                logistics_risk["probability"] * risk_weights["logistics"] +
                market_risk["probability"] * risk_weights["market"] +
                news_risk["probability"] * risk_weights["news"]
            )
            
            # Determine risk level and severity
            risk_level = self._get_risk_level(overall_probability)
            severity = self._calculate_severity(overall_probability, features)
            
            # Generate risk factors and recommendations
            risk_factors = self._identify_risk_factors(features)
            recommendations = self._generate_recommendations(risk_level, risk_factors)
            
            assessment = {
                "overall_probability": round(overall_probability, 3),
                "risk_level": risk_level,
                "severity": severity,
                "risk_components": {
                    "weather_risk": weather_risk,
                    "supplier_risk": supplier_risk,
                    "logistics_risk": logistics_risk,
                    "market_risk": market_risk,
                    "news_risk": news_risk
                },
                "risk_factors": risk_factors,
                "recommendations": recommendations,
                "confidence_score": self._calculate_confidence(features),
                "timestamp": datetime.now().isoformat()
            }
            
            # Store for historical analysis
            self.historical_risks.append(assessment)
            
            return assessment
            
        except Exception as e:
            logger.error(f"Error in risk assessment: {e}")
            return self._get_default_assessment()
            
    def _assess_weather_risk(self, weather_features: Dict[str, Any]) -> Dict[str, Any]:
        """Assess weather-related risks"""
        if not weather_features:
            return {"probability": 0.0, "factors": [], "impact": "low"}
            
        risk_probability = 0.0
        risk_factors = []
        
        # Temperature extremes
        avg_temp = weather_features.get("avg_temperature", 20)
        if avg_temp < -5 or avg_temp > 35:
            risk_probability += 0.3
            risk_factors.append(f"Extreme temperature: {avg_temp:.1f}°C")
            
        # Weather conditions
        condition_risk = weather_features.get("condition_risk_score", 0)
        risk_probability += condition_risk * 0.4
        if condition_risk > 0.5:
            risk_factors.append("Severe weather conditions")
            
        # Wind speed
        max_wind = weather_features.get("max_wind_speed", 0)
        if max_wind > 25:
            risk_probability += 0.2
            risk_factors.append(f"High wind speeds: {max_wind:.1f} km/h")
            
        # Multiple affected locations
        severe_locations = weather_features.get("severe_weather_locations", 0)
        if severe_locations > 1:
            risk_probability += 0.1 * severe_locations
            risk_factors.append(f"{severe_locations} locations with severe weather")
            
        risk_probability = min(1.0, risk_probability)
        
        return {
            "probability": round(risk_probability, 3),
            "factors": risk_factors,
            "impact": self._get_impact_level(risk_probability)
        }
        
    def _assess_supplier_risk(self, supplier_features: Dict[str, Any]) -> Dict[str, Any]:
        """Assess supplier-related risks"""
        if not supplier_features:
            return {"probability": 0.0, "factors": [], "impact": "low"}
            
        risk_probability = 0.0
        risk_factors = []
        
        # Overall supplier health
        avg_health = supplier_features.get("avg_supplier_health", 0.5)
        if avg_health < 0.5:
            risk_probability += (0.5 - avg_health) * 0.8
            risk_factors.append(f"Low supplier health: {avg_health:.2f}")
            
        # Critical suppliers
        critical_count = supplier_features.get("critical_suppliers_count", 0)
        if critical_count > 0:
            risk_probability += critical_count * 0.2
            risk_factors.append(f"{critical_count} suppliers in critical status")
            
        # Disrupted suppliers
        disrupted_count = supplier_features.get("disrupted_suppliers_count", 0)
        if disrupted_count > 0:
            risk_probability += disrupted_count * 0.15
            risk_factors.append(f"{disrupted_count} suppliers disrupted")
            
        # Quality issues
        low_quality = supplier_features.get("low_quality_suppliers", 0)
        if low_quality > 1:
            risk_probability += low_quality * 0.1
            risk_factors.append(f"{low_quality} suppliers with quality issues")
            
        # Financial health
        weak_financial = supplier_features.get("financially_weak_suppliers", 0)
        if weak_financial > 0:
            risk_probability += weak_financial * 0.1
            risk_factors.append(f"{weak_financial} suppliers with weak finances")
            
        risk_probability = min(1.0, risk_probability)
        
        return {
            "probability": round(risk_probability, 3),
            "factors": risk_factors,
            "impact": self._get_impact_level(risk_probability)
        }
        
    def _assess_logistics_risk(self, logistics_features: Dict[str, Any]) -> Dict[str, Any]:
        """Assess logistics and transportation risks"""
        if not logistics_features:
            return {"probability": 0.0, "factors": [], "impact": "low"}
            
        risk_probability = 0.0
        risk_factors = []
        
        # Shipping delays
        avg_delay = logistics_features.get("avg_shipping_delay", 0)
        if avg_delay > 3:
            risk_probability += min(0.4, avg_delay * 0.1)
            risk_factors.append(f"Average shipping delay: {avg_delay:.1f} days")
            
        # Port congestion
        max_congestion = logistics_features.get("max_port_congestion", 0)
        if max_congestion > 0.7:
            risk_probability += max_congestion * 0.3
            risk_factors.append(f"High port congestion: {max_congestion:.1f}")
            
        # Congested ports count
        congested_ports = logistics_features.get("congested_ports_count", 0)
        if congested_ports > 2:
            risk_probability += congested_ports * 0.1
            risk_factors.append(f"{congested_ports} ports congested")
            
        # Fuel costs
        fuel_price = logistics_features.get("fuel_price", 3.0)
        if fuel_price > 4.5:
            risk_probability += (fuel_price - 4.5) * 0.1
            risk_factors.append(f"High fuel costs: ${fuel_price:.2f}")
            
        risk_probability = min(1.0, risk_probability)
        
        return {
            "probability": round(risk_probability, 3),
            "factors": risk_factors,
            "impact": self._get_impact_level(risk_probability)
        }
        
    def _assess_market_risk(self, finance_features: Dict[str, Any]) -> Dict[str, Any]:
        """Assess market and financial risks"""
        if not finance_features:
            return {"probability": 0.0, "factors": [], "impact": "low"}
            
        risk_probability = 0.0
        risk_factors = []
        
        # Market volatility
        market_volatility = finance_features.get("market_volatility", 0)
        if market_volatility > 2.0:
            risk_probability += min(0.3, market_volatility * 0.1)
            risk_factors.append(f"High market volatility: {market_volatility:.1f}%")
            
        # Commodity volatility
        commodity_volatility = finance_features.get("commodity_volatility", 0)
        if commodity_volatility > 3.0:
            risk_probability += min(0.2, commodity_volatility * 0.05)
            risk_factors.append(f"High commodity volatility: {commodity_volatility:.1f}%")
            
        # Oil price impact
        oil_price = finance_features.get("oil_price", 80)
        if oil_price > 100:
            risk_probability += (oil_price - 100) * 0.005
            risk_factors.append(f"High oil price: ${oil_price:.2f}")
            
        # Currency fluctuations
        usd_cny_rate = finance_features.get("usd_cny_rate", 7.0)
        if usd_cny_rate > 7.5 or usd_cny_rate < 6.5:
            risk_probability += 0.1
            risk_factors.append(f"USD-CNY rate volatility: {usd_cny_rate:.2f}")
            
        risk_probability = min(1.0, risk_probability)
        
        return {
            "probability": round(risk_probability, 3),
            "factors": risk_factors,
            "impact": self._get_impact_level(risk_probability)
        }
        
    def _assess_news_risk(self, news_features: Dict[str, Any]) -> Dict[str, Any]:
        """Assess news sentiment and market perception risks"""
        if not news_features:
            return {"probability": 0.0, "factors": [], "impact": "low"}
            
        risk_probability = 0.0
        risk_factors = []
        
        # Negative sentiment
        negative_ratio = news_features.get("negative_sentiment_ratio", 0)
        if negative_ratio > 0.4:
            risk_probability += negative_ratio * 0.5
            risk_factors.append(f"High negative sentiment: {negative_ratio:.1%}")
            
        # Crisis indicators
        crisis_indicators = news_features.get("crisis_indicators", 0)
        if crisis_indicators > 2:
            risk_probability += crisis_indicators * 0.1
            risk_factors.append(f"{crisis_indicators} crisis-related articles")
            
        # News volume
        news_volume = news_features.get("news_volume_score", 0)
        if news_volume > 0.8:
            risk_probability += 0.1
            risk_factors.append("High news volume")
            
        risk_probability = min(1.0, risk_probability)
        
        return {
            "probability": round(risk_probability, 3),
            "factors": risk_factors,
            "impact": self._get_impact_level(risk_probability)
        }
        
    def _get_risk_level(self, probability: float) -> str:
        """Get risk level from probability"""
        if probability >= 0.8:
            return "critical"
        elif probability >= 0.6:
            return "high"
        elif probability >= 0.4:
            return "medium"
        elif probability >= 0.2:
            return "low"
        else:
            return "minimal"
            
    def _get_impact_level(self, probability: float) -> str:
        """Get impact level from probability"""
        if probability >= 0.7:
            return "high"
        elif probability >= 0.4:
            return "medium"
        else:
            return "low"
            
    def _calculate_severity(self, probability: float, features: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate risk severity and potential impact"""
        base_severity = probability
        
        # Adjust based on affected domains
        affected_domains = 0
        if features.get("weather_features", {}).get("avg_weather_risk", 0) > 0.3:
            affected_domains += 1
        if features.get("supplier_features", {}).get("supplier_risk_ratio", 0) > 0.3:
            affected_domains += 1
        if features.get("logistics_features", {}).get("logistics_risk_score", 0) > 0.3:
            affected_domains += 1
            
        # Multi-domain risks are more severe
        severity_multiplier = 1 + (affected_domains - 1) * 0.2
        final_severity = min(1.0, base_severity * severity_multiplier)
        
        return {
            "score": round(final_severity, 3),
            "level": self._get_risk_level(final_severity),
            "affected_domains": affected_domains,
            "potential_impact": self._estimate_potential_impact(final_severity)
        }
        
    def _estimate_potential_impact(self, severity: float) -> Dict[str, Any]:
        """Estimate potential business impact"""
        if severity >= 0.8:
            return {
                "financial": "Significant revenue loss possible",
                "operational": "Major operational disruption",
                "duration": "7-14 days",
                "recovery_time": "2-4 weeks"
            }
        elif severity >= 0.6:
            return {
                "financial": "Moderate revenue impact",
                "operational": "Noticeable operational impact",
                "duration": "3-7 days", 
                "recovery_time": "1-2 weeks"
            }
        elif severity >= 0.4:
            return {
                "financial": "Minor revenue impact",
                "operational": "Limited operational impact",
                "duration": "1-3 days",
                "recovery_time": "3-7 days"
            }
        else:
            return {
                "financial": "Minimal financial impact",
                "operational": "Minimal operational impact",
                "duration": "< 1 day",
                "recovery_time": "1-3 days"
            }
            
    def _identify_risk_factors(self, features: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Identify and rank risk factors"""
        risk_factors = []
        
        # Weather factors
        weather_features = features.get("weather_features", {})
        weather_risk = weather_features.get("avg_weather_risk", 0)
        if weather_risk > 0.3:
            risk_factors.append({
                "category": "Weather",
                "description": "Severe weather conditions affecting operations",
                "severity": weather_risk,
                "locations": weather_features.get("severe_weather_locations", 0)
            })
            
        # Supplier factors
        supplier_features = features.get("supplier_features", {})
        critical_suppliers = supplier_features.get("critical_suppliers_count", 0)
        if critical_suppliers > 0:
            risk_factors.append({
                "category": "Suppliers",
                "description": f"{critical_suppliers} suppliers in critical status",
                "severity": min(1.0, critical_suppliers * 0.3),
                "count": critical_suppliers
            })
            
        # Logistics factors
        logistics_features = features.get("logistics_features", {})
        shipping_delays = logistics_features.get("avg_shipping_delay", 0)
        if shipping_delays > 2:
            risk_factors.append({
                "category": "Logistics",
                "description": f"Average shipping delays of {shipping_delays:.1f} days",
                "severity": min(1.0, shipping_delays * 0.2),
                "delay_days": shipping_delays
            })
            
        # Sort by severity
        risk_factors.sort(key=lambda x: x["severity"], reverse=True)
        
        return risk_factors
        
    def _generate_recommendations(self, risk_level: str, risk_factors: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Generate risk mitigation recommendations"""
        recommendations = []
        
        if risk_level in ["critical", "high"]:
            recommendations.append({
                "priority": "urgent",
                "action": "Activate emergency response protocols",
                "description": "Implement immediate risk mitigation measures",
                "timeline": "Immediate"
            })
            
            recommendations.append({
                "priority": "urgent", 
                "action": "Contact key suppliers and logistics partners",
                "description": "Verify status and implement contingency plans",
                "timeline": "Within 2 hours"
            })
            
        if risk_level in ["medium", "high", "critical"]:
            recommendations.append({
                "priority": "high",
                "action": "Increase monitoring frequency",
                "description": "Monitor all risk indicators every 2-4 hours",
                "timeline": "Within 24 hours"
            })
            
        # Specific recommendations based on risk factors
        for factor in risk_factors[:3]:  # Top 3 risk factors
            if factor["category"] == "Weather":
                recommendations.append({
                    "priority": "medium",
                    "action": "Implement weather contingency plans",
                    "description": f"Activate protocols for {factor.get('locations', 1)} affected locations",
                    "timeline": "Within 6 hours"
                })
                
            elif factor["category"] == "Suppliers":
                recommendations.append({
                    "priority": "high",
                    "action": "Engage backup suppliers",
                    "description": f"Contact alternative suppliers for {factor.get('count', 1)} critical suppliers",
                    "timeline": "Within 4 hours"
                })
                
            elif factor["category"] == "Logistics":
                recommendations.append({
                    "priority": "medium",
                    "action": "Optimize logistics routes",
                    "description": "Consider alternative shipping routes and methods",
                    "timeline": "Within 12 hours"
                })
                
        return recommendations
        
    def _calculate_confidence(self, features: Dict[str, Any]) -> float:
        """Calculate confidence score for the assessment"""
        confidence = 0.8  # Base confidence
        
        # Reduce confidence if data is missing
        if not features.get("weather_features"):
            confidence -= 0.1
        if not features.get("supplier_features"):
            confidence -= 0.1
        if not features.get("news_features"):
            confidence -= 0.05
            
        # Increase confidence if multiple data sources agree
        risk_indicators = [
            features.get("weather_features", {}).get("avg_weather_risk", 0),
            features.get("supplier_features", {}).get("supplier_risk_ratio", 0),
            features.get("logistics_features", {}).get("logistics_risk_score", 0)
        ]
        
        # If multiple indicators are elevated, increase confidence
        elevated_indicators = sum(1 for risk in risk_indicators if risk > 0.5)
        if elevated_indicators >= 2:
            confidence += 0.1
            
        return max(0.1, min(1.0, confidence))
        
    def _get_default_assessment(self) -> Dict[str, Any]:
        """Return default assessment when errors occur"""
        return {
            "overall_probability": 0.5,
            "risk_level": "medium",
            "severity": {"score": 0.5, "level": "medium", "affected_domains": 0},
            "risk_components": {},
            "risk_factors": [],
            "recommendations": [{
                "priority": "medium",
                "action": "Review data sources",
                "description": "Unable to complete full risk assessment",
                "timeline": "ASAP"
            }],
            "confidence_score": 0.3,
            "timestamp": datetime.now().isoformat()
        }
        
    def save_model(self, filepath: str = "models/risk_assessment_model.joblib"):
        """Save the trained model"""
        try:
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            joblib.dump(self.risk_model, filepath)
            logger.info(f"Risk assessment model saved to {filepath}")
        except Exception as e:
            logger.error(f"Error saving model: {e}")
