import pandas as pd
import numpy as np
from typing import Dict, Any, List, Tuple
from datetime import datetime, timedelta
import logging
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.impute import SimpleImputer

logger = logging.getLogger(__name__)

class FeatureEngineer:
    """Engineer features from cleaned data for ML models"""
    
    def __init__(self):
        self.scalers = {}
        self.feature_history = []
        
    def engineer_all_features(self, cleaned_data: Dict[str, Any]) -> Dict[str, Any]:
        """Engineer features from all data sources"""
        features = {
            "timestamp": cleaned_data.get("timestamp"),
            "weather_features": self._engineer_weather_features(cleaned_data.get("weather_data", {})),
            "news_features": self._engineer_news_features(cleaned_data.get("news_data", [])),
            "supplier_features": self._engineer_supplier_features(cleaned_data.get("supplier_data", {})),
            "logistics_features": self._engineer_logistics_features(cleaned_data.get("logistics_data", {})),
            "finance_features": self._engineer_finance_features(cleaned_data.get("finance_data", {})),
            "temporal_features": self._engineer_temporal_features(),
            "interaction_features": {}
        }
        
        features["interaction_features"] = self._create_interaction_features(features)
        features["feature_vector"] = self._flatten_features(features)
        
        return features
        
    def _engineer_weather_features(self, weather_data: Dict[str, Any]) -> Dict[str, Any]:
        """Engineer weather-based features"""
        if not weather_data:
            return self._get_default_weather_features()
            
        def safe_val(v, default):
            return v if isinstance(v, (int, float)) and not np.isnan(v) else default

        temps = [safe_val(data.get("temperature"), 20) for data in weather_data.values() if data]
        humidities = [safe_val(data.get("humidity"), 50) for data in weather_data.values() if data]
        pressures = [safe_val(data.get("pressure"), 1013) for data in weather_data.values() if data]
        wind_speeds = [safe_val(data.get("wind_speed"), 5) for data in weather_data.values() if data]
        risk_scores = [safe_val(data.get("risk_score"), 0) for data in weather_data.values() if data]
        
        conditions = [str(data.get("weather_condition", "Clear")) for data in weather_data.values() if data]
        condition_risk = self._encode_weather_conditions(conditions)
        
        features = {
            "avg_temperature": np.mean(temps) if temps else 20.0,
            "temp_variance": np.var(temps) if len(temps) > 1 else 0.0,
            "max_temperature": max(temps) if temps else 20.0,
            "min_temperature": min(temps) if temps else 20.0,
            "avg_humidity": np.mean(humidities) if humidities else 50.0,
            "avg_pressure": np.mean(pressures) if pressures else 1013.0,
            "max_wind_speed": max(wind_speeds) if wind_speeds else 5.0,
            "avg_weather_risk": np.mean(risk_scores) if risk_scores else 0.0,
            "severe_weather_locations": sum(1 for score in risk_scores if score > 0.5),
            "condition_risk_score": condition_risk
        }
        
        return features
        
    def _engineer_news_features(self, news_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Engineer news sentiment and frequency features"""
        if not news_data:
            return self._get_default_news_features()
            
        sentiment_scores = []
        negative_keywords = ["disruption", "delay", "shortage", "crisis", "problem", "issue"]
        positive_keywords = ["improvement", "expansion", "growth", "optimize", "efficient"]
        
        for article in news_data:
            text = (article.get("title", "") + " " + article.get("description", "")).lower()
            sentiment = 0.0
            for keyword in negative_keywords:
                if keyword in text:
                    sentiment -= 0.1
            for keyword in positive_keywords:
                if keyword in text:
                    sentiment += 0.1
            sentiment_scores.append(max(-1.0, min(1.0, sentiment)))
            
        now = datetime.now()
        recent_articles = []
        for article in news_data:
            try:
                pub_date = pd.to_datetime(article.get("published_at"))
                if (now - pub_date).total_seconds() / 3600 <= 24:
                    recent_articles.append(article)
            except:
                continue
                
        features = {
            "total_articles": len(news_data),
            "recent_articles_24h": len(recent_articles),
            "avg_sentiment": np.mean(sentiment_scores) if sentiment_scores else 0.0,
            "negative_sentiment_ratio": sum(1 for s in sentiment_scores if s < -0.05) / len(sentiment_scores) if sentiment_scores else 0.0,
            "avg_relevance": np.mean([article.get("relevance_score", 0) for article in news_data]) if news_data else 0.0,
            "news_volume_score": min(1.0, len(news_data) / 50.0),
            "crisis_indicators": sum(1 for article in news_data if any(word in article.get("title", "").lower() for word in ["crisis", "emergency", "critical"]))
        }
        
        return features
        
    def _engineer_supplier_features(self, supplier_data: Dict[str, Any]) -> Dict[str, Any]:
        """Engineer supplier-related features"""
        if not supplier_data:
            return self._get_default_supplier_features()
            
        health_scores = [data.get("overall_health", 0.5) for data in supplier_data.values()]
        capacity_utils = [data.get("capacity_utilization", 0.5) for data in supplier_data.values()]
        quality_scores = [data.get("quality_score", 0.5) for data in supplier_data.values()]
        delivery_perfs = [data.get("delivery_performance", 0.5) for data in supplier_data.values()]
        financial_healths = [data.get("financial_health", 0.5) for data in supplier_data.values()]
        
        statuses = [data.get("status", "unknown") for data in supplier_data.values()]
        critical_suppliers = sum(1 for status in statuses if status == "critical")
        disrupted_suppliers = sum(1 for status in statuses if status == "disrupted")
        
        features = {
            "total_suppliers": len(supplier_data),
            "avg_supplier_health": np.mean(health_scores) if health_scores else 0.5,
            "min_supplier_health": min(health_scores) if health_scores else 0.5,
            "supplier_health_variance": np.var(health_scores) if len(health_scores) > 1 else 0.0,
            "avg_capacity_utilization": np.mean(capacity_utils) if capacity_utils else 0.5,
            "overcapacity_suppliers": sum(1 for util in capacity_utils if util > 0.9),
            "undercapacity_suppliers": sum(1 for util in capacity_utils if util < 0.3),
            "avg_quality_score": np.mean(quality_scores) if quality_scores else 0.5,
            "low_quality_suppliers": sum(1 for score in quality_scores if score < 0.7),
            "avg_delivery_performance": np.mean(delivery_perfs) if delivery_perfs else 0.5,
            "poor_delivery_suppliers": sum(1 for perf in delivery_perfs if perf < 0.7),
            "avg_financial_health": np.mean(financial_healths) if financial_healths else 0.5,
            "financially_weak_suppliers": sum(1 for health in financial_healths if health < 0.5),
            "critical_suppliers_count": critical_suppliers,
            "disrupted_suppliers_count": disrupted_suppliers,
            "supplier_risk_ratio": (critical_suppliers + disrupted_suppliers) / len(supplier_data) if supplier_data else 0.0
        }
        
        return features
        
    def _engineer_logistics_features(self, logistics_data: Dict[str, Any]) -> Dict[str, Any]:
        """Engineer logistics and transportation features"""
        if not logistics_data:
            return self._get_default_logistics_features()
            
        shipping_delays = logistics_data.get("shipping_delays", {})
        port_congestion = logistics_data.get("port_congestion", {})
        fuel_costs = logistics_data.get("fuel_costs", {})
        
        ports = port_congestion.get("major_ports", {})
        congestion_scores = list(ports.values()) if ports else [0.0]
        
        features = {
            "avg_shipping_delay": shipping_delays.get("average_delay_days", 0),
            "affected_routes_count": len(shipping_delays.get("routes_affected", [])),
            "shipping_severity_score": self._encode_severity(shipping_delays.get("severity", "low")),
            "avg_port_congestion": np.mean(congestion_scores),
            "max_port_congestion": max(congestion_scores),
            "congested_ports_count": sum(1 for score in congestion_scores if score > 0.7),
            "fuel_price": fuel_costs.get("current_price_per_gallon", 3.0),
            "fuel_trend_score": self._encode_trend(fuel_costs.get("trend", "stable")),
            "logistics_risk_score": self._calculate_logistics_risk(logistics_data)
        }
        
        return features
        
    def _engineer_finance_features(self, finance_data: Dict[str, Any]) -> Dict[str, Any]:
        """Engineer financial market features"""
        if not finance_data:
            return self._get_default_finance_features()
            
        commodity_prices = finance_data.get("commodity_prices", {})
        currency_rates = finance_data.get("currency_rates", {})
        stock_indices = finance_data.get("stock_indices", {})
        
        commodity_changes = [data.get("change_pct", 0) for data in commodity_prices.values()]
        stock_changes = [data.get("change_pct", 0) for data in stock_indices.values()]
        
        features = {
            "commodity_volatility": np.std(commodity_changes) if commodity_changes else 0.0,
            "avg_commodity_change": np.mean(commodity_changes) if commodity_changes else 0.0,
            "oil_price": commodity_prices.get("oil", {}).get("price", 80.0),
            "oil_change": commodity_prices.get("oil", {}).get("change_pct", 0.0),
            "copper_price": commodity_prices.get("copper", {}).get("price", 4.0),
            "usd_eur_rate": currency_rates.get("USD_EUR", 0.85),
            "usd_cny_rate": currency_rates.get("USD_CNY", 7.0),
            "sp500_change": stock_indices.get("SP500", {}).get("change_pct", 0.0),
            "market_volatility": np.std(stock_changes) if stock_changes else 0.0,
            "market_trend_score": 1.0 if np.mean(stock_changes) > 0 else -1.0 if np.mean(stock_changes) < 0 else 0.0
        }
        
        return features
        
    def _engineer_temporal_features(self) -> Dict[str, Any]:
        now = datetime.now()
        return {
            "hour_of_day": now.hour,
            "day_of_week": now.weekday(),
            "day_of_month": now.day,
            "month_of_year": now.month,
            "quarter": (now.month - 1) // 3 + 1,
            "is_weekend": 1 if now.weekday() >= 5 else 0,
            "is_business_hours": 1 if 9 <= now.hour <= 17 else 0,
            "season": self._get_season(now.month)
        }
    
    def _create_interaction_features(self, features: Dict[str, Any]) -> Dict[str, Any]:
        weather_features = features.get("weather_features", {})
        news_features = features.get("news_features", {})
        supplier_features = features.get("supplier_features", {})
        logistics_features = features.get("logistics_features", {})
        
        return {
            "weather_logistics_risk": weather_features.get("avg_weather_risk", 0) * logistics_features.get("logistics_risk_score", 0),
            "news_supplier_concern": news_features.get("negative_sentiment_ratio", 0) * supplier_features.get("supplier_risk_ratio", 0),
            "multi_domain_risk": (
                weather_features.get("avg_weather_risk", 0) * 0.2 +
                news_features.get("negative_sentiment_ratio", 0) * 0.3 +
                supplier_features.get("supplier_risk_ratio", 0) * 0.3 +
                logistics_features.get("logistics_risk_score", 0) * 0.2
            )
        }
    
    def _flatten_features(self, features: Dict[str, Any]) -> np.ndarray:
        feature_vector = []
        for domain, domain_features in features.items():
            if domain in ["timestamp", "feature_vector"]:
                continue
            if isinstance(domain_features, dict):
                for _, value in domain_features.items():
                    if isinstance(value, (int, float)):
                        feature_vector.append(float(value))
        return np.array(feature_vector)

    # --- Helpers remain the same (encode weather, etc.) ---
    def _encode_weather_conditions(self, conditions: List[str]) -> float:
        risk_map = {
            "Clear": 0.0,
            "Cloudy": 0.1,
            "Rain": 0.3,
            "Snow": 0.6,
            "Storm": 0.8
        }
        total_risk = sum(risk_map.get(condition, 0.2) for condition in conditions)
        return total_risk / len(conditions) if conditions else 0.0

    def _encode_severity(self, severity: str) -> float:
        return {"low": 0.2, "medium": 0.5, "high": 0.8, "critical": 1.0}.get(severity.lower(), 0.3)

    def _encode_trend(self, trend: str) -> float:
        return {"decreasing": -0.5, "stable": 0.0, "increasing": 0.5}.get(trend.lower(), 0.0)

    def _calculate_logistics_risk(self, logistics_data: Dict[str, Any]) -> float:
        risk_score = 0.0
        shipping_delays = logistics_data.get("shipping_delays", {})
        if shipping_delays.get("average_delay_days", 0) > 3:
            risk_score += 0.3
        port_congestion = logistics_data.get("port_congestion", {})
        avg_congestion = np.mean(list(port_congestion.get("major_ports", {}).values()) or [0])
        risk_score += avg_congestion * 0.4
        fuel_costs = logistics_data.get("fuel_costs", {})
        if fuel_costs.get("current_price_per_gallon", 3.0) > 4.0:
            risk_score += 0.3
        return min(1.0, risk_score)

    def _get_season(self, month: int) -> int:
        if month in [12, 1, 2]: return 0
        elif month in [3, 4, 5]: return 1
        elif month in [6, 7, 8]: return 2
        else: return 3

    # Defaults...
    def _get_default_weather_features(self) -> Dict[str, Any]:
        return {
            "avg_temperature": 20.0, "temp_variance": 0.0, "max_temperature": 20.0,
            "min_temperature": 20.0, "avg_humidity": 50.0, "avg_pressure": 1013.0,
            "max_wind_speed": 5.0, "avg_weather_risk": 0.0, "severe_weather_locations": 0,
            "condition_risk_score": 0.0
        }
    def _get_default_news_features(self) -> Dict[str, Any]:
        return {
            "total_articles": 0, "recent_articles_24h": 0, "avg_sentiment": 0.0,
            "negative_sentiment_ratio": 0.0, "avg_relevance": 0.0,
            "news_volume_score": 0.0, "crisis_indicators": 0
        }
    def _get_default_supplier_features(self) -> Dict[str, Any]:
        return {
            "total_suppliers": 0, "avg_supplier_health": 0.5, "min_supplier_health": 0.5,
            "supplier_health_variance": 0.0, "avg_capacity_utilization": 0.5,
            "overcapacity_suppliers": 0, "undercapacity_suppliers": 0,
            "avg_quality_score": 0.5, "low_quality_suppliers": 0,
            "avg_delivery_performance": 0.5, "poor_delivery_suppliers": 0,
            "avg_financial_health": 0.5, "financially_weak_suppliers": 0,
            "critical_suppliers_count": 0, "disrupted_suppliers_count": 0,
            "supplier_risk_ratio": 0.0
        }
    def _get_default_logistics_features(self) -> Dict[str, Any]:
        return {
            "avg_shipping_delay": 0, "affected_routes_count": 0, "shipping_severity_score": 0.2,
            "avg_port_congestion": 0.0, "max_port_congestion": 0.0, "congested_ports_count": 0,
            "fuel_price": 3.0, "fuel_trend_score": 0.0, "logistics_risk_score": 0.0
        }
    def _get_default_finance_features(self) -> Dict[str, Any]:
        return {
            "commodity_volatility": 0.0, "avg_commodity_change": 0.0,
            "oil_price": 80.0, "oil_change": 0.0, "copper_price": 4.0,
            "usd_eur_rate": 0.85, "usd_cny_rate": 7.0,
            "sp500_change": 0.0, "market_volatility": 0.0, "market_trend_score": 0.0
        }
