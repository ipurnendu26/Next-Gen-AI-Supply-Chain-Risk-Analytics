import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional
import logging
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)

class DataCleaner:
    """Clean and normalize raw data from various sources"""
    
    def __init__(self):
        self.cleaning_stats = {}
        
    def clean_weather_data(self, weather_data: Dict[str, Any]) -> Dict[str, Any]:
        """Clean weather data"""
        cleaned_data = {}
        
        for location, data in weather_data.items():
            if data is None:
                logger.warning(f"No weather data for {location}")
                cleaned_data[location] = self._get_default_weather()
                continue
                
            cleaned_data[location] = {
                "temperature": self._validate_temperature(data.get("temperature")),
                "humidity": self._validate_range(data.get("humidity"), 0, 100),
                "pressure": self._validate_range(data.get("pressure"), 800, 1200),
                "weather_condition": self._standardize_weather_condition(data.get("weather_condition")),
                "wind_speed": self._validate_positive(data.get("wind_speed")),
                "timestamp": data.get("timestamp", datetime.now().isoformat()),
                "risk_score": self._calculate_weather_risk(data)
            }
            
        return cleaned_data
        
    def clean_news_data(self, news_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Clean and filter news data"""
        cleaned_news = []
        
        for article in news_data:
            # Skip articles with missing essential fields
            if not article.get("title") or not article.get("description"):
                continue
                
            cleaned_article = {
                "title": self._clean_text(article.get("title", "")),
                "description": self._clean_text(article.get("description", "")),
                "content": self._clean_text(article.get("content", "")),
                "source": article.get("source", "unknown"),
                "published_at": self._validate_datetime(article.get("published_at")),
                "url": article.get("url", ""),
                "relevance_score": self._calculate_news_relevance(article)
            }
            
            # Only include relevant articles
            if cleaned_article["relevance_score"] > 0.3:
                cleaned_news.append(cleaned_article)
                
        return cleaned_news
        
    def clean_supplier_data(self, supplier_data: Dict[str, Any]) -> Dict[str, Any]:
        """Clean supplier data"""
        cleaned_suppliers = {}
        
        for supplier_id, data in supplier_data.items():
            cleaned_suppliers[supplier_id] = {
                "status": self._standardize_status(data.get("status")),
                "capacity_utilization": self._validate_range(data.get("capacity_utilization"), 0, 1),
                "quality_score": self._validate_range(data.get("quality_score"), 0, 1),
                "delivery_performance": self._validate_range(data.get("delivery_performance"), 0, 1),
                "financial_health": self._validate_range(data.get("financial_health"), 0, 1),
                "last_updated": self._validate_datetime(data.get("last_updated")),
                "overall_health": self._calculate_supplier_health(data)
            }
            
        return cleaned_suppliers
        
    def clean_logistics_data(self, logistics_data: Dict[str, Any]) -> Dict[str, Any]:
        """Clean logistics data"""
        return {
            "shipping_delays": self._clean_shipping_delays(logistics_data.get("shipping_delays", {})),
            "port_congestion": self._clean_port_congestion(logistics_data.get("port_congestion", {})),
            "fuel_costs": self._clean_fuel_costs(logistics_data.get("fuel_costs", {}))
        }
        
    def clean_finance_data(self, finance_data: Dict[str, Any]) -> Dict[str, Any]:
        """Clean financial data"""
        return {
            "commodity_prices": self._clean_commodity_prices(finance_data.get("commodity_prices", {})),
            "currency_rates": self._clean_currency_rates(finance_data.get("currency_rates", {})),
            "stock_indices": self._clean_stock_indices(finance_data.get("stock_indices", {}))
        }
        
    def clean_all_data(self, raw_data: Dict[str, Any]) -> Dict[str, Any]:
        """Clean all data sources"""
        cleaned_data = {
            "timestamp": raw_data.get("timestamp", datetime.now().isoformat()),
            "weather_data": self.clean_weather_data(raw_data.get("weather_data", {})),
            "news_data": self.clean_news_data(raw_data.get("news_data", [])),
            "supplier_data": self.clean_supplier_data(raw_data.get("supplier_data", {})),
            "logistics_data": self.clean_logistics_data(raw_data.get("logistics_data", {})),
            "finance_data": self.clean_finance_data(raw_data.get("finance_data", {}))
        }
        
        return cleaned_data
        
    # Helper methods
    def _validate_temperature(self, temp: Any) -> float:
        """Validate temperature values"""
        if temp is None:
            return 20.0  # Default temperature
        try:
            temp_float = float(temp)
            return max(-50, min(60, temp_float))  # Clamp between -50 and 60 Celsius
        except (ValueError, TypeError):
            return 20.0
            
    def _validate_range(self, value: Any, min_val: float, max_val: float) -> float:
        """Validate value within range"""
        if value is None:
            return (min_val + max_val) / 2
        try:
            val_float = float(value)
            return max(min_val, min(max_val, val_float))
        except (ValueError, TypeError):
            return (min_val + max_val) / 2
            
    def _validate_positive(self, value: Any) -> float:
        """Validate positive values"""
        if value is None:
            return 0.0
        try:
            val_float = float(value)
            return max(0, val_float)
        except (ValueError, TypeError):
            return 0.0
            
    def _standardize_weather_condition(self, condition: Any) -> str:
        """Standardize weather conditions"""
        if not condition:
            return "Clear"
            
        condition_str = str(condition).lower()
        if any(word in condition_str for word in ["rain", "drizzle"]):
            return "Rain"
        elif any(word in condition_str for word in ["snow", "sleet"]):
            return "Snow"
        elif any(word in condition_str for word in ["cloud", "overcast"]):
            return "Cloudy"
        elif any(word in condition_str for word in ["storm", "thunder"]):
            return "Storm"
        else:
            return "Clear"
            
    def _clean_text(self, text: str) -> str:
        """Clean text data"""
        if not text:
            return ""
        # Remove excessive whitespace and normalize
        return " ".join(text.strip().split())
        
    def _validate_datetime(self, dt_str: Any) -> str:
        """Validate datetime strings"""
        if not dt_str:
            return datetime.now().isoformat()
        try:
            # Try to parse and return normalized format
            dt = pd.to_datetime(dt_str)
            return dt.isoformat()
        except:
            return datetime.now().isoformat()
            
    def _standardize_status(self, status: Any) -> str:
        """Standardize status values"""
        if not status:
            return "unknown"
        status_str = str(status).lower()
        if status_str in ["operational", "active", "running"]:
            return "operational"
        elif status_str in ["disrupted", "delayed", "issues"]:
            return "disrupted"
        elif status_str in ["critical", "down", "failed"]:
            return "critical"
        else:
            return "unknown"
            
    def _get_default_weather(self) -> Dict[str, Any]:
        """Get default weather data"""
        return {
            "temperature": 20.0,
            "humidity": 50.0,
            "pressure": 1013.25,
            "weather_condition": "Clear",
            "wind_speed": 5.0,
            "timestamp": datetime.now().isoformat(),
            "risk_score": 0.0
        }
        
    def _calculate_weather_risk(self, data: Dict[str, Any]) -> float:
        """Calculate weather-based risk score"""
        risk_score = 0.0
        
        # Temperature extremes
        temp = data.get("temperature", 20)
        if temp < -10 or temp > 40:
            risk_score += 0.3
            
        # High wind speed
        wind_speed = data.get("wind_speed", 0)
        if wind_speed > 20:
            risk_score += 0.3
            
        # Severe weather conditions
        condition = data.get("weather_condition", "Clear")
        if condition in ["Storm", "Snow"]:
            risk_score += 0.4
        elif condition == "Rain":
            risk_score += 0.2
            
        return min(1.0, risk_score)
        
    def _calculate_news_relevance(self, article: Dict[str, Any]) -> float:
        """Calculate news relevance score"""
        supply_chain_keywords = [
            "supply chain", "logistics", "shipping", "manufacturing", 
            "disruption", "delay", "shortage", "trade", "tariff"
        ]
        
        title = article.get("title", "").lower()
        description = article.get("description", "").lower()
        
        relevance_score = 0.0
        for keyword in supply_chain_keywords:
            if keyword in title:
                relevance_score += 0.3
            if keyword in description:
                relevance_score += 0.2
                
        return min(1.0, relevance_score)
        
    def _calculate_supplier_health(self, data: Dict[str, Any]) -> float:
        """Calculate overall supplier health score"""
        metrics = [
            data.get("capacity_utilization", 0.5),
            data.get("quality_score", 0.5),
            data.get("delivery_performance", 0.5),
            data.get("financial_health", 0.5)
        ]
        return sum(metrics) / len(metrics)
        
    def _clean_shipping_delays(self, delays_data: Dict[str, Any]) -> Dict[str, Any]:
        """Clean shipping delays data"""
        return {
            "average_delay_days": self._validate_positive(delays_data.get("average_delay_days", 0)),
            "routes_affected": delays_data.get("routes_affected", []),
            "severity": delays_data.get("severity", "low")
        }
        
    def _clean_port_congestion(self, congestion_data: Dict[str, Any]) -> Dict[str, Any]:
        """Clean port congestion data"""
        major_ports = congestion_data.get("major_ports", {})
        cleaned_ports = {}
        for port, congestion in major_ports.items():
            cleaned_ports[port] = self._validate_range(congestion, 0, 1)
        return {"major_ports": cleaned_ports}
        
    def _clean_fuel_costs(self, fuel_data: Dict[str, Any]) -> Dict[str, Any]:
        """Clean fuel costs data"""
        return {
            "current_price_per_gallon": self._validate_positive(fuel_data.get("current_price_per_gallon", 3.0)),
            "trend": fuel_data.get("trend", "stable")
        }
        
    def _clean_commodity_prices(self, commodity_data: Dict[str, Any]) -> Dict[str, Any]:
        """Clean commodity prices data"""
        cleaned = {}
        for commodity, data in commodity_data.items():
            cleaned[commodity] = {
                "price": self._validate_positive(data.get("price", 0)),
                "change_pct": self._validate_range(data.get("change_pct", 0), -50, 50)
            }
        return cleaned
        
    def _clean_currency_rates(self, currency_data: Dict[str, Any]) -> Dict[str, Any]:
        """Clean currency rates data"""
        cleaned = {}
        for pair, rate in currency_data.items():
            cleaned[pair] = self._validate_positive(rate)
        return cleaned
        
    def _clean_stock_indices(self, stock_data: Dict[str, Any]) -> Dict[str, Any]:
        """Clean stock indices data"""
        cleaned = {}
        for index, data in stock_data.items():
            cleaned[index] = {
                "value": self._validate_positive(data.get("value", 0)),
                "change_pct": self._validate_range(data.get("change_pct", 0), -20, 20)
            }
        return cleaned
