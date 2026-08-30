import requests
import pandas as pd
from typing import Dict, List, Any
from datetime import datetime
import logging
from config.settings import settings

logger = logging.getLogger(__name__)


class BaseCollector:
    """Base class for API collectors"""

    def __init__(self):
        self.last_fetch_time = None

    def validate_response(self, response: requests.Response) -> bool:
        """Validate API response"""
        return response.status_code == 200

    def handle_rate_limit(self, response: requests.Response) -> None:
        """Handle rate limiting"""
        if response.status_code == 429:
            logger.warning("Rate limit hit, waiting...")
            import time
            time.sleep(60)


class WeatherCollector(BaseCollector):
    """Collect weather data from Open-Meteo API (free, no key required)"""

    def __init__(self):
        super().__init__()
        self.base_url = "https://api.open-meteo.com/v1/forecast"
        self.city_coords = {
            "Shanghai": (31.2304, 121.4737),
            "Los Angeles": (34.0522, -118.2437),
            "Rotterdam": (51.9244, 4.4777),
            "Singapore": (1.3521, 103.8198),
        }

    def fetch_current_weather(self, locations: List[str]) -> Dict[str, Any]:
        weather_data = {}
        for location in locations:
            try:
                lat, lon = self.city_coords.get(location, (None, None))
                if lat is None or lon is None:
                    logger.warning(f"No coordinates for {location}, skipping.")
                    weather_data[location] = None
                    continue

                params = {
                    "latitude": lat,
                    "longitude": lon,
                    "current_weather": True
                }
                response = requests.get(self.base_url, params=params)
                self.handle_rate_limit(response)

                if self.validate_response(response):
                    data = response.json()
                    cw = data.get("current_weather", {})
                    weather_data[location] = {
                        "temperature": cw.get("temperature"),
                        "humidity": None,
                        "pressure": None,
                        "weather_condition": cw.get("weathercode"),
                        "wind_speed": cw.get("windspeed"),
                        "timestamp": datetime.now().isoformat()
                    }
                else:
                    weather_data[location] = None

            except Exception as e:
                logger.error(f"Error fetching weather for {location} from Open-Meteo: {e}")
                weather_data[location] = None

        return weather_data

    def fetch_forecast(self, location: str, days: int = 5) -> List[Dict[str, Any]]:
        try:
            lat, lon = self.city_coords.get(location, (None, None))
            if lat is None:
                logger.warning(f"No coordinates for {location}, skipping forecast.")
                return []

            params = {
                "latitude": lat,
                "longitude": lon,
                "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
                "forecast_days": days,
                "timezone": "auto"
            }
            response = requests.get(self.base_url, params=params)
            if self.validate_response(response):
                data = response.json()
                forecast = []
                daily_data = data.get("daily", {})
                for i in range(len(daily_data.get("time", []))):
                    forecast.append({
                        "datetime": daily_data["time"][i],
                        "max_temp": daily_data["temperature_2m_max"][i],
                        "min_temp": daily_data["temperature_2m_min"][i],
                        "precipitation_sum": daily_data["precipitation_sum"][i]
                    })
                return forecast
        except Exception as e:
            logger.error(f"Error fetching forecast for {location}: {e}")
        return []


class NewsCollector(BaseCollector):
    """Collect news data from NewsData.io API"""

    def __init__(self):
        super().__init__()
        self.api_key = settings.api.news_api_key
        self.base_url = "https://newsdata.io/api/1/news"
        if not self.api_key:
            logger.error("❌ NEWS_API_KEY is not set in environment or .env file — NewsCollector will not work properly.")

    def fetch_supply_chain_news(self, keywords: List[str] = None) -> List[Dict[str, Any]]:
        if not self.api_key:
            logger.error("Missing NEWS_API_KEY, cannot fetch supply chain news.")
            return []

        if keywords is None:
            keywords = ["supply chain", "logistics", "shipping", "manufacturing", "trade war"]

        query = " OR ".join(keywords)

        # Initial params (no invalid page=0)
        params = {
            "apikey": self.api_key,
            "q": query,
            "language": "en",
            # optional: uncomment for single country filtering
            # "country": "us"
        }

        try:
            response = requests.get(self.base_url, params=params)
            if response.status_code == 422:
                # Retry without country filter if it causes unsupported filter error
                logger.warning("NewsData.io returned 422 — retrying without country filter")
                params.pop("country", None)
                response = requests.get(self.base_url, params=params)

            if not self.validate_response(response):
                logger.error(f"NewsData.io API HTTP error {response.status_code}: {response.text}")
                return []

            data = response.json()
            if data.get("status") != "success":
                logger.error(f"NewsData.io API returned error: {data}")
                return []

            news_items = []
            for article in data.get("results", []):
                news_items.append({
                    "title": article.get("title", ""),
                    "description": article.get("description", ""),
                    "content": article.get("content", ""),
                    "source": article.get("source_id", ""),
                    "published_at": article.get("pubDate", ""),
                    "url": article.get("link", ""),
                    "sentiment_score": None
                })

            if not news_items:
                logger.warning("NewsData.io returned no articles for the given keywords.")
            return news_items

        except Exception as e:
            logger.error(f"Error fetching news from NewsData.io: {e}")
        return []


class SupplierCollector(BaseCollector):
    """Return deterministic simulated supplier data for the portfolio demo."""

    def fetch_supplier_status(self, supplier_ids: List[str]) -> Dict[str, Any]:
        supplier_data = {}
        for supplier_id in supplier_ids:
            supplier_data[supplier_id] = {
                "status": "operational",
                "capacity_utilization": 0.85,
                "quality_score": 0.92,
                "delivery_performance": 0.88,
                "financial_health": 0.75,
                "last_updated": datetime.now().isoformat(),
                "data_mode": "simulated"
            }
        return supplier_data

    def fetch_logistics_data(self) -> Dict[str, Any]:
        return {
            "data_mode": "simulated",
            "shipping_delays": {
                "average_delay_days": 2.5,
                "routes_affected": ["Asia-Europe", "US-Asia"],
                "severity": "medium"
            },
            "port_congestion": {
                "major_ports": {
                    "Shanghai": 0.7,
                    "Los Angeles": 0.6,
                    "Rotterdam": 0.4
                }
            },
            "fuel_costs": {
                "current_price_per_gallon": 3.45,
                "trend": "increasing"
            }
        }


class FinanceCollector(BaseCollector):
    """Return deterministic simulated financial indicators for the demo."""

    def fetch_market_indicators(self) -> Dict[str, Any]:
        return {
            "data_mode": "simulated",
            "commodity_prices": {
                "oil": {"price": 85.50, "change_pct": 2.3},
                "copper": {"price": 4.25, "change_pct": -1.2},
                "steel": {"price": 850.00, "change_pct": 0.8}
            },
            "currency_rates": {
                "USD_EUR": 0.85,
                "USD_CNY": 7.25,
                "USD_JPY": 110.5
            },
            "stock_indices": {
                "SP500": {"value": 4500, "change_pct": 1.2},
                "NASDAQ": {"value": 15000, "change_pct": 1.8}
            }
        }
