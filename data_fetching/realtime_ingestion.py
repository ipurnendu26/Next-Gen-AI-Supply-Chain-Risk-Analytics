import asyncio
import logging
from typing import Dict, Any
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

from .api_collectors import (
    WeatherCollector,
    NewsCollector,
    SupplierCollector,
    FinanceCollector
)

logger = logging.getLogger(__name__)


class RealtimeIngestion:
    """Orchestrates data fetching from all sources"""

    def __init__(self):
        self.weather_collector = WeatherCollector()   # Open-Meteo
        self.news_collector = NewsCollector()         # NewsData.io
        self.supplier_collector = SupplierCollector()
        self.finance_collector = FinanceCollector()

    def fetch_all_data(self, config: Dict[str, Any] = None) -> Dict[str, Any]:
        """Fetch data from all sources concurrently"""
        if config is None:
            config = {
                "locations": ["Shanghai", "Los Angeles", "Rotterdam", "Singapore"],
                "supplier_ids": ["SUPP001", "SUPP002", "SUPP003"],
                "fetch_news": True,
                "fetch_weather": True,
                "fetch_suppliers": True,
                "fetch_finance": True
            }

        raw_data = {
            "timestamp": datetime.now().isoformat(),
            "weather_data": {},
            "news_data": [],
            "supplier_data": {},
            "logistics_data": {},
            "finance_data": {}
        }

        # Use ThreadPoolExecutor for concurrent API calls
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = {}

            # Weather (Open-Meteo)
            if config.get("fetch_weather", True) and config.get("locations"):
                futures["weather"] = executor.submit(
                    self.weather_collector.fetch_current_weather,
                    config["locations"]
                )

            # News (NewsData.io)
            if config.get("fetch_news", True):
                futures["news"] = executor.submit(
                    self.news_collector.fetch_supply_chain_news
                )

            # Supplier data
            if config.get("fetch_suppliers", True) and config.get("supplier_ids"):
                futures["suppliers"] = executor.submit(
                    self.supplier_collector.fetch_supplier_status,
                    config["supplier_ids"]
                )
                futures["logistics"] = executor.submit(
                    self.supplier_collector.fetch_logistics_data
                )

            # Financial indicators
            if config.get("fetch_finance", True):
                futures["finance"] = executor.submit(
                    self.finance_collector.fetch_market_indicators
                )

            # Collect results as they complete
            for future_name, future in futures.items():
                try:
                    result = future.result(timeout=30)  # 30 sec timeout
                    if future_name == "weather":
                        raw_data["weather_data"] = result
                    elif future_name == "news":
                        raw_data["news_data"] = result
                    elif future_name == "suppliers":
                        raw_data["supplier_data"] = result
                    elif future_name == "logistics":
                        raw_data["logistics_data"] = result
                    elif future_name == "finance":
                        raw_data["finance_data"] = result
                except Exception as e:
                    logger.error(f"[RealtimeIngestion] Error fetching {future_name} data: {e}")
                    if future_name in ["weather", "news"]:
                        raw_data[f"{future_name}_data"] = {} if future_name == "weather" else []

        return raw_data

    async def fetch_all_data_async(self, config: Dict[str, Any] = None) -> Dict[str, Any]:
        """Async version of fetch_all_data"""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.fetch_all_data, config)

    def validate_data_quality(self, raw_data: Dict[str, Any]) -> Dict[str, Any]:
        """Validate the quality of fetched data"""
        quality_report = {
            "overall_quality": "good",
            "missing_sources": [],
            "data_completeness": {},
            "recommendations": []
        }

        # Weather
        if not raw_data.get("weather_data"):
            quality_report["missing_sources"].append("weather")
        else:
            weather_completeness = sum(
                1 for v in raw_data["weather_data"].values() if v is not None
            )
            total_locations = len(raw_data["weather_data"])
            quality_report["data_completeness"]["weather"] = (
                weather_completeness / total_locations if total_locations > 0 else 0
            )

        # News
        if not raw_data.get("news_data"):
            quality_report["missing_sources"].append("news")
        else:
            quality_report["data_completeness"]["news"] = (
                1.0 if len(raw_data["news_data"]) > 0 else 0.0
            )

        # Suppliers
        if not raw_data.get("supplier_data"):
            quality_report["missing_sources"].append("suppliers")
        else:
            quality_report["data_completeness"]["suppliers"] = 1.0

        # Quality assessment
        if len(quality_report["missing_sources"]) > 2:
            quality_report["overall_quality"] = "poor"
            quality_report["recommendations"].append(
                "Multiple data sources unavailable"
            )
        elif len(quality_report["missing_sources"]) > 0:
            quality_report["overall_quality"] = "fair"
            quality_report["recommendations"].append(
                f"Missing data from: {', '.join(quality_report['missing_sources'])}"
            )

        return quality_report
