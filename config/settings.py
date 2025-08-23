import os
from dataclasses import dataclass, field
from typing import Dict, Any
from dotenv import load_dotenv

# Load variables from .env file into environment (make sure to create .env with these keys)
load_dotenv()


@dataclass
class APIConfig:
    # No API key needed for Open-Meteo, so leave empty or None
    weather_api_key: str = ""  # Open-Meteo does not require an API key
    
    # NewsData.io requires an API key
    news_api_key: str = os.getenv("NEWS_API_KEY", "")
    
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    slack_webhook_url: str = os.getenv("SLACK_WEBHOOK_URL", "")


@dataclass
class ThresholdConfig:
    high_risk_threshold: float = 0.8
    medium_risk_threshold: float = 0.5
    anomaly_threshold: float = 0.7
    alert_threshold: float = 0.75


@dataclass
class DatabaseConfig:
    chroma_db_path: str = "./chroma_db"
    collection_name: str = "supply_chain_memory"


@dataclass
class Settings:
    # Use default_factory to avoid mutable default instance error
    api: APIConfig = field(default_factory=APIConfig)
    thresholds: ThresholdConfig = field(default_factory=ThresholdConfig)
    database: DatabaseConfig = field(default_factory=DatabaseConfig)

    # Model configurations
    model_configs: Dict[str, Any] = None

    def __post_init__(self):
        if self.model_configs is None:
            self.model_configs = {
                "prophet": {
                    "changepoint_prior_scale": 0.05,
                    "seasonality_prior_scale": 10.0
                },
                "isolation_forest": {
                    "contamination": 0.1,
                    "random_state": 42
                },
                "lstm": {
                    "sequence_length": 30,
                    "hidden_size": 64,
                    "num_layers": 2
                }
            }


# Global settings instance
settings = Settings()
