from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional
from datetime import datetime

@dataclass
class SupplyChainState:
    """
    Holds state for a single run of the supply chain pipeline.
    """
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())

    raw_data: Dict[str, Any] = field(default_factory=dict)
    cleaned_data: Dict[str, Any] = field(default_factory=dict)
    features: Dict[str, Any] = field(default_factory=dict)
    embeddings: Dict[str, Any] = field(default_factory=dict)
    analysis_results: Dict[str, Any] = field(default_factory=dict)
    aggregated_result: Dict[str, Any] = field(default_factory=dict)
    recommendations: List[Dict[str, Any]] = field(default_factory=list)

    anomaly_detection: Optional[Dict[str, Any]] = None
    forecast_results: Optional[Dict[str, Any]] = None

    def update_stage(self, stage: str, data: Any):
        """
        Store new data at a given stage of the pipeline.
        """
        setattr(self, stage, data)

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert entire state to a dictionary for logging or storage.
        """
        return {
            "timestamp": self.timestamp,
            "raw_data": self.raw_data,
            "cleaned_data": self.cleaned_data,
            "features": self.features,
            "embeddings": self.embeddings,
            "analysis_results": self.analysis_results,
            "aggregated_result": self.aggregated_result,
            "recommendations": self.recommendations,
            "anomaly_detection": self.anomaly_detection,
            "forecast_results": self.forecast_results
        }
