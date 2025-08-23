import logging
import json
import os
from datetime import datetime
from typing import Dict, Any
import numpy as np

logger = logging.getLogger(__name__)


def _convert_np(obj):
    """
    Recursively convert NumPy objects to native Python types.
    - np.ndarray -> list
    - np.generic (scalar) -> Python scalar
    - dict -> processed dict
    - list/tuple -> processed list
    """
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.generic):
        return obj.item()
    elif isinstance(obj, dict):
        return {k: _convert_np(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_convert_np(i) for i in obj]
    return obj


class HistoricalLogger:
    """Logs risk results for future reference"""

    def __init__(self, log_file: str = "output/history.jsonl"):
        self.log_file = log_file
        os.makedirs(os.path.dirname(log_file), exist_ok=True)

    def log_result(self, aggregated: Dict[str, Any]):
        """
        Append a result entry to the history log file, ensuring all
        NumPy data is converted to JSON-serializable Python types.
        """
        try:
            safe_data = _convert_np(aggregated)
            entry = {
                "timestamp": datetime.now().isoformat(),
                "data": safe_data
            }
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
            logger.info(f"Logged result to {self.log_file}")
        except Exception as e:
            logger.error(f"Logging error: {e}")

    def load_history(self):
        """Load full history from log file"""
        try:
            if not os.path.exists(self.log_file):
                return []
            with open(self.log_file, "r", encoding="utf-8") as f:
                return [json.loads(line) for line in f]
        except Exception as e:
            logger.error(f"History load error: {e}")
            return []
