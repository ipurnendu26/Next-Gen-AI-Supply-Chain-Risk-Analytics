import json
import logging
from datetime import datetime
from typing import Any, Dict

logger = logging.getLogger(__name__)

def sanitize_metadata(metadata: Dict[str, Any]) -> Dict[str, Any]:
    """
    Remove None values and ensure all metadata values are JSON serializable.
    """
    cleaned = {}
    for k, v in metadata.items():
        if v is None:
            continue
        try:
            json.dumps(v)  # test serializability
            cleaned[k] = v
        except (TypeError, ValueError):
            cleaned[k] = str(v)
    return cleaned

def safe_serialize(data: Any) -> str:
    """
    Safely serialize data to JSON string.
    """
    try:
        return json.dumps(data, default=str)
    except Exception as e:
        logger.error(f"Serialization failed: {e}")
        return "{}"

def current_timestamp() -> str:
    """Returns current timestamp in ISO8601 format."""
    return datetime.utcnow().isoformat()

def deep_update(original: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
    """
    Recursively update a dict with another dict's values.
    """
    for k, v in updates.items():
        if isinstance(v, dict) and isinstance(original.get(k), dict):
            original[k] = deep_update(original.get(k, {}), v)
        else:
            original[k] = v
    return original
