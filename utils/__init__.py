"""
utils package

Provides shared utility functions, state management, and AI/ML helper tools
for the Supply Chain Risk Detection system.
"""

from .helpers import sanitize_metadata, safe_serialize, current_timestamp, deep_update
from .state import SupplyChainState
from .tools import (
    embed_text_local,
    embed_text_openai,
    cosine_similarity,
    chat_completion
)

__all__ = [
    # helpers
    "sanitize_metadata",
    "safe_serialize",
    "current_timestamp",
    "deep_update",
    # state
    "SupplyChainState",
    # tools
    "embed_text_local",
    "embed_text_openai",
    "cosine_similarity",
    "chat_completion"
]
