import logging
from typing import List, Optional
import numpy as np
from sentence_transformers import SentenceTransformer
import openai
from config.settings import settings

logger = logging.getLogger(__name__)

# Initialize embedding model once
try:
    _st_model = SentenceTransformer("all-MiniLM-L6-v2")
except Exception as e:
    logger.error(f"Failed to load local embedding model: {e}")
    _st_model = None

def embed_text_local(text: str) -> Optional[List[float]]:
    """
    Create an embedding for text using local sentence-transformers.
    """
    if not _st_model:
        logger.warning("Local embedding model not loaded.")
        return None
    try:
        return _st_model.encode(text).tolist()
    except Exception as e:
        logger.error(f"Local embedding failed: {e}")
        return None

def cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
    """
    Compute cosine similarity between two vectors.
    """
    try:
        a, b = np.array(vec1), np.array(vec2)
        if np.linalg.norm(a) == 0 or np.linalg.norm(b) == 0:
            return 0.0
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    except Exception as e:
        logger.error(f"Cosine similarity failed: {e}")
        return 0.0

def embed_text_openai(text: str, model: str = "text-embedding-ada-002") -> Optional[List[float]]:
    """
    Create embeddings using OpenAI API.
    """
    if not settings.api.openai_api_key:
        logger.warning("No OpenAI API key configured.")
        return None
    try:
        openai.api_key = settings.api.openai_api_key
        resp = openai.Embedding.create(input=text, model=model)
        return resp["data"][0]["embedding"]
    except Exception as e:
        logger.error(f"OpenAI embedding failed: {e}")
        return None

def chat_completion(prompt: str, model: str = "gpt-3.5-turbo", temperature: float = 0.3) -> str:
    """
    Call OpenAI ChatCompletion API with a prompt and return response text.
    """
    if not settings.api.openai_api_key:
        logger.warning("No OpenAI API key configured for chat.")
        return ""
    try:
        openai.api_key = settings.api.openai_api_key
        resp = openai.ChatCompletion.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature
        )
        return resp["choices"][0]["message"]["content"].strip()
    except Exception as e:
        logger.error(f"Chat completion failed: {e}")
        return ""
