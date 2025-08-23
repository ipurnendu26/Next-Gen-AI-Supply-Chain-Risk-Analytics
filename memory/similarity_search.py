import logging
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)

class SimilaritySearch:
    """Performs similarity search queries on the ChromaDB collection"""

    def __init__(self, collection):
        self.collection = collection
        if self.collection is None:
            logger.warning("SimilaritySearch initialized without a valid collection")

    def query_by_embedding(self, query_embedding: List[float], n_results: int = 5, where: Optional[Dict[str, Any]] = None):
        """Query collection by embedding vector with optional metadata filters."""
        if self.collection is None:
            logger.error("No collection available for querying")
            return {}

        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                where=where if where else {}
            )
            logger.info(f"Executed similarity search, returned {len(results.get('ids', [[]])[0])} results")
            return results
        except Exception as e:
            logger.error(f"Error during similarity search query: {e}")
            return {}

    def query_by_text(self, query_texts: List[str], n_results: int = 5, where: Optional[Dict[str, Any]] = None):
        """Query collection by raw text (internally converted to embeddings)."""
        if self.collection is None:
            logger.error("No collection available for querying")
            return {}

        try:
            results = self.collection.query(
                query_texts=query_texts,
                n_results=n_results,
                where=where if where else {}
            )
            logger.info(f"Executed text similarity search, returned {len(results.get('ids', [[]])[0])} results")
            return results
        except Exception as e:
            logger.error(f"Error during text similarity search query: {e}")
            return {}
