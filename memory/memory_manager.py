import chromadb
from chromadb.config import Settings
import logging

logger = logging.getLogger(__name__)

class MemoryManager:
    """Manages vector database connection and basic CRUD operations"""

    def __init__(self, persist_path: str = "./chroma_db"):
        try:
            self.client = chromadb.Client(Settings(
                persist_directory=persist_path
            ))
            self.collection = None
            logger.info(f"ChromaDB client initialized with persistence at {persist_path}")
        except Exception as e:
            logger.error(f"Failed to initialize ChromaDB client: {e}")
            self.client = None
            self.collection = None

    def create_collection(self, name: str = "supply_chain_memory"):
        try:
            self.collection = self.client.get_or_create_collection(
                name=name,
                metadata={"hnsw:space": "cosine", "hnsw:construction_ef": 200, "hnsw:M": 16}
            )
            logger.info(f"ChromaDB collection '{name}' created or loaded")
        except Exception as e:
            logger.error(f"Error creating or loading collection: {e}")

    def add_embeddings(self, ids, embeddings, metadatas=None, documents=None):
        if self.collection is None:
            logger.error("Collection is not initialized")
            return False
        try:
            self.collection.add(
                ids=ids,
                embeddings=embeddings,
                metadatas=metadatas,
                documents=documents
            )
            logger.info(f"Added {len(ids)} embeddings to collection")
            return True
        except Exception as e:
            logger.error(f"Error adding embeddings: {e}")
            return False

    def persist(self):
        if self.client is not None:
            try:
                self.client.persist()
                logger.info("ChromaDB persisted to disk")
            except Exception as e:
                logger.error(f"Error during persistence: {e}")
