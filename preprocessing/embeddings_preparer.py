import numpy as np
from typing import Dict, Any, List, Optional
import logging
from sentence_transformers import SentenceTransformer
import openai
from config.settings import settings

logger = logging.getLogger(__name__)

class EmbeddingsPreparer:
    """Prepare embeddings for text data and vector similarity search"""
    
    def __init__(self):
        # Initialize embedding models
        try:
            # Use sentence-transformers for local embeddings
            self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
            logger.info("Loaded sentence-transformers model")
        except Exception as e:
            logger.warning(f"Could not load sentence-transformers: {e}")
            self.sentence_model = None
            
        # Set up OpenAI client if API key available
        if settings.api.openai_api_key:
            openai.api_key = settings.api.openai_api_key
            self.use_openai = True
        else:
            self.use_openai = False
            logger.info("OpenAI API key not found, using local embeddings only")
            
    def prepare_embeddings(self, features: Dict[str, Any]) -> Dict[str, Any]:
        """Prepare embeddings for all relevant text data"""
        embeddings = {
            "news_embeddings": self._create_news_embeddings(features.get("news_data", [])),
            "context_embedding": self._create_context_embedding(features),
            "scenario_embedding": self._create_scenario_embedding(features)
        }
        
        return embeddings
        
    def _create_news_embeddings(self, news_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Create embeddings for news articles"""
        if not news_data or not self.sentence_model:
            return []
            
        embeddings = []
        
        for article in news_data:
            # Combine title and description for embedding
            text = f"{article.get('title', '')} {article.get('description', '')}"
            
            if not text.strip():
                continue
                
            try:
                # Create embedding using sentence-transformers
                embedding = self.sentence_model.encode(text)
                
                embeddings.append({
                    "text": text,
                    "embedding": embedding.tolist(),
                    "source": article.get("source", ""),
                    "published_at": article.get("published_at", ""),
                    "relevance_score": article.get("relevance_score", 0.0)
                })
                
            except Exception as e:
                logger.error(f"Error creating embedding for article: {e}")
                continue
                
        return embeddings
        
    def _create_context_embedding(self, features: Dict[str, Any]) -> Optional[List[float]]:
        """Create embedding representing current supply chain context"""
        if not self.sentence_model:
            return None
            
        # Create a text summary of current conditions
        context_text = self._generate_context_summary(features)
        
        try:
            embedding = self.sentence_model.encode(context_text)
            return embedding.tolist()
        except Exception as e:
            logger.error(f"Error creating context embedding: {e}")
            return None
            
    def _create_scenario_embedding(self, features: Dict[str, Any]) -> Optional[List[float]]:
        """Create embedding for the current risk scenario"""
        if not self.sentence_model:
            return None
            
        # Generate scenario description
        scenario_text = self._generate_scenario_description(features)
        
        try:
            embedding = self.sentence_model.encode(scenario_text)
            return embedding.tolist()
        except Exception as e:
            logger.error(f"Error creating scenario embedding: {e}")
            return None
            
    def _generate_context_summary(self, features: Dict[str, Any]) -> str:
        """Generate a text summary of current supply chain context"""
        weather_features = features.get("weather_features", {})
        supplier_features = features.get("supplier_features", {})
        logistics_features = features.get("logistics_features", {})
        news_features = features.get("news_features", {})
        
        summary_parts = []
        
        # Weather context
        avg_temp = weather_features.get("avg_temperature", 20)
        weather_risk = weather_features.get("avg_weather_risk", 0)
        if weather_risk > 0.3:
            summary_parts.append(f"Severe weather conditions with average temperature {avg_temp:.1f}°C")
        else:
            summary_parts.append(f"Normal weather conditions with average temperature {avg_temp:.1f}°C")
            
        # Supplier context
        supplier_health = supplier_features.get("avg_supplier_health", 0.5)
        critical_suppliers = supplier_features.get("critical_suppliers_count", 0)
        if critical_suppliers > 0:
            summary_parts.append(f"{critical_suppliers} suppliers in critical status")
        summary_parts.append(f"Average supplier health score {supplier_health:.2f}")
        
        # Logistics context
        shipping_delays = logistics_features.get("avg_shipping_delay", 0)
        if shipping_delays > 2:
            summary_parts.append(f"Significant shipping delays averaging {shipping_delays:.1f} days")
        
        # News context
        negative_sentiment = news_features.get("negative_sentiment_ratio", 0)
        if negative_sentiment > 0.3:
            summary_parts.append("High negative sentiment in supply chain news")
            
        return ". ".join(summary_parts)
        
    def _generate_scenario_description(self, features: Dict[str, Any]) -> str:
        """Generate description of current risk scenario"""
        # Analyze risk factors
        risk_factors = []
        
        weather_features = features.get("weather_features", {})
        if weather_features.get("avg_weather_risk", 0) > 0.5:
            risk_factors.append("severe weather disruptions")
            
        supplier_features = features.get("supplier_features", {})
        if supplier_features.get("supplier_risk_ratio", 0) > 0.3:
            risk_factors.append("supplier performance issues")
            
        logistics_features = features.get("logistics_features", {})
        if logistics_features.get("logistics_risk_score", 0) > 0.5:
            risk_factors.append("logistics and transportation delays")
            
        news_features = features.get("news_features", {})
        if news_features.get("negative_sentiment_ratio", 0) > 0.4:
            risk_factors.append("negative market sentiment")
            
        if not risk_factors:
            return "Normal supply chain operations with low risk indicators"
        else:
            return f"Supply chain risk scenario involving {', '.join(risk_factors)}"
            
    def get_embedding_similarity(self, embedding1: List[float], embedding2: List[float]) -> float:
        """Calculate cosine similarity between two embeddings"""
        if not embedding1 or not embedding2:
            return 0.0
            
        try:
            vec1 = np.array(embedding1)
            vec2 = np.array(embedding2)
            
            # Cosine similarity
            dot_product = np.dot(vec1, vec2)
            norm1 = np.linalg.norm(vec1)
            norm2 = np.linalg.norm(vec2)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
                
            similarity = dot_product / (norm1 * norm2)
            return float(similarity)
            
        except Exception as e:
            logger.error(f"Error calculating embedding similarity: {e}")
            return 0.0
            
    def find_similar_scenarios(self, current_embedding: List[float], 
                             historical_embeddings: List[Dict[str, Any]], 
                             top_k: int = 5) -> List[Dict[str, Any]]:
        """Find most similar historical scenarios"""
        if not current_embedding or not historical_embeddings:
            return []
            
        similarities = []
        
        for hist_data in historical_embeddings:
            hist_embedding = hist_data.get("embedding")
            if not hist_embedding:
                continue
                
            similarity = self.get_embedding_similarity(current_embedding, hist_embedding)
            
            similarities.append({
                "similarity": similarity,
                "data": hist_data,
                "scenario": hist_data.get("scenario", ""),
                "risk_score": hist_data.get("risk_score", 0.0),
                "timestamp": hist_data.get("timestamp", "")
            })
            
        # Sort by similarity and return top k
        similarities.sort(key=lambda x: x["similarity"], reverse=True)
        return similarities[:top_k]
        
    def create_openai_embedding(self, text: str, model: str = "text-embedding-ada-002") -> Optional[List[float]]:
        """Create embedding using OpenAI API"""
        if not self.use_openai:
            return None
            
        try:
            response = openai.Embedding.create(
                input=text,
                model=model
            )
            return response['data'][0]['embedding']
        except Exception as e:
            logger.error(f"Error creating OpenAI embedding: {e}")
            return None
            
    def prepare_for_vector_store(self, features: Dict[str, Any], 
                                risk_assessment: Dict[str, Any] = None) -> Dict[str, Any]:
        """Prepare data for storage in vector database"""
        embeddings = self.prepare_embeddings(features)
        
        # Create metadata for vector store
        metadata = {
            "timestamp": features.get("timestamp"),
            "overall_risk_score": risk_assessment.get("overall_probability", 0.0) if risk_assessment else 0.0,
            "weather_risk": features.get("weather_features", {}).get("avg_weather_risk", 0.0),
            "supplier_risk": features.get("supplier_features", {}).get("supplier_risk_ratio", 0.0),
            "logistics_risk": features.get("logistics_features", {}).get("logistics_risk_score", 0.0),
            "news_sentiment": features.get("news_features", {}).get("negative_sentiment_ratio", 0.0)
        }
        
        return {
            "embeddings": embeddings,
            "metadata": metadata,
            "context_text": self._generate_context_summary(features),
            "scenario_text": self._generate_scenario_description(features)
        }
