"""Semantic retriever implementation using sentence embeddings."""

from typing import List, Dict, Any, Optional
import logging
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import pickle
import hashlib
from pathlib import Path

from .base_retriever import BaseRetriever
from ..utils.preprocess import preprocess_text
from ..utils.exceptions import RetrievalError
from ..utils.data_models import RetrievalResult

logger = logging.getLogger(__name__)


class SemanticRetriever(BaseRetriever):
    """
    Semantic retriever using sentence embeddings and cosine similarity.
    
    This retriever uses pre-trained sentence transformer models to create
    dense vector representations of documents and queries, then uses
    cosine similarity for relevance ranking.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the semantic retriever.
        
        Args:
            config: Configuration dictionary for the retriever
        """
        super().__init__(config)
        
        # Model configuration
        self.model_name = config.get('model_name', 'all-MiniLM-L6-v2') if config else 'all-MiniLM-L6-v2'
        self.cache_embeddings = config.get('cache_embeddings', True) if config else True
        
        # Initialize model
        self.model = None
        self.embeddings = None
        self.texts = []
        self.original_docs = []
        
        # Cache configuration
        self.cache_dir = Path('.cache/embeddings')
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
    def _load_model(self) -> None:
        """Load the sentence transformer model."""
        try:
            if self.model is None:
                logger.info(f"Loading sentence transformer model: {self.model_name}")
                self.model = SentenceTransformer(self.model_name)
                logger.info("Model loaded successfully")
        except Exception as e:
            raise RetrievalError(f"Failed to load sentence transformer model {self.model_name}: {e}")
    
    def fit(self, corpus: List[Dict[str, Any]]) -> None:
        """
        Prepare embeddings for the corpus.
        
        Args:
            corpus: List of documents to index
            
        Raises:
            ValueError: If corpus is empty or malformed
            RetrievalError: If embedding creation fails
        """
        try:
            if not corpus:
                raise ValueError("Corpus cannot be empty")
            
            self.corpus = corpus
            self.original_docs = corpus.copy()
            
            # Load model
            self._load_model()
            
            # Extract text for embedding
            texts = []
            for doc in corpus:
                # Combine searchable fields based on document type
                if 'title' in doc and 'content' in doc:
                    # Knowledge corpus
                    text = f"{doc['title']} {doc['content']}"
                    if 'category' in doc and doc['category']:
                        text += f" {doc['category']}"
                elif 'problem' in doc and 'rationale' in doc:
                    # Application corpus
                    text = f"{doc['problem']} {doc['rationale']}"
                    if 'category' in doc and doc['category']:
                        text += f" {doc['category']}"
                else:
                    # Fallback: use all string values
                    text_parts = []
                    for value in doc.values():
                        if isinstance(value, str) and value.strip():
                            text_parts.append(value)
                    text = " ".join(text_parts)
                
                # Preprocess text
                processed_text = preprocess_text(text, lowercase=False, remove_extra_spaces=True)
                texts.append(processed_text)
            
            self.texts = texts
            
            # Try to load cached embeddings
            embeddings = self._load_cached_embeddings(texts)
            
            if embeddings is None:
                # Create new embeddings
                logger.info(f"Creating embeddings for {len(texts)} documents")
                embeddings = self.model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
                
                # Cache embeddings if enabled
                if self.cache_embeddings:
                    self._save_cached_embeddings(texts, embeddings)
            
            self.embeddings = embeddings
            self.is_fitted = True
            
            logger.info(f"Semantic index created with {len(corpus)} documents, embedding dim: {embeddings.shape[1]}")
            
        except Exception as e:
            if isinstance(e, (ValueError, RetrievalError)):
                raise
            raise RetrievalError(f"Failed to create semantic index: {e}")
    
    def retrieve(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """
        Retrieve top_k most relevant documents using semantic similarity.
        
        Args:
            query: The search query string
            top_k: Number of top documents to retrieve
            
        Returns:
            List of RetrievalResult objects with similarity scores
            
        Raises:
            RuntimeError: If retriever is not fitted
            ValueError: If query is empty or top_k is invalid
            RetrievalError: If retrieval fails
        """
        try:
            # Validate inputs
            self._validate_fitted()
            self._validate_query(query)
            self._validate_top_k(top_k)
            
            # Preprocess query
            processed_query = preprocess_text(query, lowercase=False, remove_extra_spaces=True)
            
            # Create query embedding
            query_embedding = self.model.encode([processed_query], convert_to_numpy=True)
            
            # Calculate cosine similarities
            similarities = cosine_similarity(query_embedding, self.embeddings)[0]
            
            # Get top_k documents with scores
            doc_scores = [(i, score) for i, score in enumerate(similarities)]
            doc_scores.sort(key=lambda x: x[1], reverse=True)
            
            # Build results
            results = []
            for i, (doc_idx, score) in enumerate(doc_scores[:top_k]):
                if score <= 0:  # Skip documents with no similarity
                    continue
                
                original_doc = self.original_docs[doc_idx]
                
                # Determine content and source type
                if 'title' in original_doc and 'content' in original_doc:
                    content = f"Title: {original_doc['title']}\nContent: {original_doc['content']}"
                    source_type = "knowledge"
                    source_id = original_doc.get('knowledge_id', f"knowledge_{doc_idx}")
                elif 'problem' in original_doc and 'rationale' in original_doc:
                    content = f"Problem: {original_doc['problem']}\nRationale: {original_doc['rationale']}"
                    source_type = "application"
                    source_id = f"application_{doc_idx}"
                else:
                    # Fallback content
                    content_parts = []
                    for key, value in original_doc.items():
                        if isinstance(value, str) and value.strip():
                            content_parts.append(f"{key}: {value}")
                    content = "\n".join(content_parts)
                    source_type = "unknown"
                    source_id = f"doc_{doc_idx}"
                
                # Create retrieval result
                result = RetrievalResult(
                    content=content,
                    score=float(score),
                    metadata={
                        "rank": i + 1,
                        "original_doc": original_doc,
                        "retriever_type": "semantic",
                        "similarity_score": float(score),
                        "embedding_model": self.model_name
                    },
                    source_type=source_type,
                    source_id=source_id
                )
                
                results.append(result.dict())
            
            logger.info(f"Semantic retrieval returned {len(results)} results for query: {query[:50]}...")
            return results
            
        except Exception as e:
            if isinstance(e, (RuntimeError, ValueError)):
                raise
            raise RetrievalError(f"Semantic retrieval failed: {e}")
    
    def get_similarity_matrix(self) -> np.ndarray:
        """
        Get the full similarity matrix between all documents.
        
        Returns:
            Similarity matrix as numpy array
        """
        self._validate_fitted()
        return cosine_similarity(self.embeddings)
    
    def find_similar_documents(self, doc_idx: int, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Find documents similar to a specific document in the corpus.
        
        Args:
            doc_idx: Index of the reference document
            top_k: Number of similar documents to return
            
        Returns:
            List of similar documents with similarity scores
        """
        self._validate_fitted()
        
        if doc_idx < 0 or doc_idx >= len(self.embeddings):
            raise ValueError(f"Document index {doc_idx} out of range")
        
        # Get similarities to all other documents
        doc_embedding = self.embeddings[doc_idx:doc_idx+1]
        similarities = cosine_similarity(doc_embedding, self.embeddings)[0]
        
        # Sort by similarity (excluding the document itself)
        doc_scores = [(i, score) for i, score in enumerate(similarities) if i != doc_idx]
        doc_scores.sort(key=lambda x: x[1], reverse=True)
        
        # Return top_k similar documents
        results = []
        for i, (idx, score) in enumerate(doc_scores[:top_k]):
            results.append({
                "document_index": idx,
                "similarity_score": float(score),
                "document": self.original_docs[idx]
            })
        
        return results
    
    def _get_cache_key(self, texts: List[str]) -> str:
        """Generate cache key for embeddings."""
        # Create hash from model name and texts
        content = f"{self.model_name}:{':'.join(texts)}"
        return hashlib.md5(content.encode()).hexdigest()
    
    def _load_cached_embeddings(self, texts: List[str]) -> Optional[np.ndarray]:
        """Load cached embeddings if available."""
        if not self.cache_embeddings:
            return None
        
        try:
            cache_key = self._get_cache_key(texts)
            cache_file = self.cache_dir / f"{cache_key}.pkl"
            
            if cache_file.exists():
                with open(cache_file, 'rb') as f:
                    cached_data = pickle.load(f)
                
                # Verify cache validity
                if (cached_data['model_name'] == self.model_name and 
                    cached_data['texts'] == texts):
                    logger.info(f"Loaded cached embeddings from {cache_file}")
                    return cached_data['embeddings']
                else:
                    logger.info("Cache invalid, will create new embeddings")
            
        except Exception as e:
            logger.warning(f"Failed to load cached embeddings: {e}")
        
        return None
    
    def _save_cached_embeddings(self, texts: List[str], embeddings: np.ndarray) -> None:
        """Save embeddings to cache."""
        if not self.cache_embeddings:
            return
        
        try:
            cache_key = self._get_cache_key(texts)
            cache_file = self.cache_dir / f"{cache_key}.pkl"
            
            cache_data = {
                'model_name': self.model_name,
                'texts': texts,
                'embeddings': embeddings
            }
            
            with open(cache_file, 'wb') as f:
                pickle.dump(cache_data, f)
            
            logger.info(f"Saved embeddings to cache: {cache_file}")
            
        except Exception as e:
            logger.warning(f"Failed to save embeddings to cache: {e}")