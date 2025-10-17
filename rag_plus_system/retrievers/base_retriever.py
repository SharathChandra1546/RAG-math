"""Abstract base class for all retrievers in the RAGPlusSystem."""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional


class BaseRetriever(ABC):
    """
    Abstract base class for all retriever implementations.
    
    This class defines the interface that all retrievers must implement,
    ensuring consistency across different retrieval strategies (BM25, semantic, LLM-based).
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the retriever with configuration.
        
        Args:
            config: Optional configuration dictionary for the retriever
        """
        self.config = config or {}
        self.is_fitted = False
        self.corpus = []
    
    @abstractmethod
    def fit(self, corpus: List[Dict[str, Any]]) -> None:
        """
        Prepare the retriever with corpus data.
        
        This method should process the corpus and prepare any necessary
        data structures for efficient retrieval.
        
        Args:
            corpus: List of documents to index for retrieval
            
        Raises:
            ValueError: If corpus is empty or malformed
        """
        pass
    
    @abstractmethod
    def retrieve(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """
        Retrieve top_k most relevant documents for the given query.
        
        Args:
            query: The search query string
            top_k: Number of top documents to retrieve
            
        Returns:
            List of retrieved documents with relevance scores
            
        Raises:
            RuntimeError: If retriever is not fitted
            ValueError: If query is empty or top_k is invalid
        """
        pass
    
    def _validate_fitted(self) -> None:
        """Check if the retriever has been fitted with corpus data."""
        if not self.is_fitted:
            raise RuntimeError("Retriever must be fitted with corpus data before retrieval")
    
    def _validate_query(self, query: str) -> None:
        """Validate the input query."""
        if not query or not query.strip():
            raise ValueError("Query cannot be empty")
    
    def _validate_top_k(self, top_k: int) -> None:
        """Validate the top_k parameter."""
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer")
        if top_k > len(self.corpus):
            raise ValueError(f"top_k ({top_k}) cannot be larger than corpus size ({len(self.corpus)})")