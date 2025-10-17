"""BM25-based retriever implementation for the RAGPlusSystem."""

from typing import List, Dict, Any, Optional
import logging
from rank_bm25 import BM25Okapi

from .base_retriever import BaseRetriever
from ..utils.preprocess import preprocess_text, extract_keywords
from ..utils.exceptions import RetrievalError
from ..utils.data_models import RetrievalResult

logger = logging.getLogger(__name__)


class BM25Retriever(BaseRetriever):
    """
    BM25-based retriever using the Okapi BM25 algorithm.
    
    This retriever uses term frequency and inverse document frequency
    to rank documents based on their relevance to the query.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the BM25 retriever.
        
        Args:
            config: Configuration dictionary for the retriever
        """
        super().__init__(config)
        self.bm25_index = None
        self.tokenized_corpus = []
        self.original_docs = []
        
        # BM25 parameters
        self.k1 = config.get('k1', 1.2) if config else 1.2
        self.b = config.get('b', 0.75) if config else 0.75
        
    def fit(self, corpus: List[Dict[str, Any]]) -> None:
        """
        Prepare the BM25 index with corpus data.
        
        Args:
            corpus: List of documents to index
            
        Raises:
            ValueError: If corpus is empty or malformed
            RetrievalError: If indexing fails
        """
        try:
            if not corpus:
                raise ValueError("Corpus cannot be empty")
            
            self.corpus = corpus
            self.original_docs = corpus.copy()
            
            # Extract and preprocess text for each document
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
                
                # Preprocess and tokenize
                processed_text = preprocess_text(text, lowercase=True, remove_extra_spaces=True)
                tokens = extract_keywords(processed_text, min_length=2)
                
                texts.append(processed_text)
                self.tokenized_corpus.append(tokens)
            
            # Create BM25 index
            if not self.tokenized_corpus:
                raise RetrievalError("No valid documents found for indexing")
            
            self.bm25_index = BM25Okapi(self.tokenized_corpus, k1=self.k1, b=self.b)
            self.is_fitted = True
            
            logger.info(f"BM25 index created with {len(corpus)} documents")
            
        except Exception as e:
            if isinstance(e, (ValueError, RetrievalError)):
                raise
            raise RetrievalError(f"Failed to create BM25 index: {e}")
    
    def retrieve(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """
        Retrieve top_k most relevant documents using BM25 scoring.
        
        Args:
            query: The search query string
            top_k: Number of top documents to retrieve
            
        Returns:
            List of RetrievalResult objects with relevance scores
            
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
            
            # Preprocess and tokenize query
            processed_query = preprocess_text(query, lowercase=True, remove_extra_spaces=True)
            query_tokens = extract_keywords(processed_query, min_length=2)
            
            if not query_tokens:
                logger.warning(f"No valid tokens found in query: {query}")
                return []
            
            # Get BM25 scores
            scores = self.bm25_index.get_scores(query_tokens)
            
            # Get top_k documents with scores
            doc_scores = [(i, score) for i, score in enumerate(scores)]
            doc_scores.sort(key=lambda x: x[1], reverse=True)
            
            # Build results
            results = []
            for i, (doc_idx, score) in enumerate(doc_scores[:top_k]):
                if score <= 0:  # Skip documents with no relevance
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
                        "retriever_type": "bm25",
                        "query_tokens": query_tokens
                    },
                    source_type=source_type,
                    source_id=source_id
                )
                
                results.append(result.dict())
            
            logger.info(f"BM25 retrieval returned {len(results)} results for query: {query[:50]}...")
            return results
            
        except Exception as e:
            if isinstance(e, (RuntimeError, ValueError)):
                raise
            raise RetrievalError(f"BM25 retrieval failed: {e}")
    
    def get_document_scores(self, query: str) -> List[float]:
        """
        Get BM25 scores for all documents without filtering.
        
        Args:
            query: The search query string
            
        Returns:
            List of BM25 scores for all documents
        """
        self._validate_fitted()
        self._validate_query(query)
        
        processed_query = preprocess_text(query, lowercase=True, remove_extra_spaces=True)
        query_tokens = extract_keywords(processed_query, min_length=2)
        
        if not query_tokens:
            return [0.0] * len(self.corpus)
        
        return self.bm25_index.get_scores(query_tokens).tolist()
    
    def get_top_terms(self, doc_idx: int, top_n: int = 10) -> List[str]:
        """
        Get top terms for a specific document by TF-IDF weight.
        
        Args:
            doc_idx: Document index
            top_n: Number of top terms to return
            
        Returns:
            List of top terms for the document
        """
        self._validate_fitted()
        
        if doc_idx < 0 or doc_idx >= len(self.tokenized_corpus):
            raise ValueError(f"Document index {doc_idx} out of range")
        
        doc_tokens = self.tokenized_corpus[doc_idx]
        
        # Simple term frequency counting
        term_freq = {}
        for token in doc_tokens:
            term_freq[token] = term_freq.get(token, 0) + 1
        
        # Sort by frequency
        sorted_terms = sorted(term_freq.items(), key=lambda x: x[1], reverse=True)
        
        return [term for term, freq in sorted_terms[:top_n]]