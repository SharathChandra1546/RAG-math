"""Retriever implementations for the RAGPlusSystem."""

from .base_retriever import BaseRetriever

# Import other retrievers only when needed to avoid dependency issues
def get_bm25_retriever():
    from .bm25_retriever import BM25Retriever
    return BM25Retriever

def get_semantic_retriever():
    from .semantic_retriever import SemanticRetriever
    return SemanticRetriever

__all__ = ["BaseRetriever", "get_bm25_retriever", "get_semantic_retriever"]