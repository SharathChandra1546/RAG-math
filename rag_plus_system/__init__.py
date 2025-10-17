"""
RAGPlusSystem - A modular Retrieval-Augmented Generation system.

This package implements two independent but related pipelines:
- RAG Mode: Retrieves only knowledge corpus entries relevant to the query
- RAG+ Mode: Retrieves knowledge corpus + related application corpus entries
"""

__version__ = "1.0.0"
__author__ = "RAGPlusSystem Team"

# Import only when needed to avoid dependency issues
__version__ = "1.0.0"
__author__ = "RAGPlusSystem Team"

def get_rag_pipeline():
    from .pipeline.rag_pipeline import RAGPipeline
    return RAGPipeline

def get_rag_plus_pipeline():
    from .pipeline.rag_plus_pipeline import RAGPlusPipeline
    return RAGPlusPipeline