"""Custom exceptions for the RAGPlusSystem."""


class RAGSystemError(Exception):
    """Base exception for all RAG system errors."""
    pass


class ConfigurationError(RAGSystemError):
    """Raised when there are configuration-related errors."""
    pass


class CorpusError(RAGSystemError):
    """Raised when there are corpus loading and processing errors."""
    pass


class RetrievalError(RAGSystemError):
    """Raised when there are retrieval operation errors."""
    pass


class LLMError(RAGSystemError):
    """Raised when there are LLM communication errors."""
    pass