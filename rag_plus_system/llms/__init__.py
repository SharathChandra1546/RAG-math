"""LLM implementations for the RAGPlusSystem."""

from .base_llm import BaseLLM

# Import other LLMs only when needed to avoid dependency issues
def get_openai_llm():
    from .openai_llm import OpenAILLM
    return OpenAILLM

__all__ = ["BaseLLM", "get_openai_llm"]