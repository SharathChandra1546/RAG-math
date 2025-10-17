"""Abstract base class for all LLM implementations in the RAGPlusSystem."""

from abc import ABC, abstractmethod
from typing import Optional, Dict, Any
import time
import logging

logger = logging.getLogger(__name__)


class BaseLLM(ABC):
    """
    Abstract base class for all LLM implementations.
    
    This class defines the interface that all LLM providers must implement,
    ensuring consistency across different LLM services (OpenAI, HuggingFace, local).
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the LLM with configuration.
        
        Args:
            config: Configuration dictionary containing LLM settings
        """
        self.config = config
        self.model_name = config.get("model_name", "default")
        self.max_tokens = config.get("max_tokens", 1000)
        self.temperature = config.get("temperature", 0.1)
        self.max_retries = config.get("max_retries", 3)
        self.retry_delay = config.get("retry_delay", 1.0)
    
    @abstractmethod
    def generate(self, prompt: str, **kwargs) -> str:
        """
        Generate response from the given prompt.
        
        Args:
            prompt: The input prompt for the LLM
            **kwargs: Additional generation parameters
            
        Returns:
            Generated response string
            
        Raises:
            LLMError: If generation fails after retries
        """
        pass
    
    @abstractmethod
    def validate_connection(self) -> bool:
        """
        Validate LLM connection and credentials.
        
        Returns:
            True if connection is valid, False otherwise
        """
        pass
    
    def generate_with_retry(self, prompt: str, **kwargs) -> str:
        """
        Generate response with retry logic and exponential backoff.
        
        Args:
            prompt: The input prompt for the LLM
            **kwargs: Additional generation parameters
            
        Returns:
            Generated response string
            
        Raises:
            LLMError: If all retry attempts fail
        """
        last_exception = None
        
        for attempt in range(self.max_retries):
            try:
                return self.generate(prompt, **kwargs)
            except Exception as e:
                last_exception = e
                if attempt < self.max_retries - 1:
                    delay = self.retry_delay * (2 ** attempt)  # Exponential backoff
                    logger.warning(f"LLM generation attempt {attempt + 1} failed: {e}. Retrying in {delay}s...")
                    time.sleep(delay)
                else:
                    logger.error(f"All {self.max_retries} LLM generation attempts failed")
        
        from ..utils.exceptions import LLMError
        raise LLMError(f"Failed to generate response after {self.max_retries} attempts: {last_exception}")
    
    def _validate_prompt(self, prompt: str) -> None:
        """Validate the input prompt."""
        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty")
        
        if len(prompt) > 100000:  # Reasonable limit
            raise ValueError("Prompt is too long (>100k characters)")
    
    def _prepare_generation_params(self, **kwargs) -> Dict[str, Any]:
        """Prepare generation parameters with defaults."""
        params = {
            "max_tokens": kwargs.get("max_tokens", self.max_tokens),
            "temperature": kwargs.get("temperature", self.temperature),
        }
        return params