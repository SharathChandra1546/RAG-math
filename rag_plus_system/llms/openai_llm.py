"""OpenAI LLM implementation for the RAGPlusSystem."""

from typing import Dict, Any, Optional
import logging
from openai import OpenAI

from .base_llm import BaseLLM
from ..utils.exceptions import LLMError

logger = logging.getLogger(__name__)


class OpenAILLM(BaseLLM):
    """
    OpenAI LLM implementation using the OpenAI API.
    
    Supports GPT models through the OpenAI API with proper error handling,
    retry logic, and configuration management.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the OpenAI LLM client.
        
        Args:
            config: Configuration dictionary containing OpenAI settings
            
        Raises:
            LLMError: If configuration is invalid or client initialization fails
        """
        super().__init__(config)
        
        # OpenAI specific configuration
        self.api_key = config.get("api_key")
        if not self.api_key:
            raise LLMError("OpenAI API key is required")
        
        self.organization = config.get("organization")
        self.base_url = config.get("base_url")
        
        # Initialize OpenAI client
        try:
            client_kwargs = {"api_key": self.api_key}
            if self.organization:
                client_kwargs["organization"] = self.organization
            if self.base_url:
                client_kwargs["base_url"] = self.base_url
                
            self.client = OpenAI(**client_kwargs)
            logger.info(f"OpenAI client initialized for model: {self.model_name}")
            
        except Exception as e:
            raise LLMError(f"Failed to initialize OpenAI client: {e}")
    
    def generate(self, prompt: str, **kwargs) -> str:
        """
        Generate response using OpenAI API.
        
        Args:
            prompt: The input prompt for generation
            **kwargs: Additional generation parameters
            
        Returns:
            Generated response string
            
        Raises:
            LLMError: If generation fails
        """
        try:
            # Validate prompt
            self._validate_prompt(prompt)
            
            # Prepare generation parameters
            params = self._prepare_generation_params(**kwargs)
            
            # Make API call
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                max_tokens=params["max_tokens"],
                temperature=params["temperature"],
                top_p=kwargs.get("top_p", 1.0),
                frequency_penalty=kwargs.get("frequency_penalty", 0.0),
                presence_penalty=kwargs.get("presence_penalty", 0.0),
                stop=kwargs.get("stop"),
            )
            
            # Extract response text
            if not response.choices:
                raise LLMError("No response choices returned from OpenAI API")
            
            generated_text = response.choices[0].message.content
            if not generated_text:
                raise LLMError("Empty response from OpenAI API")
            
            # Log usage information
            if hasattr(response, 'usage') and response.usage:
                logger.info(f"OpenAI API usage - Prompt tokens: {response.usage.prompt_tokens}, "
                           f"Completion tokens: {response.usage.completion_tokens}, "
                           f"Total tokens: {response.usage.total_tokens}")
            
            return generated_text.strip()
            
        except Exception as e:
            if isinstance(e, LLMError):
                raise
            
            # Handle specific OpenAI errors
            error_msg = str(e)
            if "rate_limit" in error_msg.lower():
                raise LLMError(f"OpenAI rate limit exceeded: {e}")
            elif "insufficient_quota" in error_msg.lower():
                raise LLMError(f"OpenAI quota exceeded: {e}")
            elif "invalid_api_key" in error_msg.lower():
                raise LLMError(f"Invalid OpenAI API key: {e}")
            elif "model_not_found" in error_msg.lower():
                raise LLMError(f"OpenAI model not found: {self.model_name}")
            else:
                raise LLMError(f"OpenAI API error: {e}")
    
    def validate_connection(self) -> bool:
        """
        Validate OpenAI API connection and credentials.
        
        Returns:
            True if connection is valid, False otherwise
        """
        try:
            # Make a minimal API call to test connection
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": "Hello"}],
                max_tokens=1,
                temperature=0
            )
            
            logger.info("OpenAI connection validation successful")
            return True
            
        except Exception as e:
            logger.error(f"OpenAI connection validation failed: {e}")
            return False
    
    def get_available_models(self) -> list:
        """
        Get list of available OpenAI models.
        
        Returns:
            List of available model names
            
        Raises:
            LLMError: If API call fails
        """
        try:
            models = self.client.models.list()
            model_names = [model.id for model in models.data]
            return sorted(model_names)
            
        except Exception as e:
            raise LLMError(f"Failed to get OpenAI models: {e}")
    
    def estimate_tokens(self, text: str) -> int:
        """
        Estimate token count for text (rough approximation).
        
        Args:
            text: Input text
            
        Returns:
            Estimated token count
        """
        # Rough estimation: ~4 characters per token for English text
        return len(text) // 4
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the current model.
        
        Returns:
            Dictionary with model information
        """
        return {
            "provider": "openai",
            "model_name": self.model_name,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "api_key_configured": bool(self.api_key),
            "organization": self.organization,
            "base_url": self.base_url
        }