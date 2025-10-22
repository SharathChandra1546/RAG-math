"""Grok LLM implementation for the RAGPlusSystem."""

from typing import Dict, Any, Optional
import logging
import requests
import json

from .base_llm import BaseLLM
from ..utils.exceptions import LLMError

logger = logging.getLogger(__name__)


class GrokLLM(BaseLLM):
    """
    Grok LLM implementation using the xAI API.
    
    Supports Grok models through the xAI API with proper error handling,
    retry logic, and configuration management.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the Grok LLM client.
        
        Args:
            config: Configuration dictionary containing Grok settings
            
        Raises:
            LLMError: If configuration is invalid or client initialization fails
        """
        super().__init__(config)
        
        # Grok specific configuration
        self.api_key = config.get("XAI_API_KEY")
        if not self.api_key:
            raise LLMError("Grok API key is required")
        
        self.base_url = config.get("base_url", "https://api.x.ai/v1")
        
        # Setup HTTP session for connection reuse
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        })
        
        # API endpoints
        self.chat_endpoint = f"{self.base_url}/chat/completions"
        
        logger.info(f"Grok client initialized for model: {self.model_name}")
    
    def generate(self, prompt: str, **kwargs) -> str:
        """
        Generate response using Grok API.
        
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
            
            # Prepare request payload
            payload = {
                "model": self.model_name,
                "messages": [
                    {"role": "user", "content": prompt}
                ],
                "max_tokens": params["max_tokens"],
                "temperature": params["temperature"],
                "stream": False
            }
            
            # Add optional parameters if provided
            if kwargs.get("top_p") is not None:
                payload["top_p"] = kwargs["top_p"]
            if kwargs.get("frequency_penalty") is not None:
                payload["frequency_penalty"] = kwargs["frequency_penalty"]
            if kwargs.get("presence_penalty") is not None:
                payload["presence_penalty"] = kwargs["presence_penalty"]
            if kwargs.get("stop") is not None:
                payload["stop"] = kwargs["stop"]
            
            # Make API call
            response = self.session.post(
                self.chat_endpoint,
                json=payload,
                timeout=60  # 60 second timeout
            )
            
            # Handle HTTP errors
            if not response.ok:
                self._handle_grok_error(response)
            
            # Parse response
            response_data = response.json()
            
            # Extract generated text
            if not response_data.get("choices"):
                raise LLMError("No response choices returned from Grok API")
            
            generated_text = response_data["choices"][0]["message"]["content"]
            if not generated_text:
                raise LLMError("Empty response from Grok API")
            
            # Log usage information if available
            if response_data.get("usage"):
                usage = response_data["usage"]
                logger.info(f"Grok API usage - Prompt tokens: {usage.get('prompt_tokens', 'N/A')}, "
                           f"Completion tokens: {usage.get('completion_tokens', 'N/A')}, "
                           f"Total tokens: {usage.get('total_tokens', 'N/A')}")
            
            return generated_text.strip()
            
        except requests.exceptions.RequestException as e:
            raise LLMError(f"Grok API request failed: {e}")
        except json.JSONDecodeError as e:
            raise LLMError(f"Failed to parse Grok API response: {e}")
        except Exception as e:
            if isinstance(e, LLMError):
                raise
            raise LLMError(f"Grok API error: {e}")
    
    def validate_connection(self) -> bool:
        """
        Validate Grok API connection and credentials.
        
        Returns:
            True if connection is valid, False otherwise
        """
        try:
            # Make a minimal API call to test connection
            payload = {
                "model": self.model_name,
                "messages": [{"role": "user", "content": "Hello"}],
                "max_tokens": 1,
                "temperature": 0
            }
            
            response = self.session.post(
                self.chat_endpoint,
                json=payload,
                timeout=30
            )
            
            if response.ok:
                logger.info("Grok connection validation successful")
                return True
            else:
                logger.error(f"Grok connection validation failed: {response.status_code} - {response.text}")
                return False
                
        except Exception as e:
            logger.error(f"Grok connection validation failed: {e}")
            return False
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the current model.
        
        Returns:
            Dictionary with model information
        """
        return {
            "provider": "grok",
            "model_name": self.model_name,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "api_key_configured": bool(self.api_key),
            "base_url": self.base_url
        }
    
    def _handle_grok_error(self, response: requests.Response) -> None:
        """
        Map Grok API errors to LLMError exceptions.
        
        Args:
            response: HTTP response object
            
        Raises:
            LLMError: Appropriate error based on status code
        """
        status_code = response.status_code
        response_text = response.text
        
        if status_code == 401:
            raise LLMError("Invalid Grok API key")
        elif status_code == 429:
            raise LLMError("Grok API rate limit exceeded")
        elif status_code == 402:
            raise LLMError("Grok API quota exceeded")
        elif status_code == 404:
            raise LLMError(f"Grok model not found: {self.model_name}")
        elif status_code == 400:
            raise LLMError(f"Bad request to Grok API: {response_text}")
        elif status_code >= 500:
            raise LLMError(f"Grok API server error: {status_code}")
        else:
            raise LLMError(f"Grok API error {status_code}: {response_text}")
    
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
    
    def cleanup(self) -> None:
        """Cleanup resources."""
        if hasattr(self, 'session'):
            self.session.close()
            logger.info("Grok LLM session closed")