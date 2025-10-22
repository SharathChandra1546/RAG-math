"""Environment configuration loader for RAGPlusSystem."""

import os
from typing import Dict, Any, Optional
from pathlib import Path
import logging

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

logger = logging.getLogger(__name__)


class EnvConfig:
    """Environment configuration manager."""
    
    def __init__(self, env_file: Optional[str] = None):
        """
        Initialize environment configuration.
        
        Args:
            env_file: Path to .env file (optional)
        """
        self.env_file = env_file or ".env"
        self._load_env_file()
    
    def _load_env_file(self) -> None:
        """Load environment variables from .env file if it exists."""
        if load_dotenv is None:
            logger.warning("python-dotenv not installed, skipping .env file loading")
            return
        
        env_path = Path(self.env_file)
        if env_path.exists():
            load_dotenv(env_path)
            logger.info(f"Loaded environment variables from {self.env_file}")
        else:
            logger.info(f"No .env file found at {self.env_file}, using system environment variables")
    
    def get_llm_config(self) -> Dict[str, Any]:
        """Get LLM configuration from environment variables."""
        return {
            "type": "grok",
            "model_name": os.getenv("GROK_MODEL", "grok-beta"),
            "api_key": os.getenv("XAI_API_KEY"),
            "base_url": os.getenv("XAI_BASE_URL", "https://api.x.ai/v1"),
            "max_tokens": int(os.getenv("GROK_MAX_TOKENS", "1000")),
            "temperature": float(os.getenv("GROK_TEMPERATURE", "0.1")),
            "max_retries": int(os.getenv("GROK_MAX_RETRIES", "3")),
            "retry_delay": float(os.getenv("GROK_RETRY_DELAY", "1.0"))
        }
    
    def get_retriever_config(self) -> Dict[str, Any]:
        """Get retriever configuration from environment variables."""
        return {
            "type": os.getenv("RETRIEVER_TYPE", "semantic"),
            "model_name": os.getenv("RETRIEVER_MODEL", "all-MiniLM-L6-v2"),
            "top_k_knowledge": int(os.getenv("TOP_K_KNOWLEDGE", "3")),
            "top_k_application": int(os.getenv("TOP_K_APPLICATION", "2")),
            "cache_embeddings": True
        }
    
    def get_corpora_config(self) -> Dict[str, Any]:
        """Get corpora configuration from environment variables."""
        return {
            "knowledge_path": os.getenv("KNOWLEDGE_CORPUS_PATH", "data/knowledge_corpus.json"),
            "application_path": os.getenv("APPLICATION_CORPUS_PATH", "data/application_corpus.json")
        }
    
    def get_logging_config(self) -> Dict[str, Any]:
        """Get logging configuration from environment variables."""
        config = {
            "level": os.getenv("LOG_LEVEL", "INFO"),
            "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        }
        
        log_file = os.getenv("LOG_FILE")
        if log_file:
            config["file"] = log_file
        
        return config
    
    def get_pipeline_mode(self) -> str:
        """Get pipeline mode from environment variables."""
        return os.getenv("PIPELINE_MODE", "rag_plus")
    
    def get_streamlit_config(self) -> Dict[str, Any]:
        """Get Streamlit configuration from environment variables."""
        return {
            "port": int(os.getenv("STREAMLIT_PORT", "8501")),
            "host": os.getenv("STREAMLIT_HOST", "localhost")
        }
    
    def get_full_config(self) -> Dict[str, Any]:
        """Get complete system configuration."""
        return {
            "llm": self.get_llm_config(),
            "retriever": self.get_retriever_config(),
            "corpora": self.get_corpora_config(),
            "mode": self.get_pipeline_mode(),
            "logging": self.get_logging_config()
        }
    
    def validate_required_vars(self) -> bool:
        """
        Validate that required environment variables are set.
        
        Returns:
            True if all required variables are set, False otherwise
        """
        required_vars = ["XAI_API_KEY"]
        missing_vars = []
        
        for var in required_vars:
            if not os.getenv(var):
                missing_vars.append(var)
        
        if missing_vars:
            logger.error(f"Missing required environment variables: {missing_vars}")
            return False
        
        return True
    
    def get_env_status(self) -> Dict[str, Any]:
        """Get status of environment configuration."""
        return {
            "env_file_exists": Path(self.env_file).exists(),
            "env_file_path": str(Path(self.env_file).absolute()),
            "xai_api_key_set": bool(os.getenv("XAI_API_KEY")),
            "required_vars_valid": self.validate_required_vars(),
            "loaded_vars": {
                key: "***" if "key" in key.lower() or "token" in key.lower() else value
                for key, value in os.environ.items()
                if key.startswith(("XAI_", "GROK_", "RETRIEVER_", "TOP_K_", "PIPELINE_", "LOG_", "STREAMLIT_"))
            }
        }