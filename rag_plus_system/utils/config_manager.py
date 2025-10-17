"""Configuration management for the RAGPlusSystem."""

import os
import yaml
import re
from typing import Dict, Any, Optional
from pathlib import Path
import logging

from .exceptions import ConfigurationError
from .config_schema import RAGSystemConfig

logger = logging.getLogger(__name__)


class ConfigManager:
    """
    Manages configuration loading, validation, and environment variable substitution.
    
    Supports YAML configuration files with environment variable substitution
    using the ${VAR_NAME} syntax.
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize the configuration manager.
        
        Args:
            config_path: Path to the configuration file. If None, looks for config.yaml
        """
        self.config_path = config_path or "config.yaml"
        self.config = {}
    
    def load_config(self) -> Dict[str, Any]:
        """
        Load configuration from YAML file with environment variable substitution.
        
        Returns:
            Loaded and processed configuration dictionary
            
        Raises:
            ConfigurationError: If config file is missing or invalid
        """
        try:
            config_file = Path(self.config_path)
            if not config_file.exists():
                raise ConfigurationError(f"Configuration file not found: {self.config_path}")
            
            with open(config_file, 'r', encoding='utf-8') as f:
                raw_config = yaml.safe_load(f)
            
            if not raw_config:
                raise ConfigurationError("Configuration file is empty")
            
            # Substitute environment variables
            self.config = self._substitute_env_vars(raw_config)
            
            # Validate configuration
            self._validate_config()
            
            logger.info(f"Configuration loaded successfully from {self.config_path}")
            return self.config
            
        except yaml.YAMLError as e:
            raise ConfigurationError(f"Invalid YAML in configuration file: {e}")
        except Exception as e:
            raise ConfigurationError(f"Failed to load configuration: {e}")
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value by key with dot notation support.
        
        Args:
            key: Configuration key (supports dot notation like 'llm.model_name')
            default: Default value if key is not found
            
        Returns:
            Configuration value or default
        """
        keys = key.split('.')
        value = self.config
        
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default
    
    def _substitute_env_vars(self, config: Any) -> Any:
        """
        Recursively substitute environment variables in configuration.
        
        Supports ${VAR_NAME} and ${VAR_NAME:default_value} syntax.
        
        Args:
            config: Configuration object (dict, list, or string)
            
        Returns:
            Configuration with environment variables substituted
        """
        if isinstance(config, dict):
            return {k: self._substitute_env_vars(v) for k, v in config.items()}
        elif isinstance(config, list):
            return [self._substitute_env_vars(item) for item in config]
        elif isinstance(config, str):
            return self._substitute_string_env_vars(config)
        else:
            return config
    
    def _substitute_string_env_vars(self, text: str) -> str:
        """
        Substitute environment variables in a string.
        
        Args:
            text: String that may contain ${VAR_NAME} or ${VAR_NAME:default} patterns
            
        Returns:
            String with environment variables substituted
        """
        # Pattern matches ${VAR_NAME} or ${VAR_NAME:default_value}
        pattern = r'\$\{([^}:]+)(?::([^}]*))?\}'
        
        def replace_var(match):
            var_name = match.group(1)
            default_value = match.group(2) if match.group(2) is not None else ""
            
            env_value = os.getenv(var_name)
            if env_value is not None:
                return env_value
            elif default_value:
                return default_value
            else:
                logger.warning(f"Environment variable {var_name} not found, using empty string")
                return ""
        
        return re.sub(pattern, replace_var, text)
    
    def _validate_config(self) -> None:
        """
        Validate the loaded configuration using Pydantic schema.
        
        Raises:
            ConfigurationError: If configuration is invalid
        """
        try:
            # Validate using Pydantic schema
            validated_config = RAGSystemConfig(**self.config)
            # Update config with validated data (includes defaults)
            self.config = validated_config.dict()
            logger.info("Configuration validation passed")
            
        except Exception as e:
            raise ConfigurationError(f"Configuration validation failed: {e}")
    
    def get_default_config(self) -> Dict[str, Any]:
        """
        Get default configuration structure.
        
        Returns:
            Default configuration dictionary
        """
        return {
            'llm': {
                'type': 'openai',
                'model_name': 'gpt-4-turbo',
                'api_key': '${OPENAI_API_KEY}',
                'max_tokens': 1000,
                'temperature': 0.1,
                'max_retries': 3,
                'retry_delay': 1.0
            },
            'retriever': {
                'type': 'semantic',
                'model_name': 'all-MiniLM-L6-v2',
                'top_k_knowledge': 3,
                'top_k_application': 2
            },
            'corpora': {
                'knowledge_path': 'data/knowledge_corpus.json',
                'application_path': 'data/application_corpus.json'
            },
            'mode': 'rag_plus',
            'logging': {
                'level': 'INFO',
                'file': 'rag_system.log'
            }
        }