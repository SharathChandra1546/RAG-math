"""Configuration management for the RAGPlusSystem."""

import os
import yaml
import re
from typing import Dict, Any, Optional
from pathlib import Path
import logging

from .exceptions import ConfigurationError
from .config_schema import RAGSystemConfig
from .env_config import EnvConfig

logger = logging.getLogger(__name__)


class ConfigManager:
    """
    Manages configuration loading, validation, and environment variable substitution.
    
    Supports YAML configuration files with environment variable substitution
    using the ${VAR_NAME} syntax.
    """
    
    def __init__(self, config_path: Optional[str] = None, env_file: Optional[str] = None):
        """
        Initialize the configuration manager.
        
        Args:
            config_path: Path to the configuration file. If None, looks for config.yaml
            env_file: Path to .env file. If None, looks for .env
        """
        self.config_path = config_path or "config.yaml"
        self.env_config = EnvConfig(env_file)
        self.config = {}
    
    def load_config(self) -> Dict[str, Any]:
        """
        Load configuration from environment variables and YAML file.
        Environment variables take precedence over YAML configuration.
        
        Returns:
            Loaded and processed configuration dictionary
            
        Raises:
            ConfigurationError: If configuration is invalid
        """
        try:
            # Start with environment-based configuration
            self.config = self.env_config.get_full_config()
            
            # Override with YAML file if it exists
            config_file = Path(self.config_path)
            if config_file.exists():
                with open(config_file, 'r', encoding='utf-8') as f:
                    yaml_config = yaml.safe_load(f)
                
                if yaml_config:
                    # Substitute environment variables in YAML
                    yaml_config = self._substitute_env_vars(yaml_config)
                    
                    # Merge YAML config with env config (YAML overrides env)
                    self.config = self._merge_configs(self.config, yaml_config)
                    logger.info(f"Configuration merged from {self.config_path} and environment variables")
                else:
                    logger.info("Using environment-based configuration only")
            else:
                logger.info("Using environment-based configuration only (no YAML file found)")
            
            # Validate final configuration
            self._validate_config()
            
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
    
    def _merge_configs(self, base_config: Dict[str, Any], override_config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Merge two configuration dictionaries, with override_config taking precedence.
        
        Args:
            base_config: Base configuration dictionary
            override_config: Override configuration dictionary
            
        Returns:
            Merged configuration dictionary
        """
        merged = base_config.copy()
        
        for key, value in override_config.items():
            if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
                merged[key] = self._merge_configs(merged[key], value)
            else:
                merged[key] = value
        
        return merged
    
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
        Get default configuration structure using environment variables.
        
        Returns:
            Default configuration dictionary
        """
        return self.env_config.get_full_config()
    
    def get_env_status(self) -> Dict[str, Any]:
        """Get environment configuration status."""
        return self.env_config.get_env_status()