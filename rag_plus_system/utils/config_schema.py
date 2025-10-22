"""Configuration schema validation using Pydantic models."""

from typing import Optional, Literal
from pydantic import BaseModel, Field, validator
from pathlib import Path


class LLMConfig(BaseModel):
    """Configuration for LLM providers."""
    
    model_config = {"protected_namespaces": ()}
    
    type: Literal["grok"] = Field(..., description="LLM provider type")
    model_name: str = Field(..., description="Model name or identifier")
    api_key: Optional[str] = Field(None, description="API key for external providers")
    base_url: Optional[str] = Field(None, description="Custom base URL for API endpoints")
    max_tokens: int = Field(1000, ge=1, le=100000, description="Maximum tokens to generate")
    temperature: float = Field(0.1, ge=0.0, le=2.0, description="Sampling temperature")
    max_retries: int = Field(3, ge=1, le=10, description="Maximum retry attempts")
    retry_delay: float = Field(1.0, ge=0.1, le=60.0, description="Initial retry delay in seconds")
    
    @validator('api_key')
    def validate_api_key_for_grok(cls, v, values):
        """Validate that Grok has an API key."""
        if not v:
            raise ValueError("Grok LLM requires an api_key")
        return v
    
    @validator('model_name')
    def validate_model_name_for_grok(cls, v, values):
        """Validate Grok model names."""
        valid_grok_models = ['grok-beta', 'grok-vision-beta']
        if v not in valid_grok_models:
            raise ValueError(f"Invalid Grok model. Valid options: {valid_grok_models}")
        return v


class RetrieverConfig(BaseModel):
    """Configuration for retriever implementations."""
    
    model_config = {"protected_namespaces": ()}
    
    type: Literal["bm25", "semantic", "llm"] = Field(..., description="Retriever type")
    model_name: Optional[str] = Field("all-MiniLM-L6-v2", description="Model name for semantic retriever")
    top_k_knowledge: int = Field(3, ge=1, le=20, description="Number of knowledge entries to retrieve")
    top_k_application: int = Field(2, ge=1, le=10, description="Number of application entries to retrieve")
    cache_embeddings: bool = Field(True, description="Whether to cache embeddings")
    
    @validator('model_name')
    def validate_model_name_for_semantic(cls, v, values):
        """Validate that semantic retriever has a model name."""
        if values.get('type') == 'semantic' and not v:
            raise ValueError("Semantic retriever requires a model_name")
        return v


class CorporaConfig(BaseModel):
    """Configuration for corpus file paths."""
    
    knowledge_path: str = Field(..., description="Path to knowledge corpus JSON file")
    application_path: str = Field(..., description="Path to application corpus JSON file")
    
    @validator('knowledge_path', 'application_path')
    def validate_file_exists(cls, v):
        """Validate that corpus files exist."""
        path = Path(v)
        if not path.exists():
            raise ValueError(f"Corpus file not found: {v}")
        if not path.suffix.lower() == '.json':
            raise ValueError(f"Corpus file must be JSON: {v}")
        return v


class LoggingConfig(BaseModel):
    """Configuration for logging."""
    
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field("INFO", description="Logging level")
    file: Optional[str] = Field(None, description="Log file path")
    format: str = Field(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        description="Log message format"
    )


class RAGSystemConfig(BaseModel):
    """Complete configuration schema for the RAG system."""
    
    llm: LLMConfig = Field(..., description="LLM configuration")
    retriever: RetrieverConfig = Field(..., description="Retriever configuration")
    corpora: CorporaConfig = Field(..., description="Corpora configuration")
    mode: Literal["rag", "rag_plus"] = Field("rag_plus", description="Pipeline mode")
    logging: LoggingConfig = Field(default_factory=LoggingConfig, description="Logging configuration")
    
    class Config:
        """Pydantic configuration."""
        extra = "forbid"  # Don't allow extra fields
        validate_assignment = True  # Validate on assignment