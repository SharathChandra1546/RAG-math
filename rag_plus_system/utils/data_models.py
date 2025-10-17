"""Data models for the RAGPlusSystem using Pydantic."""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field, validator


class KnowledgeEntry(BaseModel):
    """Model for knowledge corpus entries."""
    
    knowledge_id: str = Field(..., description="Unique identifier for the knowledge entry")
    title: str = Field(..., description="Title or name of the concept")
    content: str = Field(..., description="Detailed explanation of the concept")
    category: Optional[str] = Field(None, description="Category or domain of the knowledge")
    
    @validator('knowledge_id', 'title', 'content')
    def validate_non_empty_strings(cls, v):
        """Ensure required string fields are not empty."""
        if not v or not v.strip():
            raise ValueError("Field cannot be empty")
        return v.strip()
    
    def get_searchable_text(self) -> str:
        """Get combined text for search indexing."""
        parts = [self.title, self.content]
        if self.category:
            parts.append(self.category)
        return " ".join(parts)


class ApplicationEntry(BaseModel):
    """Model for application corpus entries (problems and solutions)."""
    
    problem: str = Field(..., description="Problem statement or question")
    rationale: str = Field(..., description="Solution explanation and reasoning")
    options: str = Field(..., description="Multiple choice options if applicable")
    correct: str = Field(..., description="Correct answer identifier")
    annotated_formula: str = Field(..., description="Mathematical formula representation")
    category: str = Field(..., description="Problem category or domain")
    
    @validator('problem', 'rationale', 'options', 'correct', 'annotated_formula', 'category')
    def validate_non_empty_strings(cls, v):
        """Ensure all string fields are not empty."""
        if not v or not v.strip():
            raise ValueError("Field cannot be empty")
        return v.strip()
    
    def get_searchable_text(self) -> str:
        """Get combined text for search indexing."""
        return f"{self.problem} {self.rationale} {self.category}"


class RetrievalResult(BaseModel):
    """Model for retrieval operation results."""
    
    content: str = Field(..., description="Retrieved content text")
    score: float = Field(..., ge=0.0, description="Relevance score")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")
    source_type: str = Field(..., description="Source type: 'knowledge' or 'application'")
    source_id: Optional[str] = Field(None, description="Original entry identifier")
    
    @validator('source_type')
    def validate_source_type(cls, v):
        """Validate source type is one of the allowed values."""
        allowed_types = ['knowledge', 'application']
        if v not in allowed_types:
            raise ValueError(f"source_type must be one of {allowed_types}")
        return v
    
    class Config:
        """Pydantic configuration."""
        extra = "allow"  # Allow extra fields in metadata


class KnowledgeCorpus(BaseModel):
    """Container for knowledge corpus entries."""
    
    entries: List[KnowledgeEntry] = Field(..., description="List of knowledge entries")
    
    @validator('entries')
    def validate_non_empty_entries(cls, v):
        """Ensure corpus is not empty."""
        if not v:
            raise ValueError("Knowledge corpus cannot be empty")
        return v
    
    def get_entry_by_id(self, knowledge_id: str) -> Optional[KnowledgeEntry]:
        """Get knowledge entry by ID."""
        for entry in self.entries:
            if entry.knowledge_id == knowledge_id:
                return entry
        return None
    
    def get_entries_by_category(self, category: str) -> List[KnowledgeEntry]:
        """Get all entries in a specific category."""
        return [entry for entry in self.entries if entry.category == category]
    
    def to_dict_list(self) -> List[Dict[str, Any]]:
        """Convert to list of dictionaries for retriever compatibility."""
        return [entry.dict() for entry in self.entries]


class ApplicationCorpus(BaseModel):
    """Container for application corpus entries."""
    
    entries: List[ApplicationEntry] = Field(..., description="List of application entries")
    
    @validator('entries')
    def validate_non_empty_entries(cls, v):
        """Ensure corpus is not empty."""
        if not v:
            raise ValueError("Application corpus cannot be empty")
        return v
    
    def get_entries_by_category(self, category: str) -> List[ApplicationEntry]:
        """Get all entries in a specific category."""
        return [entry for entry in self.entries if entry.category == category]
    
    def get_categories(self) -> List[str]:
        """Get all unique categories in the corpus."""
        return list(set(entry.category for entry in self.entries))
    
    def to_dict_list(self) -> List[Dict[str, Any]]:
        """Convert to list of dictionaries for retriever compatibility."""
        return [entry.dict() for entry in self.entries]


class QueryContext(BaseModel):
    """Model for query processing context."""
    
    query: str = Field(..., description="Original user query")
    mode: str = Field(..., description="Processing mode: 'rag' or 'rag_plus'")
    knowledge_results: List[RetrievalResult] = Field(default_factory=list, description="Retrieved knowledge")
    application_results: List[RetrievalResult] = Field(default_factory=list, description="Retrieved applications")
    
    @validator('query')
    def validate_query(cls, v):
        """Ensure query is not empty."""
        if not v or not v.strip():
            raise ValueError("Query cannot be empty")
        return v.strip()
    
    @validator('mode')
    def validate_mode(cls, v):
        """Validate processing mode."""
        allowed_modes = ['rag', 'rag_plus']
        if v not in allowed_modes:
            raise ValueError(f"mode must be one of {allowed_modes}")
        return v
    
    def get_all_results(self) -> List[RetrievalResult]:
        """Get all retrieval results combined."""
        return self.knowledge_results + self.application_results
    
    def has_knowledge_results(self) -> bool:
        """Check if knowledge results are available."""
        return len(self.knowledge_results) > 0
    
    def has_application_results(self) -> bool:
        """Check if application results are available."""
        return len(self.application_results) > 0