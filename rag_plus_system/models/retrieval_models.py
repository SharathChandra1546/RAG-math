"""Data models for retrieval results and contexts."""

from typing import Dict, Any, List, Optional, Literal
from pydantic import BaseModel, Field, validator


class RetrievalResult(BaseModel):
    """Model for a single retrieval result."""
    
    content: str = Field(
        ..., 
        description="Retrieved content text",
        min_length=1
    )
    score: float = Field(
        ..., 
        description="Relevance score (0.0 to 1.0)",
        ge=0.0,
        le=1.0
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Additional metadata about the result"
    )
    source_type: Literal["knowledge", "application"] = Field(
        ..., 
        description="Type of source corpus"
    )
    
    @validator('content')
    def validate_content(cls, v):
        """Validate content is not empty."""
        if not v.strip():
            raise ValueError("Content cannot be empty or whitespace only")
        return v.strip()
    
    def get_display_text(self) -> str:
        """
        Get formatted text for display.
        
        Returns:
            Formatted content with metadata
        """
        if self.source_type == "knowledge":
            title = self.metadata.get("title", "Unknown")
            return f"**{title}**\n{self.content}"
        else:
            return f"**Problem Example**\n{self.content}"
    
    def to_context_string(self) -> str:
        """
        Convert to string format for LLM context.
        
        Returns:
            Formatted string for prompt inclusion
        """
        if self.source_type == "knowledge":
            title = self.metadata.get("title", "Concept")
            return f"{title}: {self.content}"
        else:
            problem = self.metadata.get("problem", "")
            rationale = self.metadata.get("rationale", "")
            return f"Example Problem: {problem}\nSolution: {rationale}"


class RetrievalContext(BaseModel):
    """Model for combined retrieval context."""
    
    knowledge_results: List[RetrievalResult] = Field(
        default_factory=list,
        description="Retrieved knowledge entries"
    )
    application_results: List[RetrievalResult] = Field(
        default_factory=list,
        description="Retrieved application examples"
    )
    query: str = Field(
        ..., 
        description="Original query that generated this context",
        min_length=1
    )
    
    @validator('query')
    def validate_query(cls, v):
        """Validate query is not empty."""
        if not v.strip():
            raise ValueError("Query cannot be empty or whitespace only")
        return v.strip()
    
    def get_knowledge_context(self) -> str:
        """
        Get formatted knowledge context for LLM prompt.
        
        Returns:
            Formatted knowledge context string
        """
        if not self.knowledge_results:
            return "No relevant knowledge found."
        
        context_parts = []
        for i, result in enumerate(self.knowledge_results, 1):
            context_parts.append(f"{i}. {result.to_context_string()}")
        
        return "\n".join(context_parts)
    
    def get_application_context(self) -> str:
        """
        Get formatted application context for LLM prompt.
        
        Returns:
            Formatted application context string
        """
        if not self.application_results:
            return "No relevant examples found."
        
        context_parts = []
        for i, result in enumerate(self.application_results, 1):
            context_parts.append(f"{i}. {result.to_context_string()}")
        
        return "\n".join(context_parts)
    
    def has_knowledge(self) -> bool:
        """Check if knowledge results are available."""
        return len(self.knowledge_results) > 0
    
    def has_applications(self) -> bool:
        """Check if application results are available."""
        return len(self.application_results) > 0
    
    def get_total_results(self) -> int:
        """Get total number of retrieved results."""
        return len(self.knowledge_results) + len(self.application_results)
    
    def get_categories(self) -> List[str]:
        """
        Get all categories from retrieved results.
        
        Returns:
            List of unique categories
        """
        categories = set()
        
        for result in self.knowledge_results:
            category = result.metadata.get("category")
            if category:
                categories.add(category)
        
        for result in self.application_results:
            category = result.metadata.get("category")
            if category:
                categories.add(category)
        
        return sorted(list(categories))
    
    def to_summary_dict(self) -> Dict[str, Any]:
        """
        Get summary information about the retrieval context.
        
        Returns:
            Dictionary with context summary
        """
        return {
            "query": self.query,
            "knowledge_count": len(self.knowledge_results),
            "application_count": len(self.application_results),
            "total_results": self.get_total_results(),
            "categories": self.get_categories(),
            "has_sufficient_context": self.get_total_results() > 0
        }