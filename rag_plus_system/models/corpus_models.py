"""Data models for corpus entries and collections."""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field, validator


class KnowledgeEntry(BaseModel):
    """Model for a single knowledge corpus entry."""
    
    knowledge_id: str = Field(
        ..., 
        description="Unique identifier for the knowledge entry",
        min_length=1
    )
    title: str = Field(
        ..., 
        description="Title or name of the concept",
        min_length=1
    )
    content: str = Field(
        ..., 
        description="Detailed explanation of the concept",
        min_length=10
    )
    category: Optional[str] = Field(
        None, 
        description="Category or domain of the knowledge"
    )
    
    @validator('knowledge_id')
    def validate_knowledge_id(cls, v):
        """Validate knowledge ID format."""
        if not v.replace('_', '').replace('-', '').isalnum():
            raise ValueError("Knowledge ID must contain only alphanumeric characters, hyphens, and underscores")
        return v.lower()
    
    @validator('title', 'content')
    def validate_text_fields(cls, v):
        """Validate text fields are not empty after stripping."""
        if not v.strip():
            raise ValueError("Text fields cannot be empty or whitespace only")
        return v.strip()
    
    def get_searchable_text(self) -> str:
        """
        Get combined text for search indexing.
        
        Returns:
            Combined title and content for searching
        """
        return f"{self.title} {self.content}"
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for retrieval results."""
        return {
            "knowledge_id": self.knowledge_id,
            "title": self.title,
            "content": self.content,
            "category": self.category,
            "type": "knowledge"
        }


class ApplicationEntry(BaseModel):
    """Model for a single application corpus entry."""
    
    problem: str = Field(
        ..., 
        description="Problem statement or question",
        min_length=10
    )
    rationale: str = Field(
        ..., 
        description="Step-by-step solution explanation",
        min_length=10
    )
    options: str = Field(
        ..., 
        description="Multiple choice options",
        min_length=5
    )
    correct: str = Field(
        ..., 
        description="Correct answer identifier",
        min_length=1
    )
    annotated_formula: str = Field(
        ..., 
        description="Formula representation in structured format",
        min_length=1
    )
    category: str = Field(
        ..., 
        description="Problem category or domain",
        min_length=1
    )
    
    @validator('problem', 'rationale', 'options')
    def validate_text_fields(cls, v):
        """Validate text fields are not empty after stripping."""
        if not v.strip():
            raise ValueError("Text fields cannot be empty or whitespace only")
        return v.strip()
    
    @validator('correct')
    def validate_correct_answer(cls, v):
        """Validate correct answer format."""
        v = v.strip().lower()
        if not v:
            raise ValueError("Correct answer cannot be empty")
        return v
    
    @validator('category')
    def validate_category(cls, v):
        """Validate and normalize category."""
        return v.strip().lower()
    
    def get_searchable_text(self) -> str:
        """
        Get combined text for search indexing.
        
        Returns:
            Combined problem and rationale for searching
        """
        return f"{self.problem} {self.rationale}"
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for retrieval results."""
        return {
            "problem": self.problem,
            "rationale": self.rationale,
            "options": self.options,
            "correct": self.correct,
            "annotated_formula": self.annotated_formula,
            "category": self.category,
            "type": "application"
        }


class KnowledgeCorpus(BaseModel):
    """Collection of knowledge entries."""
    
    entries: List[KnowledgeEntry] = Field(
        ..., 
        description="List of knowledge entries",
        min_items=1
    )
    
    @validator('entries')
    def validate_unique_ids(cls, v):
        """Ensure all knowledge IDs are unique."""
        ids = [entry.knowledge_id for entry in v]
        if len(ids) != len(set(ids)):
            raise ValueError("Knowledge IDs must be unique")
        return v
    
    def get_by_id(self, knowledge_id: str) -> Optional[KnowledgeEntry]:
        """
        Get knowledge entry by ID.
        
        Args:
            knowledge_id: ID to search for
            
        Returns:
            Knowledge entry if found, None otherwise
        """
        for entry in self.entries:
            if entry.knowledge_id == knowledge_id.lower():
                return entry
        return None
    
    def get_by_category(self, category: str) -> List[KnowledgeEntry]:
        """
        Get all knowledge entries in a category.
        
        Args:
            category: Category to filter by
            
        Returns:
            List of entries in the category
        """
        return [
            entry for entry in self.entries 
            if entry.category and entry.category.lower() == category.lower()
        ]
    
    def to_dict_list(self) -> List[Dict[str, Any]]:
        """Convert all entries to dictionary format."""
        return [entry.to_dict() for entry in self.entries]
    
    def __len__(self) -> int:
        """Get number of entries."""
        return len(self.entries)


class ApplicationCorpus(BaseModel):
    """Collection of application entries."""
    
    entries: List[ApplicationEntry] = Field(
        ..., 
        description="List of application entries",
        min_items=1
    )
    
    def get_by_category(self, category: str) -> List[ApplicationEntry]:
        """
        Get all application entries in a category.
        
        Args:
            category: Category to filter by
            
        Returns:
            List of entries in the category
        """
        return [
            entry for entry in self.entries 
            if entry.category.lower() == category.lower()
        ]
    
    def get_categories(self) -> List[str]:
        """
        Get all unique categories in the corpus.
        
        Returns:
            List of unique categories
        """
        categories = {entry.category for entry in self.entries}
        return sorted(list(categories))
    
    def to_dict_list(self) -> List[Dict[str, Any]]:
        """Convert all entries to dictionary format."""
        return [entry.to_dict() for entry in self.entries]
    
    def __len__(self) -> int:
        """Get number of entries."""
        return len(self.entries)