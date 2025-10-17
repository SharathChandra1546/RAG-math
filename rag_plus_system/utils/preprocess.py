"""Preprocessing utilities for corpus loading and text processing."""

import json
import re
from typing import List, Dict, Any, Union
from pathlib import Path
import logging

from .exceptions import CorpusError
from .data_models import KnowledgeCorpus, ApplicationCorpus, KnowledgeEntry, ApplicationEntry

logger = logging.getLogger(__name__)


def load_corpus(file_path: str, corpus_type: str) -> Union[KnowledgeCorpus, ApplicationCorpus]:
    """
    Load corpus from JSON file and validate structure.
    
    Args:
        file_path: Path to the JSON corpus file
        corpus_type: Type of corpus ('knowledge' or 'application')
        
    Returns:
        Loaded and validated corpus object
        
    Raises:
        CorpusError: If file loading or validation fails
    """
    try:
        path = Path(file_path)
        if not path.exists():
            raise CorpusError(f"Corpus file not found: {file_path}")
        
        if not path.suffix.lower() == '.json':
            raise CorpusError(f"Corpus file must be JSON: {file_path}")
        
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if not isinstance(data, list):
            raise CorpusError(f"Corpus file must contain a JSON array: {file_path}")
        
        if not data:
            raise CorpusError(f"Corpus file is empty: {file_path}")
        
        # Validate and create corpus based on type
        if corpus_type == 'knowledge':
            entries = []
            for i, item in enumerate(data):
                try:
                    entry = KnowledgeEntry(**item)
                    entries.append(entry)
                except Exception as e:
                    raise CorpusError(f"Invalid knowledge entry at index {i}: {e}")
            
            corpus = KnowledgeCorpus(entries=entries)
            logger.info(f"Loaded {len(entries)} knowledge entries from {file_path}")
            return corpus
            
        elif corpus_type == 'application':
            entries = []
            for i, item in enumerate(data):
                try:
                    entry = ApplicationEntry(**item)
                    entries.append(entry)
                except Exception as e:
                    raise CorpusError(f"Invalid application entry at index {i}: {e}")
            
            corpus = ApplicationCorpus(entries=entries)
            logger.info(f"Loaded {len(entries)} application entries from {file_path}")
            return corpus
            
        else:
            raise CorpusError(f"Invalid corpus type: {corpus_type}. Must be 'knowledge' or 'application'")
            
    except json.JSONDecodeError as e:
        raise CorpusError(f"Invalid JSON in corpus file {file_path}: {e}")
    except Exception as e:
        if isinstance(e, CorpusError):
            raise
        raise CorpusError(f"Failed to load corpus from {file_path}: {e}")


def preprocess_text(text: str, lowercase: bool = True, remove_extra_spaces: bool = True) -> str:
    """
    Preprocess text for better retrieval performance.
    
    Args:
        text: Input text to preprocess
        lowercase: Whether to convert to lowercase
        remove_extra_spaces: Whether to normalize whitespace
        
    Returns:
        Preprocessed text
    """
    if not text:
        return ""
    
    processed = text
    
    # Remove extra whitespace and normalize
    if remove_extra_spaces:
        processed = re.sub(r'\s+', ' ', processed.strip())
    
    # Convert to lowercase
    if lowercase:
        processed = processed.lower()
    
    return processed


def normalize_query(query: str) -> str:
    """
    Normalize user query for consistent processing.
    
    Args:
        query: User input query
        
    Returns:
        Normalized query string
    """
    if not query:
        return ""
    
    # Basic normalization
    normalized = query.strip()
    
    # Remove extra whitespace
    normalized = re.sub(r'\s+', ' ', normalized)
    
    # Remove leading/trailing punctuation that might interfere with search
    normalized = re.sub(r'^[^\w\s]+|[^\w\s]+$', '', normalized)
    
    return normalized


def extract_keywords(text: str, min_length: int = 3) -> List[str]:
    """
    Extract keywords from text for enhanced retrieval.
    
    Args:
        text: Input text
        min_length: Minimum keyword length
        
    Returns:
        List of extracted keywords
    """
    if not text:
        return []
    
    # Simple keyword extraction - split on non-alphanumeric and filter
    words = re.findall(r'\b\w+\b', text.lower())
    
    # Filter by length and remove common stop words
    stop_words = {
        'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 
        'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'have', 
        'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should'
    }
    
    keywords = [
        word for word in words 
        if len(word) >= min_length and word not in stop_words
    ]
    
    # Remove duplicates while preserving order
    seen = set()
    unique_keywords = []
    for keyword in keywords:
        if keyword not in seen:
            seen.add(keyword)
            unique_keywords.append(keyword)
    
    return unique_keywords


def validate_corpus_structure(data: List[Dict[str, Any]], corpus_type: str) -> List[str]:
    """
    Validate corpus structure and return list of validation errors.
    
    Args:
        data: Raw corpus data
        corpus_type: Type of corpus ('knowledge' or 'application')
        
    Returns:
        List of validation error messages (empty if valid)
    """
    errors = []
    
    if not isinstance(data, list):
        errors.append("Corpus must be a JSON array")
        return errors
    
    if not data:
        errors.append("Corpus cannot be empty")
        return errors
    
    if corpus_type == 'knowledge':
        required_fields = ['knowledge_id', 'title', 'content']
        for i, item in enumerate(data):
            if not isinstance(item, dict):
                errors.append(f"Entry {i}: must be a JSON object")
                continue
            
            for field in required_fields:
                if field not in item:
                    errors.append(f"Entry {i}: missing required field '{field}'")
                elif not item[field] or not str(item[field]).strip():
                    errors.append(f"Entry {i}: field '{field}' cannot be empty")
    
    elif corpus_type == 'application':
        required_fields = ['problem', 'rationale', 'options', 'correct', 'annotated_formula', 'category']
        for i, item in enumerate(data):
            if not isinstance(item, dict):
                errors.append(f"Entry {i}: must be a JSON object")
                continue
            
            for field in required_fields:
                if field not in item:
                    errors.append(f"Entry {i}: missing required field '{field}'")
                elif not item[field] or not str(item[field]).strip():
                    errors.append(f"Entry {i}: field '{field}' cannot be empty")
    
    else:
        errors.append(f"Invalid corpus type: {corpus_type}")
    
    return errors


def create_sample_knowledge_corpus() -> List[Dict[str, Any]]:
    """Create sample knowledge corpus for testing and examples."""
    return [
        {
            "knowledge_id": "simple_interest",
            "title": "Simple Interest",
            "content": "Simple Interest is calculated using the formula: SI = (Principal × Rate × Time) / 100. It is the interest calculated on the principal amount only.",
            "category": "finance"
        },
        {
            "knowledge_id": "compound_interest", 
            "title": "Compound Interest",
            "content": "Compound Interest is calculated using the formula: CI = P(1 + r/100)^t - P, where P is principal, r is rate, and t is time.",
            "category": "finance"
        },
        {
            "knowledge_id": "bankers_gain",
            "title": "Banker's Gain",
            "content": "Banker's Gain is the difference between Simple Interest and True Discount. Formula: BG = SI - TD = (SI × TD) / Amount",
            "category": "banking"
        }
    ]


def create_sample_application_corpus() -> List[Dict[str, Any]]:
    """Create sample application corpus for testing and examples."""
    return [
        {
            "problem": "Find the simple interest on Rs 1000 for 2 years at 5% per annum",
            "rationale": "Using SI = (P × R × T) / 100 = (1000 × 5 × 2) / 100 = Rs 100",
            "options": "a) Rs 100, b) Rs 150, c) Rs 200, d) Rs 250",
            "correct": "a",
            "annotated_formula": "divide(multiply(multiply(1000, 5), 2), 100)",
            "category": "simple_interest"
        },
        {
            "problem": "The banker's gain of a certain sum due 3 years hence at 10% per annum is Rs 36. What is the present worth?",
            "rationale": "Given: t=3 years, r=10%, BG=36. Using BG formula and relationships, Present Worth = Rs 400",
            "options": "a) Rs 400, b) Rs 300, c) Rs 500, d) Rs 350", 
            "correct": "a",
            "annotated_formula": "divide(multiply(const_100, bankers_gain), multiply(rate, time))",
            "category": "bankers_gain"
        }
    ]