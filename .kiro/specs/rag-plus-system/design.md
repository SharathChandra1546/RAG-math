# Design Document

## Overview

The RAGPlusSystem implements a modular Retrieval-Augmented Generation architecture with two distinct pipelines: RAG (knowledge-only) and RAG+ (knowledge + application examples). The system uses a plugin-based architecture where retrievers and LLMs can be swapped based on configuration, ensuring flexibility and extensibility.

The core design principle is strict context isolation - the LLM must only use retrieved data and is explicitly prohibited from using pre-trained knowledge through carefully crafted prompts.

## Architecture

### High-Level Architecture

```mermaid
graph TB
    A[User Query] --> B[Configuration Manager]
    B --> C{Pipeline Mode}
    C -->|RAG| D[RAG Pipeline]
    C -->|RAG+| E[RAG+ Pipeline]
    
    D --> F[Knowledge Retriever]
    E --> F
    E --> G[Application Retriever]
    
    F --> H[Knowledge Corpus]
    G --> I[Application Corpus]
    
    F --> J[Context Builder]
    G --> J
    J --> K[LLM Interface]
    K --> L[Response Generator]
    L --> M[Final Response]
    
    subgraph "Retriever Plugins"
        N[BM25 Retriever]
        O[Semantic Retriever]
        P[LLM Retriever]
    end
    
    subgraph "LLM Plugins"
        Q[OpenAI LLM]
        R[HuggingFace LLM]
        S[Local LLM]
    end
```

### Directory Structure

```
rag_plus_system/
├── main.py                    # Entry point and CLI interface
├── config.yaml               # System configuration
├── requirements.txt           # Python dependencies
├── README.md                  # Documentation
├── demo.ipynb                 # Usage examples
│
├── data/                      # Corpus storage
│   ├── knowledge_corpus.json  # Conceptual knowledge
│   └── application_corpus.json # Problem examples
│
├── retrievers/                # Retrieval implementations
│   ├── __init__.py
│   ├── base_retriever.py      # Abstract base class
│   ├── bm25_retriever.py      # BM25 implementation
│   ├── semantic_retriever.py  # Embedding-based retrieval
│   └── llm_retriever.py       # LLM-powered retrieval
│
├── llms/                      # LLM implementations
│   ├── __init__.py
│   ├── base_llm.py            # Abstract base class
│   ├── openai_llm.py          # OpenAI integration
│   ├── hf_llm.py              # HuggingFace integration
│   └── local_llm.py           # Local model support
│
├── pipeline/                  # Pipeline implementations
│   ├── __init__.py
│   ├── base_pipeline.py       # Common pipeline functionality
│   ├── rag_pipeline.py        # Knowledge-only pipeline
│   └── rag_plus_pipeline.py   # Knowledge + application pipeline
│
└── utils/                     # Utility functions
    ├── __init__.py
    ├── config_manager.py      # Configuration handling
    ├── preprocess.py          # Data preprocessing
    └── prompt_builder.py      # Prompt construction
```

## Components and Interfaces

### Base Retriever Interface

```python
from abc import ABC, abstractmethod
from typing import List, Dict, Any

class BaseRetriever(ABC):
    """Abstract base class for all retrievers."""
    
    @abstractmethod
    def fit(self, corpus: List[Dict[str, Any]]) -> None:
        """Prepare the retriever with corpus data."""
        pass
    
    @abstractmethod
    def retrieve(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Retrieve top_k most relevant documents."""
        pass
```

### Base LLM Interface

```python
from abc import ABC, abstractmethod
from typing import Optional

class BaseLLM(ABC):
    """Abstract base class for all LLM implementations."""
    
    @abstractmethod
    def generate(self, prompt: str, **kwargs) -> str:
        """Generate response from prompt."""
        pass
    
    @abstractmethod
    def validate_connection(self) -> bool:
        """Validate LLM connection and credentials."""
        pass
```

### Pipeline Architecture

Both pipelines inherit from a base pipeline class that provides common functionality:

```python
class BasePipeline(ABC):
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.knowledge_retriever = self._init_retriever()
        self.llm = self._init_llm()
    
    @abstractmethod
    def run(self, query: str) -> str:
        """Execute the pipeline for a given query."""
        pass
```

### Configuration Management

The system uses a centralized configuration approach with validation:

```yaml
# config.yaml structure
llm:
  type: "openai"              # openai, huggingface, local
  model_name: "gpt-4-turbo"
  api_key: "${OPENAI_API_KEY}" # Environment variable
  max_tokens: 1000
  temperature: 0.1

retriever:
  type: "semantic"            # bm25, semantic, llm
  model_name: "all-MiniLM-L6-v2"  # For semantic retriever
  top_k_knowledge: 3
  top_k_application: 2

corpora:
  knowledge_path: "data/knowledge_corpus.json"
  application_path: "data/application_corpus.json"

mode: "rag_plus"              # rag, rag_plus

logging:
  level: "INFO"
  file: "rag_system.log"
```

## Data Models

### Knowledge Corpus Schema

```python
from typing import Dict, Any
from pydantic import BaseModel, Field

class KnowledgeEntry(BaseModel):
    knowledge_id: str = Field(..., description="Unique identifier")
    title: str = Field(..., description="Concept title")
    content: str = Field(..., description="Detailed explanation")
    category: Optional[str] = Field(None, description="Knowledge category")
    
class KnowledgeCorpus(BaseModel):
    entries: List[KnowledgeEntry]
```

### Application Corpus Schema

```python
class ApplicationEntry(BaseModel):
    problem: str = Field(..., description="Problem statement")
    rationale: str = Field(..., description="Solution explanation")
    options: str = Field(..., description="Multiple choice options")
    correct: str = Field(..., description="Correct answer")
    annotated_formula: str = Field(..., description="Formula representation")
    category: str = Field(..., description="Problem category")
    
class ApplicationCorpus(BaseModel):
    entries: List[ApplicationEntry]
```

### Retrieval Results

```python
class RetrievalResult(BaseModel):
    content: str
    score: float
    metadata: Dict[str, Any]
    source_type: str  # "knowledge" or "application"
```

## Error Handling

### Exception Hierarchy

```python
class RAGSystemError(Exception):
    """Base exception for RAG system errors."""
    pass

class ConfigurationError(RAGSystemError):
    """Configuration-related errors."""
    pass

class CorpusError(RAGSystemError):
    """Corpus loading and processing errors."""
    pass

class RetrievalError(RAGSystemError):
    """Retrieval operation errors."""
    pass

class LLMError(RAGSystemError):
    """LLM communication errors."""
    pass
```

### Error Handling Strategy

1. **Graceful Degradation**: If one retriever fails, attempt fallback to BM25
2. **Retry Logic**: Implement exponential backoff for LLM API calls
3. **Validation**: Validate all inputs and configurations at startup
4. **Logging**: Comprehensive logging for debugging and monitoring
5. **User Feedback**: Clear error messages for end users

## Testing Strategy

### Unit Testing

- **Retriever Tests**: Mock corpus data, test ranking accuracy
- **LLM Tests**: Mock API responses, test prompt construction
- **Pipeline Tests**: End-to-end pipeline execution with mock components
- **Configuration Tests**: Validate configuration parsing and validation

### Integration Testing

- **Corpus Loading**: Test with real JSON files
- **Retriever Integration**: Test with actual embedding models
- **LLM Integration**: Test with real API endpoints (using test keys)
- **Pipeline Integration**: Full pipeline execution with real components

### Performance Testing

- **Retrieval Speed**: Benchmark different retriever types
- **Memory Usage**: Monitor memory consumption with large corpora
- **Concurrent Requests**: Test system under load
- **Response Quality**: Evaluate retrieval relevance and response accuracy

### Test Data Strategy

```python
# Test corpus examples
SAMPLE_KNOWLEDGE = [
    {
        "knowledge_id": "simple_interest",
        "title": "Simple Interest",
        "content": "Simple Interest = (Principal × Rate × Time) / 100"
    }
]

SAMPLE_APPLICATION = [
    {
        "problem": "Find simple interest on Rs 1000 for 2 years at 5%",
        "rationale": "SI = (1000 × 5 × 2) / 100 = Rs 100",
        "category": "simple_interest"
    }
]
```

## Implementation Details

### Prompt Construction Strategy

The system uses a structured prompt template that enforces strict context usage:

```python
PROMPT_TEMPLATE = """
You are a reasoning assistant. You are strictly prohibited from using your own knowledge or external data. You must use ONLY the information given below.

--- KNOWLEDGE CONTEXT ---
{knowledge_context}

--- APPLICATION CONTEXT ---
{application_context}

--- USER QUERY ---
{user_query}

Instructions:
1. Use ONLY the provided context above
2. If the context is insufficient, state this clearly
3. Provide step-by-step reasoning
4. Reference specific context entries in your response
5. Do not add information not present in the context

Answer:
"""
```

### Retrieval Strategy for RAG+ Mode

1. **Primary Retrieval**: Get top_k knowledge entries for the query
2. **Secondary Retrieval**: Use knowledge titles/categories to find related applications
3. **Relevance Filtering**: Ensure application examples are contextually relevant
4. **Context Merging**: Combine both contexts in structured format

### Performance Optimizations

1. **Lazy Loading**: Load retrievers and models only when needed
2. **Caching**: Cache embeddings and retrieval results
3. **Batch Processing**: Support batch query processing
4. **Memory Management**: Efficient handling of large corpora

### Security Considerations

1. **API Key Management**: Secure handling of LLM API keys
2. **Input Validation**: Sanitize all user inputs
3. **Rate Limiting**: Implement rate limiting for API calls
4. **Data Privacy**: Ensure corpus data is handled securely