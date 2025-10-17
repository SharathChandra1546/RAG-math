# Project Structure & Organization

## Root Level Files

### Entry Points
- **`main.py`**: Primary CLI application with argument parsing and execution modes
- **`demo_simple.py`**: Minimal demo script showcasing core functionality
- **`demo.ipynb`**: Interactive Jupyter notebook with examples

### Configuration & Documentation
- **`config.yaml`**: Default system configuration (YAML format)
- **`requirements.txt`**: Python dependencies specification
- **`README.md`**: Comprehensive documentation and usage guide
- **`IMPLEMENTATION_SUMMARY.md`**: Project completion status and technical overview

### Testing
- **`test_basic.py`**: Core functionality tests (no external dependencies)
- **`test_minimal.py`**: Minimal system validation
- **`test_system.py`**: Full integration tests (requires API keys)

## Package Structure: `rag_plus_system/`

### Core Modules
```
rag_plus_system/
├── __init__.py              # Package initialization and factory functions
├── retrievers/              # Retrieval implementations
│   ├── base_retriever.py    # Abstract retriever interface
│   ├── bm25_retriever.py    # Keyword-based BM25 retrieval
│   └── semantic_retriever.py # Dense vector semantic retrieval
├── llms/                    # LLM provider implementations
│   ├── base_llm.py          # Abstract LLM interface
│   └── openai_llm.py        # OpenAI GPT integration
├── pipeline/                # Pipeline orchestration
│   ├── base_pipeline.py     # Abstract pipeline interface
│   ├── rag_pipeline.py      # Knowledge-only pipeline
│   └── rag_plus_pipeline.py # Knowledge + application pipeline
└── utils/                   # Shared utilities
    ├── config_manager.py    # Configuration loading and validation
    ├── data_models.py       # Pydantic data models
    ├── preprocess.py        # Text processing and corpus loading
    ├── prompt_builder.py    # Structured prompt construction
    └── exceptions.py        # Custom exception hierarchy
```

## Data Organization: `data/`

### Corpus Files (JSON format)
- **`knowledge_corpus.json`**: Conceptual knowledge entries (definitions, formulas)
- **`application_corpus.json`**: Practical examples (worked problems, solutions)

### Data Model Structure
```python
# Knowledge Entry
{
    "knowledge_id": "unique_identifier",
    "title": "Human-readable title", 
    "content": "Main content text",
    "category": "classification_tag"
}

# Application Entry  
{
    "problem": "Problem statement",
    "rationale": "Step-by-step solution",
    "options": "Multiple choice options",
    "correct": "Correct answer identifier",
    "annotated_formula": "Structured formula representation",
    "category": "problem_type"
}
```

## Architecture Patterns

### Inheritance Hierarchy
- **Base Classes**: Abstract interfaces in each module (retrievers, llms, pipeline)
- **Concrete Implementations**: Specific provider implementations
- **Factory Pattern**: Dynamic instantiation based on configuration

### Configuration-Driven Design
- **Component Selection**: Runtime selection of retrievers and LLMs via config
- **Parameter Injection**: Configuration values passed to component constructors
- **Environment Integration**: Support for environment variable substitution

### Error Handling Strategy
- **Custom Exceptions**: Domain-specific error types in `utils/exceptions.py`
- **Graceful Degradation**: Fallback mechanisms for component failures
- **Comprehensive Logging**: Structured logging throughout the system

## Naming Conventions

### Files & Modules
- **Snake case**: `file_name.py`, `module_name/`
- **Descriptive names**: Clear indication of purpose and functionality
- **Base classes**: Prefixed with `base_` for abstract interfaces

### Classes & Functions
- **PascalCase**: Class names (`RAGPipeline`, `SemanticRetriever`)
- **Snake case**: Function and variable names (`load_corpus`, `build_prompt`)
- **Private methods**: Single underscore prefix (`_validate_config`)

### Configuration Keys
- **Lowercase sections**: `llm`, `retriever`, `corpora`
- **Snake case parameters**: `model_name`, `top_k_knowledge`, `api_key`
- **Hierarchical structure**: Nested dictionaries for logical grouping

## Extension Points

### Adding New Components
1. **Retrievers**: Inherit from `BaseRetriever`, implement required methods
2. **LLMs**: Inherit from `BaseLLM`, implement generation interface  
3. **Pipelines**: Inherit from `BasePipeline`, define retrieval + generation flow

### Configuration Extensions
- **New sections**: Add to default config and validation schema
- **Environment variables**: Use `${VAR_NAME}` syntax in YAML
- **Custom configs**: Override defaults with `--config` CLI parameter