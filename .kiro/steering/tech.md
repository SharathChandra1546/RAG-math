# Technology Stack & Build System

## Core Dependencies

### Python Environment
- **Python 3.8+** required
- **Package Management**: pip with requirements.txt

### Key Libraries
- **Pydantic 2.0+**: Data validation and settings management
- **PyYAML 6.0+**: Configuration file handling
- **NumPy & scikit-learn**: Mathematical operations and ML utilities

### Retrieval Stack
- **rank-bm25**: Okapi BM25 keyword-based retrieval
- **sentence-transformers**: Semantic embeddings (default: all-MiniLM-L6-v2)
- **torch**: PyTorch backend for transformers

### LLM Integration
- **OpenAI 1.0+**: Primary LLM provider with GPT models
- **transformers & accelerate**: HuggingFace integration (planned)

## Configuration System

### YAML-Based Configuration
- **Main config**: `config.yaml` in project root
- **Environment variables**: Supported with `${VAR_NAME}` syntax
- **Schema validation**: Pydantic models enforce structure

### Key Configuration Sections
```yaml
llm:          # LLM provider settings
retriever:    # Retrieval method configuration  
corpora:      # Data file paths
mode:         # Pipeline mode (rag/rag_plus)
logging:      # Logging configuration
```

## Common Commands

### Setup & Installation
```bash
# Install dependencies
pip install -r requirements.txt

# Set required environment variables
export OPENAI_API_KEY="your-api-key"
```

### Running the System
```bash
# Interactive mode
python main.py --interactive

# Single query
python main.py --query "Your question here"

# Batch processing
python main.py --batch queries.txt --output results.json

# Custom configuration
python main.py --config custom_config.yaml --interactive
```

### Testing & Validation
```bash
# Basic functionality test (no external dependencies)
python test_basic.py

# Minimal system test
python test_minimal.py

# Full system test (requires API key)
python test_system.py
```

### Development Commands
```bash
# Run demo notebook
jupyter notebook demo.ipynb

# Simple demo script
python demo_simple.py
```

## Architecture Patterns

### Modular Design
- **Base classes**: Abstract interfaces for extensibility
- **Factory pattern**: Dynamic component creation based on configuration
- **Plugin architecture**: Easy addition of new retrievers/LLMs

### Error Handling
- **Custom exceptions**: Structured error hierarchy in `utils/exceptions.py`
- **Retry logic**: Exponential backoff for API calls
- **Graceful degradation**: Fallback mechanisms for failures