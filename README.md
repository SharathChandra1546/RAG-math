# RAGPlusSystem

A modular Retrieval-Augmented Generation system that implements two independent but related pipelines for enhanced question answering with strict context control.

## Overview

RAGPlusSystem provides two distinct modes:

- **RAG Mode**: Retrieves only knowledge corpus entries relevant to the query
- **RAG+ Mode**: Retrieves knowledge corpus + related application corpus entries

The system enforces strict context usage, instructing the LLM to use only retrieved data and not rely on pre-trained knowledge.

## Features

- 🔄 **Dual Pipeline Architecture**: RAG and RAG+ modes for different use cases
- 🔌 **Pluggable Components**: Modular retrievers (BM25, Semantic, LLM-based)
- 🎯 **Strict Context Control**: Explicit instructions to prevent hallucination
- 📊 **Multiple Retriever Types**: BM25, Semantic embeddings, and LLM-based retrieval
- 🤖 **Grok API Integration**: Powered by xAI's Grok models (grok-beta, grok-vision-beta)
- ⚙️ **Flexible Configuration**: YAML-based configuration with environment variable support
- 📝 **Comprehensive Logging**: Detailed logging and error handling
- 🔍 **Interactive & Batch Modes**: CLI support for single queries, interactive sessions, and batch processing

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd rag_plus_system
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Set up your environment variables:
```bash
# Quick setup
python setup_env.py

# Or manually
cp .env.example .env
# Edit .env file and add your XAI_API_KEY
```

## Quick Start

### Web Interface (Recommended)

1. **Launch Streamlit App**:
```bash
python run_app.py
# or
streamlit run streamlit_app.py
```

2. **Open your browser** to `http://localhost:8501`

3. **Enter your Grok API key** in the sidebar

4. **Start asking questions!**

### Command Line Interface

1. **Interactive Mode**:
```bash
python main.py --interactive
```

2. **Single Query**:
```bash
python main.py --query "What is simple interest?"
```

3. **RAG+ Mode with Details**:
```bash
python main.py --query "Find the banker's gain on Rs 400 for 3 years at 10%" --mode rag_plus --detailed
```

### Configuration

The system uses `config.yaml` for configuration. Here's the default structure:

```yaml
llm:
  type: "grok"
  model_name: "grok-beta"  # or "grok-vision-beta"
  api_key: "${XAI_API_KEY}"
  base_url: "https://api.x.ai/v1"
  max_tokens: 1000
  temperature: 0.1

retriever:
  type: "semantic"  # bm25, semantic, llm
  model_name: "all-MiniLM-L6-v2"
  top_k_knowledge: 3
  top_k_application: 2

corpora:
  knowledge_path: "data/knowledge_corpus.json"
  application_path: "data/application_corpus.json"

mode: "rag_plus"  # rag, rag_plus
```

## Architecture

### Directory Structure

```
rag_plus_system/
├── main.py                    # Entry point and CLI
├── config.yaml               # Configuration file
├── requirements.txt          # Dependencies
│
├── data/                     # Corpus files
│   ├── knowledge_corpus.json
│   └── application_corpus.json
│
├── rag_plus_system/          # Main package
│   ├── retrievers/           # Retrieval implementations
│   │   ├── base_retriever.py
│   │   ├── bm25_retriever.py
│   │   └── semantic_retriever.py
│   │
│   ├── llms/                 # LLM implementations
│   │   ├── base_llm.py
│   │   └── openai_llm.py
│   │
│   ├── pipeline/             # Pipeline implementations
│   │   ├── base_pipeline.py
│   │   ├── rag_pipeline.py
│   │   └── rag_plus_pipeline.py
│   │
│   └── utils/                # Utilities
│       ├── config_manager.py
│       ├── data_models.py
│       ├── preprocess.py
│       └── prompt_builder.py
```

### Component Overview

#### Retrievers
- **BM25Retriever**: Traditional keyword-based retrieval using Okapi BM25
- **SemanticRetriever**: Dense vector retrieval using sentence transformers
- **LLMRetriever**: LLM-powered retrieval (planned)

#### LLM Providers
- **OpenAILLM**: Integration with OpenAI GPT models
- **HuggingFaceLLM**: HuggingFace transformers integration (planned)
- **LocalLLM**: Local model support (planned)

#### Pipelines
- **RAGPipeline**: Knowledge-only retrieval and generation
- **RAGPlusPipeline**: Combined knowledge + application retrieval

## Usage Examples

### Python API

```python
from rag_plus_system.pipeline.rag_plus_pipeline import RAGPlusPipeline

# Initialize pipeline
pipeline = RAGPlusPipeline()
pipeline.initialize()

# Run query
response = pipeline.run("What is the formula for compound interest?")
print(response)

# Get detailed results
details = pipeline.run_with_details("Calculate simple interest on Rs 1000")
print(f"Knowledge entries used: {len(details['knowledge_results'])}")
print(f"Application examples: {len(details['application_results'])}")
```

### Command Line Interface

```bash
# Interactive mode
python main.py --interactive

# Single query with custom config
python main.py --config custom_config.yaml --query "Your question here"

# Batch processing
python main.py --batch queries.txt --output results.json

# RAG mode only
python main.py --mode rag --query "What is present worth?"

# Detailed output
python main.py --query "Banking question" --detailed
```

### Batch Processing

Create a `queries.txt` file:
```
What is simple interest?
How to calculate compound interest?
What is banker's gain?
```

Run batch processing:
```bash
python main.py --batch queries.txt --output results.json
```

## Data Format

### Knowledge Corpus

```json
[
  {
    "knowledge_id": "simple_interest",
    "title": "Simple Interest",
    "content": "Simple Interest is calculated using the formula: SI = (Principal × Rate × Time) / 100",
    "category": "finance"
  }
]
```

### Application Corpus

```json
[
  {
    "problem": "Find the simple interest on Rs 1000 for 2 years at 5% per annum",
    "rationale": "Using SI = (P × R × T) / 100 = (1000 × 5 × 2) / 100 = Rs 100",
    "options": "a) Rs 100, b) Rs 150, c) Rs 200, d) Rs 250",
    "correct": "a",
    "annotated_formula": "divide(multiply(multiply(1000, 5), 2), 100)",
    "category": "simple_interest"
  }
]
```

## Configuration Options

### LLM Configuration

```yaml
llm:
  type: "openai"              # Provider type
  model_name: "gpt-4-turbo"   # Model identifier
  api_key: "${OPENAI_API_KEY}" # API key (supports env vars)
  max_tokens: 1000            # Maximum response tokens
  temperature: 0.1            # Sampling temperature
  max_retries: 3              # Retry attempts
  retry_delay: 1.0            # Initial retry delay
```

### Retriever Configuration

```yaml
retriever:
  type: "semantic"            # bm25, semantic, llm
  model_name: "all-MiniLM-L6-v2"  # Model for semantic retriever
  top_k_knowledge: 3          # Knowledge entries to retrieve
  top_k_application: 2        # Application entries to retrieve
  cache_embeddings: true      # Cache embeddings for performance
```

### Logging Configuration

```yaml
logging:
  level: "INFO"               # DEBUG, INFO, WARNING, ERROR
  file: "rag_system.log"      # Optional log file
  format: "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
```

## Advanced Usage

### Custom Configuration

Create a custom configuration file:

```yaml
# custom_config.yaml
llm:
  type: "openai"
  model_name: "gpt-3.5-turbo"
  temperature: 0.0

retriever:
  type: "bm25"
  top_k_knowledge: 5
  top_k_application: 3

mode: "rag"
```

Use it:
```bash
python main.py --config custom_config.yaml --interactive
```

### Environment Variables

The system supports environment variable substitution in configuration:

```yaml
llm:
  api_key: "${OPENAI_API_KEY}"
  organization: "${OPENAI_ORG:default_org}"  # With default value
```

### Programmatic Usage

```python
from rag_plus_system.utils.config_manager import ConfigManager
from rag_plus_system.pipeline.rag_pipeline import RAGPipeline

# Load custom configuration
config_manager = ConfigManager("custom_config.yaml")
config = config_manager.load_config()

# Create pipeline with custom config
pipeline = RAGPipeline(config)
pipeline.initialize()

# Process queries
response = pipeline.run("Your question here")
```

## Performance Considerations

### Embedding Caching

The semantic retriever automatically caches embeddings to improve performance:

```python
# Embeddings are cached in .cache/embeddings/
# Clear cache if you update the corpus:
import shutil
shutil.rmtree('.cache/embeddings', ignore_errors=True)
```

### Memory Usage

- **BM25 Retriever**: Low memory usage, fast initialization
- **Semantic Retriever**: Higher memory usage due to embeddings, slower initialization but faster retrieval

### API Rate Limits

Configure retry settings for API providers:

```yaml
llm:
  max_retries: 5
  retry_delay: 2.0  # Exponential backoff starting at 2 seconds
```

## Troubleshooting

### Common Issues

1. **Missing API Key**:
   ```
   Error: OpenAI API key is required
   ```
   Solution: Set the `OPENAI_API_KEY` environment variable

2. **Corpus File Not Found**:
   ```
   Error: Corpus file not found: data/knowledge_corpus.json
   ```
   Solution: Ensure corpus files exist in the specified paths

3. **Model Download Issues**:
   ```
   Error: Failed to load sentence transformer model
   ```
   Solution: Check internet connection and model name in configuration

4. **Memory Issues with Large Corpora**:
   Solution: Use BM25 retriever for large datasets or increase system memory

### Debug Mode

Enable debug logging for detailed information:

```bash
python main.py --log-level DEBUG --query "Your question"
```

### Validation

Validate your setup:

```python
from rag_plus_system.pipeline.rag_plus_pipeline import RAGPlusPipeline

pipeline = RAGPlusPipeline()
pipeline.initialize()

# Check pipeline info
info = pipeline.get_pipeline_info()
print(info)

# Run a simple query
response = pipeline.run("What is addition?")
print(response)
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Ensure your changes work properly
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Built with [sentence-transformers](https://www.sbert.net/) for semantic retrieval
- Uses [rank-bm25](https://github.com/dorianbrown/rank_bm25) for BM25 implementation
- Powered by [OpenAI GPT models](https://openai.com/) for generation
- Configuration management with [PyYAML](https://pyyaml.org/)
- Data validation with [Pydantic](https://pydantic-docs.helpmanual.io/)