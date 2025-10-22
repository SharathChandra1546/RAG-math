# Grok API Integration Design Document

## Overview

This design document outlines the integration of xAI's Grok API as an additional LLM provider in the RAGPlusSystem. The implementation follows the existing modular architecture pattern, creating a new `GrokLLM` class that implements the `BaseLLM` interface alongside the existing `OpenAILLM` implementation.

## Architecture

### Component Integration

The Grok API integration fits into the existing architecture as follows:

```
rag_plus_system/
├── llms/
│   ├── base_llm.py          # Existing abstract interface
│   ├── openai_llm.py        # Existing OpenAI implementation
│   └── grok_llm.py          # NEW: Grok API implementation
├── utils/
│   ├── config_manager.py    # UPDATED: Add Grok config validation
│   └── config_schema.py     # UPDATED: Add Grok schema definitions
└── pipeline/
    ├── base_pipeline.py     # Existing (no changes needed)
    ├── rag_pipeline.py      # Existing (no changes needed)
    └── rag_plus_pipeline.py # Existing (no changes needed)
```

### LLM Factory Pattern

The existing configuration-driven LLM instantiation will be extended to support Grok:

```python
def create_llm(config: Dict[str, Any]) -> BaseLLM:
    llm_type = config.get("type", "openai")
    
    if llm_type == "openai":
        return OpenAILLM(config)
    elif llm_type == "grok":
        return GrokLLM(config)  # NEW
    else:
        raise ConfigurationError(f"Unsupported LLM type: {llm_type}")
```

## Components and Interfaces

### GrokLLM Class

The `GrokLLM` class will implement the `BaseLLM` interface with the following structure:

```python
class GrokLLM(BaseLLM):
    """xAI Grok API implementation for the RAGPlusSystem."""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize Grok client with API key and configuration."""
        
    def generate(self, prompt: str, **kwargs) -> str:
        """Generate response using Grok API."""
        
    def validate_connection(self) -> bool:
        """Test Grok API connectivity."""
        
    def get_model_info(self) -> Dict[str, Any]:
        """Return Grok-specific model information."""
```

### API Client Integration

Based on xAI's API documentation, the Grok API follows OpenAI-compatible endpoints:

- **Base URL**: `https://api.x.ai/v1`
- **Authentication**: Bearer token via `XAI_API_KEY`
- **Endpoint**: `/chat/completions`
- **Models**: `grok-beta`, `grok-vision-beta`

### HTTP Client Implementation

The implementation will use the `requests` library for HTTP calls with proper error handling:

```python
import requests
from typing import Dict, Any

class GrokLLM(BaseLLM):
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.api_key = config.get("api_key")
        self.base_url = config.get("base_url", "https://api.x.ai/v1")
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
```

## Data Models

### Configuration Schema Updates

The configuration schema will be extended to support Grok-specific parameters:

```python
class GrokLLMConfig(BaseModel):
    type: Literal["grok"]
    model_name: str = "grok-beta"
    api_key: str
    base_url: str = "https://api.x.ai/v1"
    max_tokens: int = 1000
    temperature: float = 0.1
    max_retries: int = 3
    retry_delay: float = 1.0
```

### Request/Response Models

```python
class GrokChatRequest(BaseModel):
    model: str
    messages: List[Dict[str, str]]
    max_tokens: int
    temperature: float
    stream: bool = False

class GrokChatResponse(BaseModel):
    id: str
    object: str
    created: int
    model: str
    choices: List[Dict[str, Any]]
    usage: Dict[str, int]
```

## Error Handling

### Grok-Specific Error Mapping

The implementation will map Grok API errors to the existing `LLMError` hierarchy:

```python
def _handle_grok_error(self, response: requests.Response) -> None:
    """Map Grok API errors to LLMError exceptions."""
    if response.status_code == 401:
        raise LLMError("Invalid Grok API key")
    elif response.status_code == 429:
        raise LLMError("Grok API rate limit exceeded")
    elif response.status_code == 402:
        raise LLMError("Grok API quota exceeded")
    elif response.status_code == 404:
        raise LLMError(f"Grok model not found: {self.model_name}")
    else:
        raise LLMError(f"Grok API error: {response.text}")
```

### Retry Logic

The implementation will inherit the retry logic from `BaseLLM.generate_with_retry()` and implement specific handling for rate limits and temporary failures.

## Testing Strategy

### Unit Tests

```python
class TestGrokLLM:
    def test_initialization_with_valid_config(self):
        """Test GrokLLM initialization with valid configuration."""
        
    def test_initialization_missing_api_key(self):
        """Test error handling when API key is missing."""
        
    def test_generate_success(self):
        """Test successful response generation."""
        
    def test_generate_with_retry(self):
        """Test retry logic on API failures."""
        
    def test_validate_connection(self):
        """Test connection validation."""
```

### Integration Tests

```python
class TestGrokIntegration:
    def test_pipeline_with_grok_llm(self):
        """Test full pipeline execution with Grok LLM."""
        
    def test_config_switching_openai_to_grok(self):
        """Test switching from OpenAI to Grok via configuration."""
```

### Mock Testing Strategy

For tests that don't require actual API calls, we'll use `responses` library to mock HTTP requests:

```python
import responses

@responses.activate
def test_grok_api_call():
    responses.add(
        responses.POST,
        "https://api.x.ai/v1/chat/completions",
        json={"choices": [{"message": {"content": "Test response"}}]},
        status=200
    )
```

## Configuration Examples

### Basic Grok Configuration

```yaml
llm:
  type: "grok"
  model_name: "grok-beta"
  api_key: "${XAI_API_KEY}"
  max_tokens: 1000
  temperature: 0.1
  max_retries: 3
  retry_delay: 1.0
```

### Advanced Grok Configuration

```yaml
llm:
  type: "grok"
  model_name: "grok-vision-beta"
  api_key: "${XAI_API_KEY}"
  base_url: "https://api.x.ai/v1"
  max_tokens: 2000
  temperature: 0.2
  max_retries: 5
  retry_delay: 2.0
```

## Implementation Considerations

### Dependencies

The Grok implementation will require adding `requests` to the requirements.txt:

```
requests>=2.28.0
```

### Backward Compatibility

The implementation maintains full backward compatibility:
- Existing OpenAI configurations continue to work unchanged
- Default configuration remains `llm.type: "openai"`
- No breaking changes to existing interfaces

### Performance Considerations

- **Connection Pooling**: Use `requests.Session()` for connection reuse
- **Timeout Handling**: Implement appropriate timeouts for API calls
- **Rate Limiting**: Respect Grok API rate limits with exponential backoff

### Security Considerations

- **API Key Storage**: Support environment variable substitution
- **Request Logging**: Avoid logging sensitive API keys or request content
- **Error Messages**: Sanitize error messages to avoid exposing sensitive information

## Future Enhancements

### Streaming Support

Future versions could add streaming response support:

```python
def generate_stream(self, prompt: str, **kwargs) -> Iterator[str]:
    """Generate streaming response from Grok API."""
```

### Model Management

Add support for listing available Grok models:

```python
def get_available_models(self) -> List[str]:
    """Get list of available Grok models."""
```

### Advanced Features

- **Function Calling**: If Grok API supports function calling
- **Vision Models**: Support for image inputs with grok-vision-beta
- **Custom Parameters**: Additional Grok-specific generation parameters

## Migration Path

### For Existing Users

1. **No Action Required**: Existing OpenAI configurations continue working
2. **Optional Migration**: Users can switch by changing `llm.type` to `"grok"`
3. **Environment Setup**: Add `XAI_API_KEY` environment variable

### Configuration Migration

```bash
# Old configuration (continues to work)
export OPENAI_API_KEY="sk-..."

# New configuration for Grok
export XAI_API_KEY="xai-..."
```

## Success Metrics

### Functional Requirements

- ✅ GrokLLM class implements all BaseLLM methods
- ✅ Configuration system supports Grok parameters
- ✅ Error handling maps Grok errors appropriately
- ✅ Connection validation works correctly

### Quality Requirements

- ✅ Unit test coverage > 90%
- ✅ Integration tests pass with real API
- ✅ Documentation updated with Grok examples
- ✅ Backward compatibility maintained

### Performance Requirements

- ✅ Response time comparable to OpenAI implementation
- ✅ Retry logic handles rate limits effectively
- ✅ Memory usage remains within acceptable bounds