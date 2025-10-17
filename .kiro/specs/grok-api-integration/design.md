# Design Document

## Overview

This design document outlines the implementation of Grok API integration into the RAGPlusSystem. The integration will follow the existing modular architecture, adding a new GrokLLM class that implements the BaseLLM interface. This ensures seamless interoperability with existing pipelines while maintaining code consistency and reliability.

## Architecture

### Component Integration

The Grok integration will fit into the existing architecture as follows:

```
rag_plus_system/
├── llms/
│   ├── base_llm.py          # Existing base class
│   ├── openai_llm.py        # Existing OpenAI implementation
│   └── grok_llm.py          # New Grok implementation
```

### Class Hierarchy

```python
BaseLLM (Abstract)
├── OpenAILLM (Existing)
└── GrokLLM (New)
```

The GrokLLM class will inherit from BaseLLM and implement all required abstract methods, ensuring compatibility with existing pipeline implementations.

## Components and Interfaces

### GrokLLM Class

**File:** `rag_plus_system/llms/grok_llm.py`

**Key Methods:**
- `__init__(config: Dict[str, Any])` - Initialize Grok client with configuration
- `generate(prompt: str, **kwargs) -> str` - Generate response using Grok API
- `validate_connection() -> bool` - Test Grok API connectivity
- `get_available_models() -> list` - Retrieve available Grok models
- `estimate_tokens(text: str) -> int` - Estimate token count for text
- `get_model_info() -> Dict[str, Any]` - Return model configuration info

### Configuration Schema Updates

**File:** `rag_plus_system/utils/config_schema.py`

The existing configuration schema will be extended to support Grok-specific parameters:

```python
class LLMConfig(BaseModel):
    type: str = Field(..., description="LLM provider type")
    model_name: str = Field(..., description="Model identifier")
    api_key: str = Field(..., description="API key")
    base_url: Optional[str] = Field(None, description="Custom API endpoint")
    # ... existing fields
```

### Factory Pattern Integration

**File:** `rag_plus_system/pipeline/base_pipeline.py`

The existing LLM factory logic will be extended to support Grok:

```python
def _create_llm(self, config: Dict[str, Any]) -> BaseLLM:
    llm_type = config.get("type", "openai")
    
    if llm_type == "openai":
        from ..llms.openai_llm import OpenAILLM
        return OpenAILLM(config)
    elif llm_type == "grok":
        from ..llms.grok_llm import GrokLLM
        return GrokLLM(config)
    else:
        raise ConfigurationError(f"Unsupported LLM type: {llm_type}")
```

## Data Models

### Grok API Request/Response Models

```python
@dataclass
class GrokRequest:
    model: str
    messages: List[Dict[str, str]]
    max_tokens: Optional[int] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    stream: bool = False

@dataclass
class GrokResponse:
    id: str
    choices: List[Dict[str, Any]]
    usage: Optional[Dict[str, int]] = None
    model: str
```

### Configuration Model Extensions

```python
class GrokConfig(BaseModel):
    type: Literal["grok"] = "grok"
    model_name: str = "grok-beta"
    api_key: str
    base_url: str = "https://api.x.ai/v1"
    max_tokens: int = 1000
    temperature: float = 0.1
    max_retries: int = 3
    retry_delay: float = 1.0
    organization: Optional[str] = None
```

## Error Handling

### Grok-Specific Error Types

The implementation will handle Grok-specific errors and map them to the existing exception hierarchy:

```python
# In grok_llm.py
def _handle_grok_error(self, error: Exception) -> LLMError:
    error_msg = str(error).lower()
    
    if "rate limit" in error_msg:
        return LLMError(f"Grok rate limit exceeded: {error}")
    elif "quota" in error_msg:
        return LLMError(f"Grok quota exceeded: {error}")
    elif "unauthorized" in error_msg:
        return LLMError(f"Invalid Grok API key: {error}")
    elif "model not found" in error_msg:
        return LLMError(f"Grok model not found: {self.model_name}")
    else:
        return LLMError(f"Grok API error: {error}")
```

### Retry Logic

The Grok implementation will use the inherited retry mechanism from BaseLLM with exponential backoff for handling transient failures.

## Testing Strategy

### Unit Tests

**File:** `tests/test_grok_llm.py`

- Test GrokLLM initialization with valid/invalid configurations
- Test generate method with various prompts and parameters
- Test error handling for different API error scenarios
- Test connection validation
- Mock Grok API responses for consistent testing

### Integration Tests

**File:** `tests/test_grok_integration.py`

- Test end-to-end pipeline execution with Grok LLM
- Test configuration loading with Grok settings
- Test CLI functionality with Grok configuration
- Test switching between OpenAI and Grok providers

### Configuration Tests

- Test environment variable substitution for `${GROK_API_KEY}`
- Test configuration validation with Grok-specific parameters
- Test default configuration generation

## Implementation Details

### HTTP Client Configuration

The Grok implementation will use the `requests` library with proper timeout and retry configuration:

```python
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

class GrokLLM(BaseLLM):
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        
        # Configure HTTP session with retries
        self.session = requests.Session()
        retry_strategy = Retry(
            total=3,
            backoff_factor=1,
            status_forcelist=[429, 500, 502, 503, 504]
        )
        adapter = HTTPAdapter(max_retries=retry_strategy)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)
```

### Authentication

```python
def _get_headers(self) -> Dict[str, str]:
    return {
        "Authorization": f"Bearer {self.api_key}",
        "Content-Type": "application/json",
        "User-Agent": "RAGPlusSystem/1.0.0"
    }
```

### Response Processing

```python
def _process_response(self, response: requests.Response) -> str:
    if response.status_code != 200:
        self._handle_http_error(response)
    
    data = response.json()
    
    if not data.get("choices"):
        raise LLMError("No response choices returned from Grok API")
    
    message = data["choices"][0].get("message", {})
    content = message.get("content", "")
    
    if not content:
        raise LLMError("Empty response from Grok API")
    
    return content.strip()
```

## Configuration Examples

### Default Grok Configuration

```yaml
# config_grok.yaml
llm:
  type: "grok"
  model_name: "grok-beta"
  api_key: "${GROK_API_KEY}"
  base_url: "https://api.x.ai/v1"
  max_tokens: 1000
  temperature: 0.1
  max_retries: 3
  retry_delay: 1.0

retriever:
  type: "semantic"
  model_name: "all-MiniLM-L6-v2"
  top_k_knowledge: 3
  top_k_application: 2

corpora:
  knowledge_path: "data/knowledge_corpus.json"
  application_path: "data/application_corpus.json"

mode: "rag_plus"
```

### Environment Variables

```bash
export GROK_API_KEY="your-grok-api-key"
```

## Performance Considerations

### Token Estimation

Grok token estimation will use a similar approach to OpenAI:

```python
def estimate_tokens(self, text: str) -> int:
    # Rough estimation for Grok models
    return len(text) // 4
```

### Caching Strategy

The implementation will leverage existing caching mechanisms in the pipeline for consistency.

### Rate Limiting

Built-in rate limiting will be handled through the retry mechanism and proper HTTP status code handling.

## Security Considerations

### API Key Management

- API keys stored in environment variables only
- No hardcoded credentials in configuration files
- Secure transmission over HTTPS only

### Input Validation

- Prompt length validation to prevent oversized requests
- Parameter validation for temperature, max_tokens, etc.
- Sanitization of user inputs before API calls

## Migration Path

### Backward Compatibility

The integration maintains full backward compatibility:
- Existing OpenAI configurations continue to work unchanged
- No breaking changes to existing APIs or CLI interfaces
- Default behavior remains unchanged

### Gradual Adoption

Users can adopt Grok integration incrementally:
1. Install any additional dependencies (if needed)
2. Set GROK_API_KEY environment variable
3. Create Grok-specific configuration file
4. Test with single queries before batch processing