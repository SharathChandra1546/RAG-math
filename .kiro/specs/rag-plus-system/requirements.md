# Requirements Document

## Introduction

The RAGPlusSystem is a modular Retrieval-Augmented Generation system that implements two independent but related pipelines for processing queries against different knowledge corpora. The system provides both RAG mode (knowledge corpus only) and RAG+ mode (knowledge + application corpus) to deliver contextually relevant responses while strictly limiting the LLM to use only retrieved data, not pre-trained knowledge.

## Requirements

### Requirement 1

**User Story:** As a user, I want to input a query and select between RAG and RAG+ modes, so that I can get responses based on different levels of context retrieval.

#### Acceptance Criteria

1. WHEN a user inputs a query THEN the system SHALL accept the query as a string input
2. WHEN a user selects RAG mode THEN the system SHALL retrieve only from the knowledge corpus
3. WHEN a user selects RAG+ mode THEN the system SHALL retrieve from both knowledge and application corpora
4. WHEN the system processes a query THEN it SHALL return a structured response based on the selected mode

### Requirement 2

**User Story:** As a system administrator, I want to configure different retriever types and LLM providers, so that I can customize the system behavior based on requirements.

#### Acceptance Criteria

1. WHEN the system starts THEN it SHALL load configuration from a YAML file
2. WHEN configuring retrievers THEN the system SHALL support BM25, semantic, and LLM-based retrieval types
3. WHEN configuring LLMs THEN the system SHALL support OpenAI, HuggingFace, and local LLM providers
4. IF configuration is invalid THEN the system SHALL raise appropriate error messages
5. WHEN configuration changes THEN the system SHALL reinitialize components without restart

### Requirement 3

**User Story:** As a developer, I want a modular architecture with pluggable components, so that I can easily extend or replace retrievers and LLMs.

#### Acceptance Criteria

1. WHEN implementing retrievers THEN each SHALL inherit from a BaseRetriever interface
2. WHEN implementing LLMs THEN each SHALL implement a common generate method
3. WHEN adding new retrievers THEN they SHALL support fit and retrieve methods
4. WHEN adding new LLMs THEN they SHALL integrate without modifying existing pipeline code
5. WHEN the system initializes THEN it SHALL dynamically load components based on configuration

### Requirement 4

**User Story:** As a user, I want the system to load and process knowledge and application corpora from JSON files, so that I can work with structured data.

#### Acceptance Criteria

1. WHEN loading knowledge corpus THEN the system SHALL parse JSON with knowledge_id, title, and content fields
2. WHEN loading application corpus THEN the system SHALL parse JSON with Problem, Rationale, options, correct, annotated_formula, and category fields
3. IF corpus files are missing or malformed THEN the system SHALL raise descriptive error messages
4. WHEN corpora are loaded THEN retrievers SHALL be fitted on the respective data
5. WHEN processing queries THEN the system SHALL use only the loaded corpus data

### Requirement 5

**User Story:** As a user, I want the RAG pipeline to retrieve relevant knowledge entries and generate responses, so that I can get answers based on conceptual knowledge.

#### Acceptance Criteria

1. WHEN using RAG mode THEN the system SHALL retrieve top_k=3 knowledge entries
2. WHEN retrieving knowledge THEN the system SHALL rank entries by relevance to the query
3. WHEN constructing prompts THEN the system SHALL include only knowledge context
4. WHEN generating responses THEN the LLM SHALL be instructed to use only retrieved data
5. WHEN no relevant knowledge is found THEN the system SHALL return an appropriate message

### Requirement 6

**User Story:** As a user, I want the RAG+ pipeline to retrieve both knowledge and related application examples, so that I can get comprehensive answers with practical examples.

#### Acceptance Criteria

1. WHEN using RAG+ mode THEN the system SHALL first retrieve top_k=3 knowledge entries
2. WHEN knowledge is retrieved THEN the system SHALL use titles or categories to find top_k=2 related application examples
3. WHEN constructing prompts THEN the system SHALL include both knowledge and application contexts
4. WHEN generating responses THEN the LLM SHALL be instructed to use only the combined retrieved data
5. WHEN application examples are found THEN they SHALL be formatted with problems, rationales, and formulas

### Requirement 7

**User Story:** As a user, I want the system to enforce strict data usage restrictions on the LLM, so that responses are based only on retrieved context.

#### Acceptance Criteria

1. WHEN constructing prompts THEN the system SHALL include explicit instructions prohibiting external knowledge use
2. WHEN sending prompts to LLMs THEN they SHALL contain structured sections for knowledge context, application context, and user query
3. WHEN the LLM generates responses THEN it SHALL be instructed to provide step-by-step reasoning using only retrieved data
4. IF insufficient context is retrieved THEN the system SHALL instruct the LLM to indicate data limitations
5. WHEN responses are generated THEN they SHALL reference only the provided context sections

### Requirement 8

**User Story:** As a developer, I want comprehensive error handling and logging, so that I can debug issues and monitor system performance.

#### Acceptance Criteria

1. WHEN errors occur during corpus loading THEN the system SHALL log detailed error messages
2. WHEN retrieval fails THEN the system SHALL handle exceptions gracefully and return meaningful error responses
3. WHEN LLM calls fail THEN the system SHALL retry with exponential backoff and log failure details
4. WHEN configuration is invalid THEN the system SHALL validate and report specific configuration errors
5. WHEN the system runs THEN it SHALL log key operations and performance metrics

### Requirement 9

**User Story:** As a user, I want example data and configuration files, so that I can quickly set up and test the system.

#### Acceptance Criteria

1. WHEN the system is installed THEN it SHALL include sample knowledge_corpus.json with mathematical concepts
2. WHEN the system is installed THEN it SHALL include sample application_corpus.json with banking problems
3. WHEN the system is installed THEN it SHALL include a default config.yaml with working settings
4. WHEN using examples THEN they SHALL demonstrate the difference between RAG and RAG+ modes
5. WHEN running examples THEN they SHALL produce valid responses for test queries

### Requirement 10

**User Story:** As a developer, I want proper documentation and type hints, so that I can understand and maintain the codebase effectively.

#### Acceptance Criteria

1. WHEN reviewing code THEN all classes and methods SHALL have comprehensive docstrings
2. WHEN reviewing code THEN all functions SHALL include type hints for parameters and return values
3. WHEN installing the system THEN requirements.txt SHALL list all necessary dependencies
4. WHEN using the system THEN README SHALL provide clear setup and usage instructions
5. IF available THEN a demo notebook SHALL demonstrate both RAG and RAG+ pipeline usage