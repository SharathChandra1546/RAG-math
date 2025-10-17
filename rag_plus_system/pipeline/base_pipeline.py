"""Base pipeline class for the RAGPlusSystem."""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
import logging

from ..utils.config_manager import ConfigManager
from ..utils.exceptions import RAGSystemError, ConfigurationError, RetrievalError, LLMError
from ..utils.preprocess import load_corpus
from ..utils.prompt_builder import PromptBuilder
from ..retrievers.base_retriever import BaseRetriever
from ..llms.base_llm import BaseLLM

logger = logging.getLogger(__name__)


class BasePipeline(ABC):
    """
    Abstract base class for all pipeline implementations.
    
    Provides common functionality for component initialization, configuration
    management, and error handling that is shared across RAG and RAG+ pipelines.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None, config_path: Optional[str] = None):
        """
        Initialize the base pipeline.
        
        Args:
            config: Configuration dictionary (optional)
            config_path: Path to configuration file (optional)
            
        Raises:
            ConfigurationError: If configuration is invalid
        """
        # Load configuration
        if config:
            self.config = config
        else:
            config_manager = ConfigManager(config_path)
            self.config = config_manager.load_config()
        
        # Initialize components
        self.knowledge_retriever = None
        self.application_retriever = None
        self.llm = None
        self.prompt_builder = None
        
        # Corpus data
        self.knowledge_corpus = None
        self.application_corpus = None
        
        # Setup logging
        self._setup_logging()
        
        logger.info(f"Initialized {self.__class__.__name__} pipeline")
    
    def initialize(self) -> None:
        """
        Initialize all pipeline components.
        
        Raises:
            RAGSystemError: If initialization fails
        """
        try:
            logger.info("Initializing pipeline components...")
            
            # Load corpora
            self._load_corpora()
            
            # Initialize retrievers
            self._init_retrievers()
            
            # Initialize LLM
            self._init_llm()
            
            # Initialize prompt builder
            self._init_prompt_builder()
            
            # Fit retrievers with corpus data
            self._fit_retrievers()
            
            logger.info("Pipeline initialization completed successfully")
            
        except Exception as e:
            logger.error(f"Pipeline initialization failed: {e}")
            if isinstance(e, RAGSystemError):
                raise
            raise RAGSystemError(f"Failed to initialize pipeline: {e}")
    
    @abstractmethod
    def run(self, query: str) -> str:
        """
        Execute the pipeline for a given query.
        
        Args:
            query: User query string
            
        Returns:
            Generated response string
            
        Raises:
            RAGSystemError: If pipeline execution fails
        """
        pass
    
    def _load_corpora(self) -> None:
        """Load knowledge and application corpora from files."""
        try:
            corpora_config = self.config['corpora']
            
            # Load knowledge corpus
            knowledge_path = corpora_config['knowledge_path']
            self.knowledge_corpus = load_corpus(knowledge_path, 'knowledge')
            logger.info(f"Loaded knowledge corpus: {len(self.knowledge_corpus.entries)} entries")
            
            # Load application corpus
            application_path = corpora_config['application_path']
            self.application_corpus = load_corpus(application_path, 'application')
            logger.info(f"Loaded application corpus: {len(self.application_corpus.entries)} entries")
            
        except Exception as e:
            raise RAGSystemError(f"Failed to load corpora: {e}")
    
    def _init_retrievers(self) -> None:
        """Initialize retriever components based on configuration."""
        try:
            retriever_config = self.config['retriever']
            retriever_type = retriever_config['type']
            
            # Create retriever instance with dynamic imports
            if retriever_type == 'bm25':
                from ..retrievers.bm25_retriever import BM25Retriever
                self.knowledge_retriever = BM25Retriever(retriever_config)
                self.application_retriever = BM25Retriever(retriever_config)
            elif retriever_type == 'semantic':
                from ..retrievers.semantic_retriever import SemanticRetriever
                self.knowledge_retriever = SemanticRetriever(retriever_config)
                self.application_retriever = SemanticRetriever(retriever_config)
            elif retriever_type == 'llm':
                # LLM retriever not implemented yet, fallback to BM25
                logger.warning("LLM retriever not implemented, falling back to BM25")
                from ..retrievers.bm25_retriever import BM25Retriever
                self.knowledge_retriever = BM25Retriever(retriever_config)
                self.application_retriever = BM25Retriever(retriever_config)
            else:
                raise ConfigurationError(f"Unsupported retriever type: {retriever_type}")
            
            logger.info(f"Initialized {retriever_type} retrievers")
            
        except Exception as e:
            if isinstance(e, ConfigurationError):
                raise
            raise RAGSystemError(f"Failed to initialize retrievers: {e}")
    
    def _init_llm(self) -> None:
        """Initialize LLM component based on configuration."""
        try:
            llm_config = self.config['llm']
            llm_type = llm_config['type']
            
            # Create LLM instance with dynamic imports
            if llm_type == 'openai':
                from ..llms.openai_llm import OpenAILLM
                self.llm = OpenAILLM(llm_config)
            elif llm_type == 'huggingface':
                # HuggingFace LLM not implemented yet
                raise ConfigurationError("HuggingFace LLM not implemented yet")
            elif llm_type == 'local':
                # Local LLM not implemented yet
                raise ConfigurationError("Local LLM not implemented yet")
            else:
                raise ConfigurationError(f"Unsupported LLM type: {llm_type}")
            
            # Validate connection
            if not self.llm.validate_connection():
                raise LLMError(f"Failed to validate {llm_type} LLM connection")
            
            logger.info(f"Initialized {llm_type} LLM: {llm_config.get('model_name', 'unknown')}")
            
        except Exception as e:
            if isinstance(e, (ConfigurationError, LLMError)):
                raise
            raise RAGSystemError(f"Failed to initialize LLM: {e}")
    
    def _init_prompt_builder(self) -> None:
        """Initialize prompt builder component."""
        try:
            self.prompt_builder = PromptBuilder(self.config.get('prompt', {}))
            logger.info("Initialized prompt builder")
            
        except Exception as e:
            raise RAGSystemError(f"Failed to initialize prompt builder: {e}")
    
    def _fit_retrievers(self) -> None:
        """Fit retrievers with corpus data."""
        try:
            # Fit knowledge retriever
            if self.knowledge_retriever and self.knowledge_corpus:
                knowledge_docs = self.knowledge_corpus.to_dict_list()
                self.knowledge_retriever.fit(knowledge_docs)
                logger.info("Knowledge retriever fitted with corpus data")
            
            # Fit application retriever
            if self.application_retriever and self.application_corpus:
                application_docs = self.application_corpus.to_dict_list()
                self.application_retriever.fit(application_docs)
                logger.info("Application retriever fitted with corpus data")
            
        except Exception as e:
            raise RetrievalError(f"Failed to fit retrievers: {e}")
    
    def _setup_logging(self) -> None:
        """Setup logging configuration."""
        try:
            logging_config = self.config.get('logging', {})
            
            # Configure logging level
            level = logging_config.get('level', 'INFO')
            numeric_level = getattr(logging, level.upper(), logging.INFO)
            
            # Configure logging format
            log_format = logging_config.get('format', 
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            
            # Configure handlers
            handlers = []
            
            # Console handler
            console_handler = logging.StreamHandler()
            console_handler.setLevel(numeric_level)
            console_handler.setFormatter(logging.Formatter(log_format))
            handlers.append(console_handler)
            
            # File handler if specified
            log_file = logging_config.get('file')
            if log_file:
                file_handler = logging.FileHandler(log_file)
                file_handler.setLevel(numeric_level)
                file_handler.setFormatter(logging.Formatter(log_format))
                handlers.append(file_handler)
            
            # Configure root logger
            logging.basicConfig(
                level=numeric_level,
                format=log_format,
                handlers=handlers,
                force=True
            )
            
        except Exception as e:
            # Don't raise error for logging setup failure
            print(f"Warning: Failed to setup logging: {e}")
    
    def get_pipeline_info(self) -> Dict[str, Any]:
        """
        Get information about the pipeline configuration and components.
        
        Returns:
            Dictionary with pipeline information
        """
        info = {
            "pipeline_type": self.__class__.__name__,
            "mode": self.config.get('mode', 'unknown'),
            "retriever_type": self.config.get('retriever', {}).get('type', 'unknown'),
            "llm_type": self.config.get('llm', {}).get('type', 'unknown'),
            "llm_model": self.config.get('llm', {}).get('model_name', 'unknown'),
        }
        
        # Add corpus information if available
        if self.knowledge_corpus:
            info["knowledge_entries"] = len(self.knowledge_corpus.entries)
        if self.application_corpus:
            info["application_entries"] = len(self.application_corpus.entries)
        
        # Add component status
        info["components_initialized"] = {
            "knowledge_retriever": self.knowledge_retriever is not None,
            "application_retriever": self.application_retriever is not None,
            "llm": self.llm is not None,
            "prompt_builder": self.prompt_builder is not None
        }
        
        return info
    
    def validate_query(self, query: str) -> None:
        """
        Validate user query.
        
        Args:
            query: User query string
            
        Raises:
            ValueError: If query is invalid
        """
        if not query or not query.strip():
            raise ValueError("Query cannot be empty")
        
        if len(query) > 10000:  # Reasonable limit
            raise ValueError("Query is too long (>10k characters)")
    
    def cleanup(self) -> None:
        """Cleanup pipeline resources."""
        try:
            # Cleanup components if they have cleanup methods
            for component in [self.knowledge_retriever, self.application_retriever, self.llm]:
                if component and hasattr(component, 'cleanup'):
                    component.cleanup()
            
            logger.info("Pipeline cleanup completed")
            
        except Exception as e:
            logger.warning(f"Pipeline cleanup failed: {e}")