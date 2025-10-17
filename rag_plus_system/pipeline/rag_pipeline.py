"""RAG Pipeline implementation for knowledge-only retrieval."""

from typing import Dict, Any, List, Optional
import logging

from .base_pipeline import BasePipeline
from ..utils.exceptions import RAGSystemError, RetrievalError, LLMError
from ..utils.data_models import QueryContext, RetrievalResult

logger = logging.getLogger(__name__)


class RAGPipeline(BasePipeline):
    """
    RAG Pipeline that retrieves only from the knowledge corpus.
    
    This pipeline implements the basic RAG approach where only conceptual
    knowledge is retrieved and used to answer user queries.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None, config_path: Optional[str] = None):
        """
        Initialize the RAG pipeline.
        
        Args:
            config: Configuration dictionary (optional)
            config_path: Path to configuration file (optional)
        """
        super().__init__(config, config_path)
        logger.info("RAG Pipeline initialized")
    
    def run(self, query: str) -> str:
        """
        Execute the RAG pipeline for a given query.
        
        This method:
        1. Validates the query
        2. Retrieves relevant knowledge entries
        3. Constructs a prompt with knowledge context
        4. Generates response using LLM
        
        Args:
            query: User query string
            
        Returns:
            Generated response string
            
        Raises:
            RAGSystemError: If pipeline execution fails
        """
        try:
            logger.info(f"Processing RAG query: {query[:100]}...")
            
            # Validate query
            self.validate_query(query)
            
            # Retrieve knowledge entries
            knowledge_results = self._retrieve_knowledge(query)
            
            # Create query context
            context = QueryContext(
                query=query,
                mode="rag",
                knowledge_results=knowledge_results,
                application_results=[]
            )
            
            # Build prompt
            prompt = self._build_prompt(context)
            
            # Generate response
            response = self._generate_response(prompt)
            
            logger.info("RAG pipeline execution completed successfully")
            return response
            
        except Exception as e:
            logger.error(f"RAG pipeline execution failed: {e}")
            if isinstance(e, RAGSystemError):
                raise
            raise RAGSystemError(f"RAG pipeline failed: {e}")
    
    def _retrieve_knowledge(self, query: str) -> List[Dict[str, Any]]:
        """
        Retrieve relevant knowledge entries for the query.
        
        Args:
            query: User query string
            
        Returns:
            List of retrieved knowledge entries with scores
            
        Raises:
            RetrievalError: If knowledge retrieval fails
        """
        try:
            if not self.knowledge_retriever:
                raise RetrievalError("Knowledge retriever not initialized")
            
            # Get top_k from configuration
            retriever_config = self.config.get('retriever', {})
            top_k = retriever_config.get('top_k_knowledge', 3)
            
            # Retrieve knowledge entries
            results = self.knowledge_retriever.retrieve(query, top_k=top_k)
            
            logger.info(f"Retrieved {len(results)} knowledge entries")
            
            # Log retrieval details
            for i, result in enumerate(results):
                score = result.get('score', 0.0)
                source_id = result.get('source_id', 'unknown')
                logger.debug(f"Knowledge {i+1}: {source_id} (score: {score:.3f})")
            
            return results
            
        except Exception as e:
            if isinstance(e, RetrievalError):
                raise
            raise RetrievalError(f"Knowledge retrieval failed: {e}")
    
    def _build_prompt(self, context: QueryContext) -> str:
        """
        Build prompt for the LLM using knowledge context.
        
        Args:
            context: Query context with retrieval results
            
        Returns:
            Formatted prompt string
            
        Raises:
            RAGSystemError: If prompt building fails
        """
        try:
            if not self.prompt_builder:
                raise RAGSystemError("Prompt builder not initialized")
            
            # Build RAG prompt
            prompt = self.prompt_builder.build_rag_prompt(
                context.query,
                context.knowledge_results
            )
            
            # Validate prompt length
            if not self.prompt_builder.validate_prompt_length(prompt):
                logger.warning("Prompt exceeds maximum length, truncating...")
                prompt = self.prompt_builder.truncate_prompt_if_needed(prompt)
            
            # Log prompt statistics
            stats = self.prompt_builder.get_prompt_stats(prompt)
            logger.debug(f"Prompt stats: {stats}")
            
            return prompt
            
        except Exception as e:
            raise RAGSystemError(f"Prompt building failed: {e}")
    
    def _generate_response(self, prompt: str) -> str:
        """
        Generate response using the LLM.
        
        Args:
            prompt: Formatted prompt string
            
        Returns:
            Generated response string
            
        Raises:
            LLMError: If response generation fails
        """
        try:
            if not self.llm:
                raise LLMError("LLM not initialized")
            
            # Generate response with retry logic
            response = self.llm.generate_with_retry(prompt)
            
            # Validate response
            if not response or not response.strip():
                raise LLMError("Empty response from LLM")
            
            logger.info(f"Generated response length: {len(response)} characters")
            return response.strip()
            
        except Exception as e:
            if isinstance(e, LLMError):
                raise
            raise LLMError(f"Response generation failed: {e}")
    
    def run_with_details(self, query: str) -> Dict[str, Any]:
        """
        Execute the RAG pipeline and return detailed results.
        
        Args:
            query: User query string
            
        Returns:
            Dictionary with response and execution details
            
        Raises:
            RAGSystemError: If pipeline execution fails
        """
        try:
            logger.info(f"Processing RAG query with details: {query[:100]}...")
            
            # Validate query
            self.validate_query(query)
            
            # Retrieve knowledge entries
            knowledge_results = self._retrieve_knowledge(query)
            
            # Create query context
            context = QueryContext(
                query=query,
                mode="rag",
                knowledge_results=knowledge_results,
                application_results=[]
            )
            
            # Build prompt
            prompt = self._build_prompt(context)
            
            # Generate response
            response = self._generate_response(prompt)
            
            # Prepare detailed results
            results = {
                "query": query,
                "response": response,
                "mode": "rag",
                "knowledge_results": knowledge_results,
                "application_results": [],
                "prompt_stats": self.prompt_builder.get_prompt_stats(prompt),
                "pipeline_info": self.get_pipeline_info()
            }
            
            logger.info("RAG pipeline execution with details completed successfully")
            return results
            
        except Exception as e:
            logger.error(f"RAG pipeline execution with details failed: {e}")
            if isinstance(e, RAGSystemError):
                raise
            raise RAGSystemError(f"RAG pipeline failed: {e}")
    
    def get_knowledge_summary(self) -> Dict[str, Any]:
        """
        Get summary information about the knowledge corpus.
        
        Returns:
            Dictionary with knowledge corpus statistics
        """
        if not self.knowledge_corpus:
            return {"error": "Knowledge corpus not loaded"}
        
        entries = self.knowledge_corpus.entries
        categories = {}
        
        for entry in entries:
            category = entry.category or "uncategorized"
            categories[category] = categories.get(category, 0) + 1
        
        return {
            "total_entries": len(entries),
            "categories": categories,
            "sample_titles": [entry.title for entry in entries[:5]]
        }
    
    def search_knowledge(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Search knowledge corpus without generating a response.
        
        Args:
            query: Search query
            top_k: Number of results to return
            
        Returns:
            List of search results
        """
        try:
            if not self.knowledge_retriever:
                raise RetrievalError("Knowledge retriever not initialized")
            
            results = self.knowledge_retriever.retrieve(query, top_k=top_k)
            
            # Format results for display
            formatted_results = []
            for result in results:
                metadata = result.get('metadata', {})
                original_doc = metadata.get('original_doc', {})
                
                formatted_results.append({
                    "title": original_doc.get('title', 'Unknown'),
                    "content": original_doc.get('content', ''),
                    "category": original_doc.get('category', 'uncategorized'),
                    "score": result.get('score', 0.0),
                    "source_id": result.get('source_id', 'unknown')
                })
            
            return formatted_results
            
        except Exception as e:
            logger.error(f"Knowledge search failed: {e}")
            raise RetrievalError(f"Knowledge search failed: {e}")