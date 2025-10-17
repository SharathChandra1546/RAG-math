"""RAG+ Pipeline implementation for knowledge + application retrieval."""

from typing import Dict, Any, List, Optional, Set
import logging

from .base_pipeline import BasePipeline
from ..utils.exceptions import RAGSystemError, RetrievalError, LLMError
from ..utils.data_models import QueryContext, RetrievalResult

logger = logging.getLogger(__name__)


class RAGPlusPipeline(BasePipeline):
    """
    RAG+ Pipeline that retrieves from both knowledge and application corpora.
    
    This pipeline implements the enhanced RAG approach where both conceptual
    knowledge and practical application examples are retrieved and used together
    to provide comprehensive answers to user queries.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None, config_path: Optional[str] = None):
        """
        Initialize the RAG+ pipeline.
        
        Args:
            config: Configuration dictionary (optional)
            config_path: Path to configuration file (optional)
        """
        super().__init__(config, config_path)
        logger.info("RAG+ Pipeline initialized")
    
    def run(self, query: str) -> str:
        """
        Execute the RAG+ pipeline for a given query.
        
        This method:
        1. Validates the query
        2. Retrieves relevant knowledge entries
        3. Retrieves related application examples based on knowledge context
        4. Constructs a prompt with both knowledge and application contexts
        5. Generates response using LLM
        
        Args:
            query: User query string
            
        Returns:
            Generated response string
            
        Raises:
            RAGSystemError: If pipeline execution fails
        """
        try:
            logger.info(f"Processing RAG+ query: {query[:100]}...")
            
            # Validate query
            self.validate_query(query)
            
            # Retrieve knowledge entries
            knowledge_results = self._retrieve_knowledge(query)
            
            # Retrieve related application examples
            application_results = self._retrieve_applications(query, knowledge_results)
            
            # Create query context
            context = QueryContext(
                query=query,
                mode="rag_plus",
                knowledge_results=knowledge_results,
                application_results=application_results
            )
            
            # Build prompt
            prompt = self._build_prompt(context)
            
            # Generate response
            response = self._generate_response(prompt)
            
            logger.info("RAG+ pipeline execution completed successfully")
            return response
            
        except Exception as e:
            logger.error(f"RAG+ pipeline execution failed: {e}")
            if isinstance(e, RAGSystemError):
                raise
            raise RAGSystemError(f"RAG+ pipeline failed: {e}")
    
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
    
    def _retrieve_applications(self, query: str, knowledge_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Retrieve related application examples based on knowledge context.
        
        This method uses both the original query and the retrieved knowledge
        to find relevant application examples that demonstrate practical usage.
        
        Args:
            query: Original user query
            knowledge_results: Retrieved knowledge entries
            
        Returns:
            List of retrieved application entries with scores
            
        Raises:
            RetrievalError: If application retrieval fails
        """
        try:
            if not self.application_retriever:
                raise RetrievalError("Application retriever not initialized")
            
            # Get top_k from configuration
            retriever_config = self.config.get('retriever', {})
            top_k = retriever_config.get('top_k_application', 2)
            
            # Extract categories and titles from knowledge results for context
            knowledge_context = self._extract_knowledge_context(knowledge_results)
            
            # Create enhanced query for application retrieval
            enhanced_query = self._build_application_query(query, knowledge_context)
            
            # Retrieve application entries
            results = self.application_retriever.retrieve(enhanced_query, top_k=top_k)
            
            # Filter and rank results based on relevance to knowledge context
            filtered_results = self._filter_application_results(results, knowledge_context)
            
            logger.info(f"Retrieved {len(filtered_results)} application entries")
            
            # Log retrieval details
            for i, result in enumerate(filtered_results):
                score = result.get('score', 0.0)
                source_id = result.get('source_id', 'unknown')
                logger.debug(f"Application {i+1}: {source_id} (score: {score:.3f})")
            
            return filtered_results
            
        except Exception as e:
            if isinstance(e, RetrievalError):
                raise
            raise RetrievalError(f"Application retrieval failed: {e}")
    
    def _extract_knowledge_context(self, knowledge_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Extract context information from retrieved knowledge entries.
        
        Args:
            knowledge_results: Retrieved knowledge entries
            
        Returns:
            Dictionary with extracted context information
        """
        categories = set()
        titles = []
        keywords = set()
        
        for result in knowledge_results:
            metadata = result.get('metadata', {})
            original_doc = metadata.get('original_doc', {})
            
            # Extract category
            category = original_doc.get('category')
            if category:
                categories.add(category.lower())
            
            # Extract title
            title = original_doc.get('title')
            if title:
                titles.append(title.lower())
                # Extract keywords from title
                title_words = title.lower().split()
                keywords.update(word for word in title_words if len(word) > 2)
        
        return {
            'categories': list(categories),
            'titles': titles,
            'keywords': list(keywords)
        }
    
    def _build_application_query(self, original_query: str, knowledge_context: Dict[str, Any]) -> str:
        """
        Build enhanced query for application retrieval using knowledge context.
        
        Args:
            original_query: Original user query
            knowledge_context: Extracted knowledge context
            
        Returns:
            Enhanced query string for application retrieval
        """
        query_parts = [original_query]
        
        # Add categories to query
        categories = knowledge_context.get('categories', [])
        if categories:
            query_parts.extend(categories)
        
        # Add important keywords
        keywords = knowledge_context.get('keywords', [])
        if keywords:
            # Add top keywords (limit to avoid query bloat)
            query_parts.extend(keywords[:3])
        
        enhanced_query = " ".join(query_parts)
        logger.debug(f"Enhanced application query: {enhanced_query}")
        
        return enhanced_query
    
    def _filter_application_results(self, results: List[Dict[str, Any]], 
                                  knowledge_context: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Filter and rank application results based on knowledge context relevance.
        
        Args:
            results: Raw application retrieval results
            knowledge_context: Knowledge context for filtering
            
        Returns:
            Filtered and re-ranked results
        """
        if not results:
            return results
        
        categories = set(knowledge_context.get('categories', []))
        keywords = set(knowledge_context.get('keywords', []))
        
        # Score results based on context relevance
        scored_results = []
        
        for result in results:
            metadata = result.get('metadata', {})
            original_doc = metadata.get('original_doc', {})
            
            # Base score from retrieval
            base_score = result.get('score', 0.0)
            
            # Bonus for category match
            category_bonus = 0.0
            doc_category = original_doc.get('category', '').lower()
            if doc_category in categories:
                category_bonus = 0.2
            
            # Bonus for keyword matches in problem/rationale
            keyword_bonus = 0.0
            problem_text = original_doc.get('problem', '').lower()
            rationale_text = original_doc.get('rationale', '').lower()
            combined_text = f"{problem_text} {rationale_text}"
            
            matching_keywords = sum(1 for keyword in keywords if keyword in combined_text)
            if matching_keywords > 0:
                keyword_bonus = min(0.1 * matching_keywords, 0.3)  # Cap at 0.3
            
            # Calculate final score
            final_score = base_score + category_bonus + keyword_bonus
            
            # Update result with new score
            result_copy = result.copy()
            result_copy['score'] = final_score
            result_copy['metadata'] = result_copy.get('metadata', {}).copy()
            result_copy['metadata']['context_bonuses'] = {
                'category_bonus': category_bonus,
                'keyword_bonus': keyword_bonus,
                'original_score': base_score
            }
            
            scored_results.append(result_copy)
        
        # Sort by final score
        scored_results.sort(key=lambda x: x.get('score', 0.0), reverse=True)
        
        return scored_results
    
    def _build_prompt(self, context: QueryContext) -> str:
        """
        Build prompt for the LLM using both knowledge and application contexts.
        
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
            
            # Build RAG+ prompt
            prompt = self.prompt_builder.build_rag_plus_prompt(
                context.query,
                context.knowledge_results,
                context.application_results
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
        Execute the RAG+ pipeline and return detailed results.
        
        Args:
            query: User query string
            
        Returns:
            Dictionary with response and execution details
            
        Raises:
            RAGSystemError: If pipeline execution fails
        """
        try:
            logger.info(f"Processing RAG+ query with details: {query[:100]}...")
            
            # Validate query
            self.validate_query(query)
            
            # Retrieve knowledge entries
            knowledge_results = self._retrieve_knowledge(query)
            
            # Retrieve related application examples
            application_results = self._retrieve_applications(query, knowledge_results)
            
            # Create query context
            context = QueryContext(
                query=query,
                mode="rag_plus",
                knowledge_results=knowledge_results,
                application_results=application_results
            )
            
            # Build prompt
            prompt = self._build_prompt(context)
            
            # Generate response
            response = self._generate_response(prompt)
            
            # Prepare detailed results
            results = {
                "query": query,
                "response": response,
                "mode": "rag_plus",
                "knowledge_results": knowledge_results,
                "application_results": application_results,
                "prompt_stats": self.prompt_builder.get_prompt_stats(prompt),
                "pipeline_info": self.get_pipeline_info(),
                "knowledge_context": self._extract_knowledge_context(knowledge_results)
            }
            
            logger.info("RAG+ pipeline execution with details completed successfully")
            return results
            
        except Exception as e:
            logger.error(f"RAG+ pipeline execution with details failed: {e}")
            if isinstance(e, RAGSystemError):
                raise
            raise RAGSystemError(f"RAG+ pipeline failed: {e}")
    
    def get_corpus_summary(self) -> Dict[str, Any]:
        """
        Get summary information about both corpora.
        
        Returns:
            Dictionary with corpus statistics
        """
        summary = {}
        
        # Knowledge corpus summary
        if self.knowledge_corpus:
            entries = self.knowledge_corpus.entries
            knowledge_categories = {}
            
            for entry in entries:
                category = entry.category or "uncategorized"
                knowledge_categories[category] = knowledge_categories.get(category, 0) + 1
            
            summary["knowledge"] = {
                "total_entries": len(entries),
                "categories": knowledge_categories,
                "sample_titles": [entry.title for entry in entries[:3]]
            }
        
        # Application corpus summary
        if self.application_corpus:
            entries = self.application_corpus.entries
            application_categories = {}
            
            for entry in entries:
                category = entry.category or "uncategorized"
                application_categories[category] = application_categories.get(category, 0) + 1
            
            summary["application"] = {
                "total_entries": len(entries),
                "categories": application_categories,
                "sample_problems": [entry.problem[:100] + "..." if len(entry.problem) > 100 
                                  else entry.problem for entry in entries[:3]]
            }
        
        return summary