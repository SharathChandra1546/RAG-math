"""Prompt builder utility for constructing LLM prompts with strict context usage."""

from typing import List, Dict, Any, Optional
import logging

from .data_models import RetrievalResult, QueryContext

logger = logging.getLogger(__name__)


class PromptBuilder:
    """
    Utility class for building structured prompts that enforce strict context usage.
    
    This class creates prompts that explicitly instruct the LLM to use only
    the provided context and not rely on pre-trained knowledge.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the prompt builder.
        
        Args:
            config: Optional configuration for prompt customization
        """
        self.config = config or {}
        
        # Prompt templates
        self.system_instruction = self._get_system_instruction()
        self.knowledge_section_header = "--- KNOWLEDGE CONTEXT ---"
        self.application_section_header = "--- APPLICATION CONTEXT ---"
        self.query_section_header = "--- USER QUERY ---"
        self.instruction_section_header = "--- INSTRUCTIONS ---"
        
    def build_rag_prompt(self, query: str, knowledge_results: List[Dict[str, Any]]) -> str:
        """
        Build prompt for RAG mode (knowledge context only).
        
        Args:
            query: User query string
            knowledge_results: List of retrieved knowledge entries
            
        Returns:
            Formatted prompt string for LLM
        """
        prompt_parts = [self.system_instruction, ""]
        
        # Add knowledge context
        if knowledge_results:
            prompt_parts.append(self.knowledge_section_header)
            for i, result in enumerate(knowledge_results, 1):
                content = result.get('content', '')
                score = result.get('score', 0.0)
                prompt_parts.append(f"{i}. {content}")
                prompt_parts.append(f"   [Relevance Score: {score:.3f}]")
                prompt_parts.append("")
        else:
            prompt_parts.append(self.knowledge_section_header)
            prompt_parts.append("No relevant knowledge entries found.")
            prompt_parts.append("")
        
        # Add user query
        prompt_parts.append(self.query_section_header)
        prompt_parts.append(query)
        prompt_parts.append("")
        
        # Add instructions
        prompt_parts.append(self.instruction_section_header)
        prompt_parts.extend(self._get_rag_instructions())
        
        return "\n".join(prompt_parts)
    
    def build_rag_plus_prompt(self, query: str, knowledge_results: List[Dict[str, Any]], 
                             application_results: List[Dict[str, Any]]) -> str:
        """
        Build prompt for RAG+ mode (knowledge + application context).
        
        Args:
            query: User query string
            knowledge_results: List of retrieved knowledge entries
            application_results: List of retrieved application examples
            
        Returns:
            Formatted prompt string for LLM
        """
        prompt_parts = [self.system_instruction, ""]
        
        # Add knowledge context
        if knowledge_results:
            prompt_parts.append(self.knowledge_section_header)
            for i, result in enumerate(knowledge_results, 1):
                content = result.get('content', '')
                score = result.get('score', 0.0)
                prompt_parts.append(f"{i}. {content}")
                prompt_parts.append(f"   [Relevance Score: {score:.3f}]")
                prompt_parts.append("")
        else:
            prompt_parts.append(self.knowledge_section_header)
            prompt_parts.append("No relevant knowledge entries found.")
            prompt_parts.append("")
        
        # Add application context
        if application_results:
            prompt_parts.append(self.application_section_header)
            for i, result in enumerate(application_results, 1):
                content = result.get('content', '')
                score = result.get('score', 0.0)
                
                # Extract additional fields from metadata if available
                metadata = result.get('metadata', {})
                original_doc = metadata.get('original_doc', {})
                
                prompt_parts.append(f"{i}. {content}")
                
                # Add options and correct answer if available
                if 'options' in original_doc:
                    prompt_parts.append(f"   Options: {original_doc['options']}")
                if 'correct' in original_doc:
                    prompt_parts.append(f"   Correct Answer: {original_doc['correct']}")
                if 'annotated_formula' in original_doc:
                    prompt_parts.append(f"   Formula: {original_doc['annotated_formula']}")
                
                prompt_parts.append(f"   [Relevance Score: {score:.3f}]")
                prompt_parts.append("")
        else:
            prompt_parts.append(self.application_section_header)
            prompt_parts.append("No relevant application examples found.")
            prompt_parts.append("")
        
        # Add user query
        prompt_parts.append(self.query_section_header)
        prompt_parts.append(query)
        prompt_parts.append("")
        
        # Add instructions
        prompt_parts.append(self.instruction_section_header)
        prompt_parts.extend(self._get_rag_plus_instructions())
        
        return "\n".join(prompt_parts)
    
    def build_prompt_from_context(self, context: QueryContext) -> str:
        """
        Build prompt from a QueryContext object.
        
        Args:
            context: QueryContext containing query and retrieval results
            
        Returns:
            Formatted prompt string for LLM
        """
        if context.mode == "rag":
            return self.build_rag_prompt(context.query, context.knowledge_results)
        elif context.mode == "rag_plus":
            return self.build_rag_plus_prompt(
                context.query, 
                context.knowledge_results, 
                context.application_results
            )
        else:
            raise ValueError(f"Unsupported mode: {context.mode}")
    
    def _get_system_instruction(self) -> str:
        """Get the main system instruction for context restriction."""
        return (
            "You are a reasoning assistant. You are strictly prohibited from using your own "
            "knowledge or external data. You must use ONLY the information given below in the "
            "context sections."
        )
    
    def _get_rag_instructions(self) -> List[str]:
        """Get instructions specific to RAG mode."""
        return [
            "1. Use ONLY the knowledge context provided above",
            "2. If the context is insufficient to answer the query, state this clearly",
            "3. Provide step-by-step reasoning using the available knowledge",
            "4. Reference specific knowledge entries in your response",
            "5. Do not add information not present in the knowledge context",
            "6. If no relevant knowledge is available, explain that you cannot answer the query",
            "",
            "Answer:"
        ]
    
    def _get_rag_plus_instructions(self) -> List[str]:
        """Get instructions specific to RAG+ mode."""
        return [
            "1. Use ONLY the knowledge context and application examples provided above",
            "2. Apply the knowledge concepts to solve the query using the application examples as guidance",
            "3. If the context is insufficient, state this clearly",
            "4. Provide step-by-step reasoning following the patterns shown in the examples",
            "5. Reference specific knowledge entries and examples in your response",
            "6. Use the formulas and methods demonstrated in the application examples",
            "7. Do not add information not present in the provided contexts",
            "8. If no relevant context is available, explain that you cannot answer the query",
            "",
            "Answer:"
        ]
    
    def validate_prompt_length(self, prompt: str, max_length: int = 100000) -> bool:
        """
        Validate that prompt length is within acceptable limits.
        
        Args:
            prompt: The constructed prompt
            max_length: Maximum allowed prompt length
            
        Returns:
            True if prompt is valid, False otherwise
        """
        return len(prompt) <= max_length
    
    def get_prompt_stats(self, prompt: str) -> Dict[str, Any]:
        """
        Get statistics about the constructed prompt.
        
        Args:
            prompt: The constructed prompt
            
        Returns:
            Dictionary with prompt statistics
        """
        lines = prompt.split('\n')
        
        # Count sections
        knowledge_lines = 0
        application_lines = 0
        in_knowledge = False
        in_application = False
        
        for line in lines:
            if self.knowledge_section_header in line:
                in_knowledge = True
                in_application = False
            elif self.application_section_header in line:
                in_knowledge = False
                in_application = True
            elif self.query_section_header in line or self.instruction_section_header in line:
                in_knowledge = False
                in_application = False
            elif in_knowledge and line.strip():
                knowledge_lines += 1
            elif in_application and line.strip():
                application_lines += 1
        
        return {
            "total_length": len(prompt),
            "total_lines": len(lines),
            "knowledge_lines": knowledge_lines,
            "application_lines": application_lines,
            "estimated_tokens": len(prompt) // 4,  # Rough estimation
            "has_knowledge_context": knowledge_lines > 0,
            "has_application_context": application_lines > 0
        }
    
    def truncate_prompt_if_needed(self, prompt: str, max_length: int = 50000) -> str:
        """
        Truncate prompt if it exceeds maximum length while preserving structure.
        
        Args:
            prompt: The constructed prompt
            max_length: Maximum allowed length
            
        Returns:
            Truncated prompt if necessary
        """
        if len(prompt) <= max_length:
            return prompt
        
        logger.warning(f"Prompt length ({len(prompt)}) exceeds maximum ({max_length}), truncating...")
        
        # Split into sections
        sections = prompt.split(self.query_section_header)
        if len(sections) < 2:
            # Fallback: simple truncation
            return prompt[:max_length] + "\n\n[TRUNCATED]"
        
        # Keep query and instructions, truncate context
        context_part = sections[0]
        query_part = self.query_section_header + sections[1]
        
        # Calculate available space for context
        available_space = max_length - len(query_part) - 100  # Buffer for truncation notice
        
        if len(context_part) > available_space:
            context_part = context_part[:available_space] + "\n\n[CONTEXT TRUNCATED DUE TO LENGTH]"
        
        return context_part + query_part