#!/usr/bin/env python3
"""
Main entry point for the RAGPlusSystem.

This script provides a command-line interface for running RAG and RAG+ pipelines
with configurable retrievers and LLM providers.
"""

import argparse
import sys
import json
from pathlib import Path
import logging

from rag_plus_system.pipeline.rag_pipeline import RAGPipeline
from rag_plus_system.pipeline.rag_plus_pipeline import RAGPlusPipeline
from rag_plus_system.utils.exceptions import RAGSystemError, ConfigurationError
from rag_plus_system.utils.config_manager import ConfigManager


def setup_logging(level: str = "INFO") -> None:
    """Setup basic logging configuration."""
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[logging.StreamHandler()]
    )


def create_pipeline(config_path: str = None, mode: str = None) -> object:
    """
    Create and initialize the appropriate pipeline based on configuration.
    
    Args:
        config_path: Path to configuration file
        mode: Override mode from config ('rag' or 'rag_plus')
        
    Returns:
        Initialized pipeline object
        
    Raises:
        RAGSystemError: If pipeline creation fails
    """
    try:
        # Load configuration
        config_manager = ConfigManager(config_path)
        config = config_manager.load_config()
        
        # Override mode if specified
        if mode:
            config['mode'] = mode
        
        # Create pipeline based on mode
        pipeline_mode = config.get('mode', 'rag_plus')
        
        if pipeline_mode == 'rag':
            pipeline = RAGPipeline(config)
        elif pipeline_mode == 'rag_plus':
            pipeline = RAGPlusPipeline(config)
        else:
            raise ConfigurationError(f"Invalid mode: {pipeline_mode}")
        
        # Initialize pipeline
        pipeline.initialize()
        
        return pipeline
        
    except Exception as e:
        if isinstance(e, RAGSystemError):
            raise
        raise RAGSystemError(f"Failed to create pipeline: {e}")


def run_interactive_mode(pipeline: object) -> None:
    """
    Run the system in interactive mode for continuous queries.
    
    Args:
        pipeline: Initialized pipeline object
    """
    print("\n" + "="*60)
    print("RAGPlusSystem - Interactive Mode")
    print("="*60)
    print("Enter your queries below. Type 'quit', 'exit', or 'q' to stop.")
    print("Type 'info' to see pipeline information.")
    print("Type 'help' for available commands.")
    print("-"*60)
    
    while True:
        try:
            # Get user input
            query = input("\nQuery: ").strip()
            
            # Handle special commands
            if query.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            elif query.lower() == 'info':
                info = pipeline.get_pipeline_info()
                print(f"\nPipeline Information:")
                for key, value in info.items():
                    print(f"  {key}: {value}")
                continue
            elif query.lower() == 'help':
                print("\nAvailable commands:")
                print("  info  - Show pipeline information")
                print("  help  - Show this help message")
                print("  quit  - Exit the program")
                continue
            elif not query:
                print("Please enter a query.")
                continue
            
            # Process query
            print(f"\nProcessing query: {query}")
            print("-" * 40)
            
            response = pipeline.run(query)
            
            print(f"\nResponse:")
            print(response)
            print("-" * 40)
            
        except KeyboardInterrupt:
            print("\n\nInterrupted by user. Goodbye!")
            break
        except Exception as e:
            print(f"\nError processing query: {e}")
            logging.error(f"Query processing error: {e}")


def run_single_query(pipeline: object, query: str, detailed: bool = False) -> None:
    """
    Run a single query and print the result.
    
    Args:
        pipeline: Initialized pipeline object
        query: Query string to process
        detailed: Whether to return detailed results
    """
    try:
        print(f"Query: {query}")
        print("-" * 60)
        
        if detailed and hasattr(pipeline, 'run_with_details'):
            result = pipeline.run_with_details(query)
            
            print(f"Response: {result['response']}")
            print(f"\nMode: {result['mode']}")
            print(f"Knowledge Results: {len(result['knowledge_results'])}")
            print(f"Application Results: {len(result['application_results'])}")
            
            if result.get('prompt_stats'):
                stats = result['prompt_stats']
                print(f"Prompt Stats: {stats['total_length']} chars, {stats['estimated_tokens']} tokens")
        else:
            response = pipeline.run(query)
            print(f"Response: {response}")
            
    except Exception as e:
        print(f"Error: {e}")
        logging.error(f"Single query error: {e}")
        sys.exit(1)


def run_batch_queries(pipeline: object, queries_file: str, output_file: str = None) -> None:
    """
    Run multiple queries from a file and optionally save results.
    
    Args:
        pipeline: Initialized pipeline object
        queries_file: Path to file containing queries (one per line)
        output_file: Optional path to save results
    """
    try:
        # Read queries
        queries_path = Path(queries_file)
        if not queries_path.exists():
            raise FileNotFoundError(f"Queries file not found: {queries_file}")
        
        with open(queries_path, 'r', encoding='utf-8') as f:
            queries = [line.strip() for line in f if line.strip()]
        
        if not queries:
            print("No queries found in file.")
            return
        
        print(f"Processing {len(queries)} queries from {queries_file}")
        
        # Process queries
        results = []
        for i, query in enumerate(queries, 1):
            print(f"\nProcessing query {i}/{len(queries)}: {query[:50]}...")
            
            try:
                if hasattr(pipeline, 'run_with_details'):
                    result = pipeline.run_with_details(query)
                else:
                    response = pipeline.run(query)
                    result = {"query": query, "response": response}
                
                results.append(result)
                print(f"✓ Completed")
                
            except Exception as e:
                error_result = {"query": query, "error": str(e)}
                results.append(error_result)
                print(f"✗ Error: {e}")
        
        # Save results if output file specified
        if output_file:
            output_path = Path(output_file)
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            print(f"\nResults saved to: {output_file}")
        
        # Print summary
        successful = sum(1 for r in results if 'error' not in r)
        print(f"\nBatch processing completed: {successful}/{len(queries)} successful")
        
    except Exception as e:
        print(f"Batch processing error: {e}")
        logging.error(f"Batch processing error: {e}")
        sys.exit(1)


def main():
    """Main function with command-line argument parsing."""
    parser = argparse.ArgumentParser(
        description="RAGPlusSystem - Modular Retrieval-Augmented Generation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --interactive
  python main.py --query "What is simple interest?"
  python main.py --query "Find banker's gain" --mode rag_plus --detailed
  python main.py --batch queries.txt --output results.json
  python main.py --config custom_config.yaml --interactive
        """
    )
    
    # Configuration options
    parser.add_argument('--config', '-c', 
                       help='Path to configuration file (default: config.yaml)')
    parser.add_argument('--mode', '-m', choices=['rag', 'rag_plus'],
                       help='Override pipeline mode from config')
    parser.add_argument('--log-level', choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       default='INFO', help='Logging level (default: INFO)')
    
    # Execution modes
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--interactive', '-i', action='store_true',
                      help='Run in interactive mode')
    group.add_argument('--query', '-q', 
                      help='Run a single query')
    group.add_argument('--batch', '-b',
                      help='Run batch queries from file')
    
    # Additional options
    parser.add_argument('--detailed', '-d', action='store_true',
                       help='Return detailed results (for single query)')
    parser.add_argument('--output', '-o',
                       help='Output file for batch results (JSON format)')
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.log_level)
    
    try:
        # Create and initialize pipeline
        print("Initializing RAGPlusSystem...")
        pipeline = create_pipeline(args.config, args.mode)
        
        # Show pipeline info
        info = pipeline.get_pipeline_info()
        print(f"Pipeline: {info['pipeline_type']} (mode: {info['mode']})")
        print(f"Retriever: {info['retriever_type']}, LLM: {info['llm_type']}")
        
        # Execute based on mode
        if args.interactive:
            run_interactive_mode(pipeline)
        elif args.query:
            run_single_query(pipeline, args.query, args.detailed)
        elif args.batch:
            run_batch_queries(pipeline, args.batch, args.output)
        
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        sys.exit(0)
    except Exception as e:
        print(f"Error: {e}")
        logging.error(f"Main execution error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()