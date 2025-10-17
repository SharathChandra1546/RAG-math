#!/usr/bin/env python3
"""
Simple demo of RAGPlusSystem core functionality without external dependencies.
This demonstrates the data models, configuration, and preprocessing components.
"""

import json
from pathlib import Path

def demo_data_models():
    """Demonstrate data models functionality."""
    print("=" * 60)
    print("DEMO: Data Models")
    print("=" * 60)
    
    # Import data models
    from rag_plus_system.utils.data_models import KnowledgeEntry, ApplicationEntry, KnowledgeCorpus, ApplicationCorpus
    
    # Create sample knowledge entries
    knowledge_entries = [
        KnowledgeEntry(
            knowledge_id="simple_interest",
            title="Simple Interest",
            content="Simple Interest = (Principal × Rate × Time) / 100",
            category="finance"
        ),
        KnowledgeEntry(
            knowledge_id="compound_interest",
            title="Compound Interest", 
            content="Compound Interest = P(1 + r/100)^t - P",
            category="finance"
        )
    ]
    
    # Create knowledge corpus
    knowledge_corpus = KnowledgeCorpus(entries=knowledge_entries)
    
    print(f"✓ Created knowledge corpus with {len(knowledge_corpus.entries)} entries")
    for entry in knowledge_corpus.entries:
        print(f"  - {entry.title}: {entry.content[:50]}...")
    
    # Create sample application entries
    application_entries = [
        ApplicationEntry(
            problem="Find simple interest on Rs 1000 for 2 years at 5%",
            rationale="SI = (1000 × 5 × 2) / 100 = Rs 100",
            options="a) Rs 100, b) Rs 150, c) Rs 200",
            correct="a",
            annotated_formula="divide(multiply(multiply(1000, 5), 2), 100)",
            category="simple_interest"
        )
    ]
    
    # Create application corpus
    application_corpus = ApplicationCorpus(entries=application_entries)
    
    print(f"✓ Created application corpus with {len(application_corpus.entries)} entries")
    for entry in application_corpus.entries:
        print(f"  - Problem: {entry.problem[:50]}...")
        print(f"    Answer: {entry.correct} - {entry.rationale[:50]}...")
    
    return knowledge_corpus, application_corpus

def demo_preprocessing():
    """Demonstrate preprocessing functionality."""
    print("\n" + "=" * 60)
    print("DEMO: Text Preprocessing")
    print("=" * 60)
    
    from rag_plus_system.utils.preprocess import preprocess_text, extract_keywords, normalize_query
    
    # Test text preprocessing
    sample_texts = [
        "What is SIMPLE INTEREST   calculation?",
        "Find the banker's gain on Rs 400 for 3 years at 10% per annum",
        "How to calculate   COMPOUND interest with multiple   spaces?"
    ]
    
    for text in sample_texts:
        processed = preprocess_text(text)
        normalized = normalize_query(text)
        keywords = extract_keywords(text)
        
        print(f"Original:   '{text}'")
        print(f"Processed:  '{processed}'")
        print(f"Normalized: '{normalized}'")
        print(f"Keywords:   {keywords}")
        print("-" * 40)

def demo_prompt_building():
    """Demonstrate prompt building functionality."""
    print("\n" + "=" * 60)
    print("DEMO: Prompt Building")
    print("=" * 60)
    
    from rag_plus_system.utils.prompt_builder import PromptBuilder
    
    # Create prompt builder
    builder = PromptBuilder()
    
    # Sample retrieval results
    knowledge_results = [
        {
            "content": "Title: Simple Interest\nContent: Simple Interest = (Principal × Rate × Time) / 100",
            "score": 0.95,
            "metadata": {
                "original_doc": {
                    "title": "Simple Interest",
                    "content": "Simple Interest = (Principal × Rate × Time) / 100"
                }
            }
        }
    ]
    
    application_results = [
        {
            "content": "Problem: Find simple interest on Rs 1000 for 2 years at 5%\nRationale: SI = (1000 × 5 × 2) / 100 = Rs 100",
            "score": 0.88,
            "metadata": {
                "original_doc": {
                    "problem": "Find simple interest on Rs 1000 for 2 years at 5%",
                    "rationale": "SI = (1000 × 5 × 2) / 100 = Rs 100",
                    "options": "a) Rs 100, b) Rs 150",
                    "correct": "a"
                }
            }
        }
    ]
    
    # Build RAG prompt
    query = "How do I calculate simple interest on Rs 500 for 3 years at 6%?"
    rag_prompt = builder.build_rag_prompt(query, knowledge_results)
    
    print("RAG Prompt (Knowledge Only):")
    print("-" * 40)
    print(rag_prompt[:500] + "..." if len(rag_prompt) > 500 else rag_prompt)
    
    # Build RAG+ prompt
    rag_plus_prompt = builder.build_rag_plus_prompt(query, knowledge_results, application_results)
    
    print(f"\nRAG+ Prompt (Knowledge + Applications):")
    print("-" * 40)
    print(rag_plus_prompt[:500] + "..." if len(rag_plus_prompt) > 500 else rag_plus_prompt)
    
    # Get prompt statistics
    stats = builder.get_prompt_stats(rag_plus_prompt)
    print(f"\nPrompt Statistics:")
    print(f"  Total length: {stats['total_length']} characters")
    print(f"  Estimated tokens: {stats['estimated_tokens']}")
    print(f"  Has knowledge context: {stats['has_knowledge_context']}")
    print(f"  Has application context: {stats['has_application_context']}")

def demo_configuration():
    """Demonstrate configuration management."""
    print("\n" + "=" * 60)
    print("DEMO: Configuration Management")
    print("=" * 60)
    
    from rag_plus_system.utils.config_manager import ConfigManager
    from rag_plus_system.utils.config_schema import RAGSystemConfig
    
    # Create config manager
    config_manager = ConfigManager()
    
    # Get default configuration
    default_config = config_manager.get_default_config()
    
    print("Default Configuration:")
    print("-" * 30)
    print(f"LLM Type: {default_config['llm']['type']}")
    print(f"LLM Model: {default_config['llm']['model_name']}")
    print(f"Retriever Type: {default_config['retriever']['type']}")
    print(f"Retriever Model: {default_config['retriever']['model_name']}")
    print(f"Pipeline Mode: {default_config['mode']}")
    print(f"Knowledge Corpus: {default_config['corpora']['knowledge_path']}")
    print(f"Application Corpus: {default_config['corpora']['application_path']}")
    
    # Test configuration validation
    try:
        validated_config = RAGSystemConfig(**default_config)
        print("\n✓ Configuration validation passed")
        print(f"  Validated mode: {validated_config.mode}")
        print(f"  Validated LLM: {validated_config.llm.type}")
        print(f"  Validated retriever: {validated_config.retriever.type}")
    except Exception as e:
        print(f"\n✗ Configuration validation failed: {e}")

def demo_corpus_loading():
    """Demonstrate corpus loading from files."""
    print("\n" + "=" * 60)
    print("DEMO: Corpus Loading")
    print("=" * 60)
    
    from rag_plus_system.utils.preprocess import load_corpus
    
    try:
        # Load knowledge corpus
        knowledge_corpus = load_corpus("data/knowledge_corpus.json", "knowledge")
        print(f"✓ Loaded knowledge corpus: {len(knowledge_corpus.entries)} entries")
        
        # Show sample entries
        for i, entry in enumerate(knowledge_corpus.entries[:3]):
            print(f"  {i+1}. {entry.title} ({entry.category})")
            print(f"     {entry.content[:60]}...")
        
        # Load application corpus
        application_corpus = load_corpus("data/application_corpus.json", "application")
        print(f"\n✓ Loaded application corpus: {len(application_corpus.entries)} entries")
        
        # Show sample entries
        for i, entry in enumerate(application_corpus.entries[:3]):
            print(f"  {i+1}. Category: {entry.category}")
            print(f"     Problem: {entry.problem[:60]}...")
            print(f"     Answer: {entry.correct}")
        
        # Show corpus statistics
        knowledge_categories = {}
        for entry in knowledge_corpus.entries:
            cat = entry.category or "uncategorized"
            knowledge_categories[cat] = knowledge_categories.get(cat, 0) + 1
        
        application_categories = {}
        for entry in application_corpus.entries:
            cat = entry.category or "uncategorized"
            application_categories[cat] = application_categories.get(cat, 0) + 1
        
        print(f"\nKnowledge Categories: {knowledge_categories}")
        print(f"Application Categories: {application_categories}")
        
    except Exception as e:
        print(f"✗ Corpus loading failed: {e}")
        import traceback
        traceback.print_exc()

def main():
    """Run all demos."""
    print("RAGPlusSystem - Core Functionality Demo")
    print("This demo shows the system components without external dependencies")
    
    try:
        # Run demos
        knowledge_corpus, application_corpus = demo_data_models()
        demo_preprocessing()
        demo_prompt_building()
        demo_configuration()
        demo_corpus_loading()
        
        print("\n" + "=" * 60)
        print("🎉 DEMO COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        print("\nNext Steps:")
        print("1. Install dependencies: pip install -r requirements.txt")
        print("2. Set OpenAI API key: export OPENAI_API_KEY='your-key'")
        print("3. Run full system: python main.py --interactive")
        print("4. Try RAG+ mode: python main.py --query 'your question' --mode rag_plus")
        
    except Exception as e:
        print(f"\n❌ Demo failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()