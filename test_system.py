#!/usr/bin/env python3
"""Test script for the RAGPlusSystem components."""

import sys
import logging
from pathlib import Path

# Add the project root to Python path
sys.path.insert(0, str(Path(__file__).parent))

from rag_plus_system.utils.config_manager import ConfigManager
from rag_plus_system.utils.preprocess import load_knowledge_corpus, load_application_corpus
from rag_plus_system.utils.config_schema import validate_config_dict

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_configuration():
    """Test configuration loading and validation."""
    logger.info("Testing configuration management...")
    
    try:
        # Test config manager
        config_manager = ConfigManager("config.yaml")
        config = config_manager.load_config()
        
        logger.info(f"Loaded config with mode: {config.get('mode')}")
        logger.info(f"LLM type: {config_manager.get('llm.type')}")
        logger.info(f"Retriever type: {config_manager.get('retriever.type')}")
        
        # Test schema validation
        validated_config = validate_config_dict(config)
        logger.info("Configuration validation passed!")
        
        return True
        
    except Exception as e:
        logger.error(f"Configuration test failed: {e}")
        return False


def test_corpus_loading():
    """Test corpus loading and validation."""
    logger.info("Testing corpus loading...")
    
    try:
        # Load knowledge corpus
        knowledge_corpus = load_knowledge_corpus("data/knowledge_corpus.json")
        logger.info(f"Loaded {len(knowledge_corpus)} knowledge entries")
        
        # Print first entry
        if knowledge_corpus.entries:
            first_entry = knowledge_corpus.entries[0]
            logger.info(f"First knowledge entry: {first_entry.title}")
        
        # Load application corpus
        application_corpus = load_application_corpus("data/application_corpus.json")
        logger.info(f"Loaded {len(application_corpus)} application entries")
        
        # Print categories
        categories = application_corpus.get_categories()
        logger.info(f"Application categories: {categories}")
        
        return True
        
    except Exception as e:
        logger.error(f"Corpus loading test failed: {e}")
        return False


def test_data_models():
    """Test data model functionality."""
    logger.info("Testing data models...")
    
    try:
        from rag_plus_system.models.corpus_models import KnowledgeEntry, ApplicationEntry
        from rag_plus_system.models.retrieval_models import RetrievalResult, RetrievalContext
        
        # Test knowledge entry
        knowledge_entry = KnowledgeEntry(
            knowledge_id="test_concept",
            title="Test Concept",
            content="This is a test concept for validation.",
            category="test"
        )
        logger.info(f"Created knowledge entry: {knowledge_entry.title}")
        
        # Test application entry
        application_entry = ApplicationEntry(
            problem="What is 2 + 2?",
            rationale="2 + 2 = 4 by basic addition",
            options="a) 3, b) 4, c) 5, d) 6",
            correct="b",
            annotated_formula="add(2, 2)",
            category="arithmetic"
        )
        logger.info(f"Created application entry with category: {application_entry.category}")
        
        # Test retrieval result
        retrieval_result = RetrievalResult(
            content="Test content",
            score=0.85,
            metadata={"title": "Test", "category": "test"},
            source_type="knowledge"
        )
        logger.info(f"Created retrieval result with score: {retrieval_result.score}")
        
        return True
        
    except Exception as e:
        logger.error(f"Data model test failed: {e}")
        return False


def main():
    """Run all tests."""
    logger.info("Starting RAGPlusSystem component tests...")
    
    tests = [
        ("Configuration", test_configuration),
        ("Corpus Loading", test_corpus_loading),
        ("Data Models", test_data_models)
    ]
    
    results = []
    for test_name, test_func in tests:
        logger.info(f"\n{'='*50}")
        logger.info(f"Running {test_name} test...")
        result = test_func()
        results.append((test_name, result))
        logger.info(f"{test_name} test: {'PASSED' if result else 'FAILED'}")
    
    # Summary
    logger.info(f"\n{'='*50}")
    logger.info("Test Summary:")
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "✓ PASSED" if result else "✗ FAILED"
        logger.info(f"  {test_name}: {status}")
    
    logger.info(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        logger.info("All tests passed! 🎉")
        return 0
    else:
        logger.error("Some tests failed! ❌")
        return 1


if __name__ == "__main__":
    sys.exit(main())