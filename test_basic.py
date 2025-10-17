#!/usr/bin/env python3
"""Basic test script to verify core functionality without external dependencies."""

import sys
import os
sys.path.insert(0, os.path.abspath('.'))

def test_config_manager():
    """Test configuration manager."""
    try:
        from rag_plus_system.utils.config_manager import ConfigManager
        
        # Test with default config
        config_manager = ConfigManager()
        default_config = config_manager.get_default_config()
        
        print("✓ ConfigManager works")
        print(f"  Default LLM type: {default_config['llm']['type']}")
        print(f"  Default retriever: {default_config['retriever']['type']}")
        return True
    except Exception as e:
        print(f"✗ ConfigManager failed: {e}")
        return False

def test_data_models():
    """Test data models."""
    try:
        from rag_plus_system.utils.data_models import KnowledgeEntry, ApplicationEntry
        
        # Test knowledge entry
        knowledge = KnowledgeEntry(
            knowledge_id="test_id",
            title="Test Title",
            content="Test content",
            category="test"
        )
        
        # Test application entry
        application = ApplicationEntry(
            problem="Test problem",
            rationale="Test rationale", 
            options="a) 1, b) 2",
            correct="a",
            annotated_formula="test_formula",
            category="test"
        )
        
        print("✓ Data models work")
        print(f"  Knowledge searchable text: {knowledge.get_searchable_text()[:50]}...")
        print(f"  Application searchable text: {application.get_searchable_text()[:50]}...")
        return True
    except Exception as e:
        print(f"✗ Data models failed: {e}")
        return False

def test_preprocess():
    """Test preprocessing utilities."""
    try:
        from rag_plus_system.utils.preprocess import preprocess_text, extract_keywords
        
        text = "This is a TEST with Multiple   Spaces"
        processed = preprocess_text(text)
        keywords = extract_keywords(text)
        
        print("✓ Preprocessing works")
        print(f"  Original: '{text}'")
        print(f"  Processed: '{processed}'")
        print(f"  Keywords: {keywords}")
        return True
    except Exception as e:
        print(f"✗ Preprocessing failed: {e}")
        return False

def test_prompt_builder():
    """Test prompt builder."""
    try:
        from rag_plus_system.utils.prompt_builder import PromptBuilder
        
        builder = PromptBuilder()
        
        # Test RAG prompt
        knowledge_results = [
            {
                "content": "Test knowledge content",
                "score": 0.95,
                "metadata": {"original_doc": {"title": "Test"}}
            }
        ]
        
        prompt = builder.build_rag_prompt("What is a test?", knowledge_results)
        stats = builder.get_prompt_stats(prompt)
        
        print("✓ Prompt builder works")
        print(f"  Prompt length: {stats['total_length']} chars")
        print(f"  Has knowledge context: {stats['has_knowledge_context']}")
        return True
    except Exception as e:
        print(f"✗ Prompt builder failed: {e}")
        return False

def test_corpus_loading():
    """Test corpus loading."""
    try:
        from rag_plus_system.utils.preprocess import load_corpus
        
        # Test loading knowledge corpus
        knowledge_corpus = load_corpus("data/knowledge_corpus.json", "knowledge")
        application_corpus = load_corpus("data/application_corpus.json", "application")
        
        print("✓ Corpus loading works")
        print(f"  Knowledge entries: {len(knowledge_corpus.entries)}")
        print(f"  Application entries: {len(application_corpus.entries)}")
        
        # Test first entries
        if knowledge_corpus.entries:
            first_knowledge = knowledge_corpus.entries[0]
            print(f"  First knowledge: {first_knowledge.title}")
        
        if application_corpus.entries:
            first_app = application_corpus.entries[0]
            print(f"  First application: {first_app.problem[:50]}...")
        
        return True
    except Exception as e:
        print(f"✗ Corpus loading failed: {e}")
        return False

def main():
    """Run all tests."""
    print("RAGPlusSystem - Basic Functionality Test")
    print("=" * 50)
    
    tests = [
        test_config_manager,
        test_data_models,
        test_preprocess,
        test_prompt_builder,
        test_corpus_loading
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        print()
        if test():
            passed += 1
    
    print()
    print("=" * 50)
    print(f"Test Results: {passed}/{total} passed")
    
    if passed == total:
        print("🎉 All basic tests passed!")
        return 0
    else:
        print("❌ Some tests failed")
        return 1

if __name__ == "__main__":
    sys.exit(main())