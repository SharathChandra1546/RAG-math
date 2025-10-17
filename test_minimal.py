#!/usr/bin/env python3
"""Minimal test to verify basic functionality."""

def test_data_models():
    """Test data models directly."""
    import sys
    import os
    sys.path.insert(0, os.path.abspath('.'))
    
    try:
        from rag_plus_system.utils.data_models import KnowledgeEntry, ApplicationEntry
        
        # Test knowledge entry
        knowledge = KnowledgeEntry(
            knowledge_id="test_id",
            title="Test Title",
            content="Test content",
            category="test"
        )
        
        print("✓ KnowledgeEntry created successfully")
        print(f"  Title: {knowledge.title}")
        print(f"  Searchable text: {knowledge.get_searchable_text()}")
        
        # Test application entry
        application = ApplicationEntry(
            problem="Test problem",
            rationale="Test rationale", 
            options="a) 1, b) 2",
            correct="a",
            annotated_formula="test_formula",
            category="test"
        )
        
        print("✓ ApplicationEntry created successfully")
        print(f"  Problem: {application.problem}")
        print(f"  Category: {application.category}")
        
        return True
    except Exception as e:
        print(f"✗ Data models test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_config_schema():
    """Test configuration schema."""
    try:
        from rag_plus_system.utils.config_schema import RAGSystemConfig, LLMConfig, RetrieverConfig
        
        # Test LLM config
        llm_config = LLMConfig(
            type="openai",
            model_name="gpt-4-turbo",
            api_key="test_key"
        )
        
        print("✓ LLMConfig created successfully")
        print(f"  Type: {llm_config.type}")
        print(f"  Model: {llm_config.model_name}")
        
        # Test retriever config
        retriever_config = RetrieverConfig(
            type="semantic",
            model_name="all-MiniLM-L6-v2"
        )
        
        print("✓ RetrieverConfig created successfully")
        print(f"  Type: {retriever_config.type}")
        print(f"  Model: {retriever_config.model_name}")
        
        return True
    except Exception as e:
        print(f"✗ Config schema test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_preprocess():
    """Test preprocessing utilities."""
    try:
        from rag_plus_system.utils.preprocess import preprocess_text, extract_keywords
        
        text = "This is a TEST with Multiple   Spaces and Keywords!"
        processed = preprocess_text(text)
        keywords = extract_keywords(text)
        
        print("✓ Preprocessing works")
        print(f"  Original: '{text}'")
        print(f"  Processed: '{processed}'")
        print(f"  Keywords: {keywords}")
        
        return True
    except Exception as e:
        print(f"✗ Preprocessing test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run minimal tests."""
    print("RAGPlusSystem - Minimal Test")
    print("=" * 40)
    
    tests = [
        ("Data Models", test_data_models),
        ("Config Schema", test_config_schema), 
        ("Preprocessing", test_preprocess)
    ]
    
    passed = 0
    
    for name, test_func in tests:
        print(f"\nTesting {name}:")
        print("-" * 20)
        if test_func():
            passed += 1
            print(f"✓ {name} passed")
        else:
            print(f"✗ {name} failed")
    
    print("\n" + "=" * 40)
    print(f"Results: {passed}/{len(tests)} tests passed")
    
    if passed == len(tests):
        print("🎉 All minimal tests passed!")
    else:
        print("❌ Some tests failed")

if __name__ == "__main__":
    main()