#!/usr/bin/env python3
"""
Quick demo of RAGPlusSystem core functionality without external dependencies.
This demonstrates the system architecture and data loading capabilities.
"""

import sys
import os
import json
from pathlib import Path

# Add current directory to path
sys.path.insert(0, os.path.abspath('.'))

def demo_data_loading():
    """Demonstrate corpus data loading."""
    print("=== RAGPlusSystem Data Loading Demo ===\n")
    
    # Load knowledge corpus
    try:
        with open('data/knowledge_corpus.json', 'r', encoding='utf-8') as f:
            knowledge_data = json.load(f)
        
        print(f"✓ Knowledge Corpus: {len(knowledge_data)} entries loaded")
        
        # Show first entry
        if knowledge_data:
            first_entry = knowledge_data[0]
            print(f"  Sample: {first_entry.get('title', 'N/A')}")
            print(f"  Content: {first_entry.get('content', 'N/A')[:100]}...")
        
    except Exception as e:
        print(f"✗ Knowledge corpus loading failed: {e}")
    
    # Load application corpus
    try:
        with open('data/application_corpus.json', 'r', encoding='utf-8') as f:
            application_data = json.load(f)
        
        print(f"\n✓ Application Corpus: {len(application_data)} entries loaded")
        
        # Show first entry
        if application_data:
            first_entry = application_data[0]
            print(f"  Sample: {first_entry.get('problem', 'N/A')[:80]}...")
            print(f"  Category: {first_entry.get('category', 'N/A')}")
        
    except Exception as e:
        print(f"✗ Application corpus loading failed: {e}")

def demo_config_structure():
    """Demonstrate configuration structure."""
    print("\n=== Configuration Structure Demo ===\n")
    
    try:
        with open('config.yaml', 'r', encoding='utf-8') as f:
            import yaml
            config = yaml.safe_load(f)
        
        print("✓ Configuration loaded successfully")
        print(f"  LLM Type: {config.get('llm', {}).get('type', 'N/A')}")
        print(f"  Retriever Type: {config.get('retriever', {}).get('type', 'N/A')}")
        print(f"  Mode: {config.get('mode', 'N/A')}")
        
    except Exception as e:
        print(f"✗ Configuration loading failed: {e}")

def demo_package_structure():
    """Demonstrate package structure."""
    print("\n=== Package Structure Demo ===\n")
    
    # Check main package
    package_path = Path('rag_plus_system')
    if package_path.exists():
        print("✓ Main package structure:")
        
        for item in package_path.iterdir():
            if item.is_dir() and not item.name.startswith('__'):
                print(f"  📁 {item.name}/")
                # Show files in subdirectory
                for subitem in item.iterdir():
                    if subitem.is_file() and subitem.suffix == '.py':
                        print(f"    📄 {subitem.name}")
            elif item.is_file() and item.suffix == '.py':
                print(f"  📄 {item.name}")
    else:
        print("✗ Package directory not found")

def demo_system_capabilities():
    """Demonstrate system capabilities."""
    print("\n=== System Capabilities Demo ===\n")
    
    capabilities = [
        "🔄 Dual Pipeline Architecture (RAG + RAG+)",
        "🔌 Pluggable Retrievers (BM25, Semantic)",
        "🤖 Multiple LLM Providers (OpenAI, planned: HuggingFace)",
        "⚙️ YAML-based Configuration",
        "📊 Batch Processing Support",
        "🎯 Strict Context Control",
        "📝 Comprehensive Logging",
        "🔍 Interactive CLI Mode"
    ]
    
    print("System Features:")
    for capability in capabilities:
        print(f"  {capability}")

def main():
    """Run the quick demo."""
    print("RAGPlusSystem - Quick Demo")
    print("=" * 50)
    
    demo_data_loading()
    demo_config_structure()
    demo_package_structure()
    demo_system_capabilities()
    
    print("\n" + "=" * 50)
    print("Demo completed! 🎉")
    print("\nTo run the full system:")
    print("1. Set OPENAI_API_KEY environment variable")
    print("2. Run: python main.py --interactive")
    print("3. Or try: python main.py --query 'What is simple interest?'")

if __name__ == "__main__":
    main()