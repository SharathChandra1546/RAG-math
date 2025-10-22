#!/usr/bin/env python3
"""
Setup script for RAGPlusSystem environment configuration.
"""

import os
import shutil
from pathlib import Path

def main():
    """Set up the environment configuration."""
    print("🔧 RAGPlusSystem Environment Setup")
    print("=" * 40)
    
    # Check if .env already exists
    env_file = Path(".env")
    env_example = Path(".env.example")
    
    if env_file.exists():
        print("✅ .env file already exists")
        overwrite = input("Do you want to overwrite it? (y/N): ").lower().strip()
        if overwrite != 'y':
            print("👍 Keeping existing .env file")
            return 0
    
    # Copy .env.example to .env
    if env_example.exists():
        shutil.copy(env_example, env_file)
        print(f"📋 Copied {env_example} to {env_file}")
    else:
        # Create basic .env file
        with open(env_file, 'w') as f:
            f.write("# RAGPlusSystem Environment Configuration\n")
            f.write("XAI_API_KEY=your-grok-api-key-here\n")
            f.write("GROK_MODEL=grok-beta\n")
            f.write("PIPELINE_MODE=rag_plus\n")
            f.write("RETRIEVER_TYPE=semantic\n")
            f.write("LOG_LEVEL=INFO\n")
        print(f"📝 Created basic {env_file}")
    
    # Prompt for API key
    print("\n🔑 API Key Setup")
    print("-" * 20)
    api_key = input("Enter your Grok API key (or press Enter to skip): ").strip()
    
    if api_key:
        # Update .env file with the API key
        with open(env_file, 'r') as f:
            content = f.read()
        
        content = content.replace("your-grok-api-key-here", api_key)
        
        with open(env_file, 'w') as f:
            f.write(content)
        
        print("✅ API key saved to .env file")
    else:
        print("⚠️  Remember to edit .env file and add your API key!")
    
    print("\n🎉 Environment setup complete!")
    print("\nNext steps:")
    print("1. Edit .env file if needed")
    print("2. Run: python run_app.py")
    print("3. Open http://localhost:8501 in your browser")
    
    return 0

if __name__ == "__main__":
    exit(main())