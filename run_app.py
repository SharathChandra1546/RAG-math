#!/usr/bin/env python3
"""
Simple launcher for the RAGPlusSystem Streamlit app.
"""

import subprocess
import sys
import os
from pathlib import Path

def check_env_setup():
    """Check if environment is properly set up."""
    env_file = Path(".env")
    env_example = Path(".env.example")
    
    if not env_file.exists():
        if env_example.exists():
            print("⚠️  No .env file found!")
            print("📋 Please copy .env.example to .env and fill in your API key:")
            print(f"   cp {env_example} {env_file}")
            print("   # Then edit .env with your XAI_API_KEY")
            return False
        else:
            print("⚠️  No .env file or .env.example found!")
            print("📝 Please create a .env file with your XAI_API_KEY")
            return False
    
    # Load environment variables
    try:
        from dotenv import load_dotenv
        load_dotenv(env_file)
    except ImportError:
        print("⚠️  python-dotenv not installed. Install with: pip install python-dotenv")
        return False
    
    # Check if API key is set
    if not os.getenv("XAI_API_KEY"):
        print("❌ XAI_API_KEY not found in .env file!")
        print("📝 Please add your Grok API key to the .env file:")
        print("   XAI_API_KEY=your-grok-api-key-here")
        return False
    
    print("✅ Environment configuration looks good!")
    return True

def main():
    """Launch the Streamlit app."""
    print("🚀 Starting RAGPlusSystem Web Interface...")
    print("-" * 50)
    
    # Check environment setup
    if not check_env_setup():
        print("\n❌ Environment setup incomplete. Please fix the issues above.")
        return 1
    
    # Get Streamlit configuration from environment
    try:
        from dotenv import load_dotenv
        load_dotenv()
        port = os.getenv("STREAMLIT_PORT", "8501")
        host = os.getenv("STREAMLIT_HOST", "localhost")
    except ImportError:
        port = "8501"
        host = "localhost"
    
    print(f"🌐 Starting app on http://{host}:{port}")
    print("📝 Environment variables loaded from .env file")
    print("-" * 50)
    
    try:
        # Run streamlit
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", "streamlit_app.py",
            "--server.port", port,
            "--server.address", host,
            "--browser.gatherUsageStats", "false"
        ])
    except KeyboardInterrupt:
        print("\n👋 Shutting down the app...")
    except Exception as e:
        print(f"❌ Error running the app: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())