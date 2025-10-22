"""
Beautiful Streamlit Web Interface for RAGPlusSystem with Grok API
"""

import streamlit as st
import os
import sys
import json
import time
from pathlib import Path
from typing import Dict, Any, Optional

# Add project root to path
sys.path.insert(0, os.path.abspath('.'))

# Import RAG system components
try:
    from rag_plus_system.pipeline.rag_pipeline import RAGPipeline
    from rag_plus_system.pipeline.rag_plus_pipeline import RAGPlusPipeline
    from rag_plus_system.utils.exceptions import RAGSystemError
    from rag_plus_system.utils.env_config import EnvConfig
except ImportError as e:
    st.error(f"Failed to import RAG system components: {e}")
    st.stop()

# Page configuration
st.set_page_config(
    page_title="RAGPlusSystem with Grok",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'Get Help': 'https://github.com/your-repo/ragplussystem',
        'Report a bug': 'https://github.com/your-repo/ragplussystem/issues',
        'About': "RAGPlusSystem - Intelligent Q&A with Grok API"
    }
)

# Custom CSS for beautiful styling
st.markdown("""
<style>
    /* Main theme colors */
    :root {
        --primary-color: #1f77b4;
        --secondary-color: #ff7f0e;
        --success-color: #2ca02c;
        --warning-color: #d62728;
        --background-color: #f8f9fa;
        --text-color: #212529;
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Custom header styling */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 10px;
        margin-bottom: 2rem;
        text-align: center;
        color: white;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    
    .main-header h1 {
        margin: 0;
        font-size: 2.5rem;
        font-weight: 700;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }
    
    .main-header p {
        margin: 0.5rem 0 0 0;
        font-size: 1.2rem;
        opacity: 0.9;
    }
    
    /* Chat container styling */
    .chat-container {
        background: white;
        border-radius: 10px;
        padding: 1.5rem;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
        margin-bottom: 1rem;
    }
    
    /* Message styling */
    .user-message {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem;
        border-radius: 15px 15px 5px 15px;
        margin: 1rem 0;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
    }
    
    .assistant-message {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
        padding: 1rem;
        border-radius: 15px 15px 15px 5px;
        margin: 1rem 0;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
    }
    
    /* Sidebar styling */
    .sidebar-content {
        background: white;
        border-radius: 10px;
        padding: 1rem;
        margin-bottom: 1rem;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
    }
    
    /* Status indicators */
    .status-success {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        display: inline-block;
        font-weight: 600;
        margin: 0.5rem 0;
    }
    
    .status-error {
        background: linear-gradient(135deg, #ff416c 0%, #ff4b2b 100%);
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        display: inline-block;
        font-weight: 600;
        margin: 0.5rem 0;
    }
    
    .status-warning {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        display: inline-block;
        font-weight: 600;
        margin: 0.5rem 0;
    }
    
    /* Feature cards */
    .feature-card {
        background: white;
        border-radius: 10px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        border-left: 4px solid #667eea;
        transition: transform 0.2s ease;
    }
    
    .feature-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(0, 0, 0, 0.15);
    }
    
    /* Metrics styling */
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
        margin: 0.5rem 0;
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 25px;
        padding: 0.5rem 2rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.2);
    }
    
    /* Input styling */
    .stTextInput > div > div > input {
        border-radius: 10px;
        border: 2px solid #e9ecef;
        padding: 0.75rem;
    }
    
    .stTextInput > div > div > input:focus {
        border-color: #667eea;
        box-shadow: 0 0 0 0.2rem rgba(102, 126, 234, 0.25);
    }
    
    /* Loading animation */
    .loading-spinner {
        display: inline-block;
        width: 20px;
        height: 20px;
        border: 3px solid #f3f3f3;
        border-top: 3px solid #667eea;
        border-radius: 50%;
        animation: spin 1s linear infinite;
    }
    
    @keyframes spin {
        0% { transform: rotate(0deg); }
        100% { transform: rotate(360deg); }
    }
</style>
""", unsafe_allow_html=True)

def create_pipeline(mode: str = "rag_plus") -> tuple[Optional[Any], Optional[str]]:
    """Create and initialize the RAG pipeline."""
    try:
        # Initialize environment configuration
        env_config = EnvConfig()
        
        # Check if required environment variables are set
        if not env_config.validate_required_vars():
            return None, "Required environment variables not set. Please check your .env file."
        
        # Get base configuration from environment
        config = env_config.get_full_config()
        
        # Override with Streamlit session state values if available
        if "model_name" in st.session_state:
            config["llm"]["model_name"] = st.session_state["model_name"]
        if "max_tokens" in st.session_state:
            config["llm"]["max_tokens"] = st.session_state["max_tokens"]
        if "temperature" in st.session_state:
            config["llm"]["temperature"] = st.session_state["temperature"]
        if "retriever_type" in st.session_state:
            config["retriever"]["type"] = st.session_state["retriever_type"]
        if "top_k_knowledge" in st.session_state:
            config["retriever"]["top_k_knowledge"] = st.session_state["top_k_knowledge"]
        if "top_k_application" in st.session_state:
            config["retriever"]["top_k_application"] = st.session_state["top_k_application"]
        
        # Set the pipeline mode
        config["mode"] = mode
        
        # Create pipeline based on mode
        if mode == "rag":
            pipeline = RAGPipeline(config)
        else:
            pipeline = RAGPlusPipeline(config)
        
        # Initialize pipeline
        pipeline.initialize()
        
        return pipeline, None
        
    except Exception as e:
        return None, str(e)

def display_header():
    """Display the main header."""
    st.markdown("""
    <div class="main-header">
        <h1>🤖 RAGPlusSystem</h1>
        <p>Intelligent Q&A powered by Grok API</p>
    </div>
    """, unsafe_allow_html=True)

def display_sidebar():
    """Display the sidebar with configuration options."""
    st.sidebar.markdown("""
    <div class="sidebar-content">
        <h2>⚙️ Configuration</h2>
    </div>
    """, unsafe_allow_html=True)
    
    # Environment status
    env_config = EnvConfig()
    env_status = env_config.get_env_status()
    
    # API Key status
    if env_status["xai_api_key_set"]:
        st.sidebar.markdown('<div class="status-success">✅ API Key Configured</div>', unsafe_allow_html=True)
    else:
        st.sidebar.markdown('<div class="status-error">❌ API Key Missing</div>', unsafe_allow_html=True)
        st.sidebar.info("Set XAI_API_KEY in your .env file")
    
    # Environment file status
    if env_status["env_file_exists"]:
        st.sidebar.markdown('<div class="status-success">✅ .env File Found</div>', unsafe_allow_html=True)
    else:
        st.sidebar.markdown('<div class="status-warning">⚠️ No .env File</div>', unsafe_allow_html=True)
        st.sidebar.info("Create .env file from .env.example")
    
    # Model Configuration
    st.sidebar.markdown("### 🤖 Grok Model")
    model_name = st.sidebar.selectbox(
        "Model",
        ["grok-beta", "grok-vision-beta"],
        index=0,
        key="model_name"
    )
    
    # Pipeline Mode
    st.sidebar.markdown("### 🔄 Pipeline Mode")
    mode = st.sidebar.radio(
        "Mode",
        ["rag", "rag_plus"],
        index=1,
        help="RAG: Knowledge only, RAG+: Knowledge + Applications"
    )
    
    # Retriever Configuration
    st.sidebar.markdown("### 🔍 Retriever Settings")
    retriever_type = st.sidebar.selectbox(
        "Retriever Type",
        ["semantic", "bm25"],
        index=0,
        key="retriever_type"
    )
    
    top_k_knowledge = st.sidebar.slider(
        "Knowledge Results",
        min_value=1,
        max_value=10,
        value=3,
        key="top_k_knowledge"
    )
    
    if mode == "rag_plus":
        top_k_application = st.sidebar.slider(
            "Application Results",
            min_value=1,
            max_value=5,
            value=2,
            key="top_k_application"
        )
    
    # LLM Parameters
    st.sidebar.markdown("### 🎛️ Generation Settings")
    max_tokens = st.sidebar.slider(
        "Max Tokens",
        min_value=100,
        max_value=2000,
        value=1000,
        step=100,
        key="max_tokens"
    )
    
    temperature = st.sidebar.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=0.1,
        step=0.1,
        key="temperature"
    )
    
    return mode

def display_features():
    """Display system features."""
    st.markdown("### ✨ Features")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="feature-card">
            <h4>🔄 Dual Pipeline</h4>
            <p>RAG and RAG+ modes for different use cases</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="feature-card">
            <h4>🤖 Grok Integration</h4>
            <p>Powered by xAI's advanced Grok models</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="feature-card">
            <h4>🎯 Context Control</h4>
            <p>Strict adherence to retrieved information</p>
        </div>
        """, unsafe_allow_html=True)

def display_chat_interface(mode: str):
    """Display the main chat interface."""
    st.markdown("### 💬 Chat Interface")
    
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Display chat messages
    chat_container = st.container()
    
    with chat_container:
        for message in st.session_state.messages:
            if message["role"] == "user":
                st.markdown(f"""
                <div class="user-message">
                    <strong>You:</strong> {message["content"]}
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="assistant-message">
                    <strong>Assistant:</strong> {message["content"]}
                </div>
                """, unsafe_allow_html=True)
    
    # Chat input
    query = st.chat_input("Ask me anything about finance and mathematics...")
    
    if query:
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": query})
        
        # Display user message
        st.markdown(f"""
        <div class="user-message">
            <strong>You:</strong> {query}
        </div>
        """, unsafe_allow_html=True)
        
        # Process query
        with st.spinner("🤖 Thinking..."):
            pipeline, error = create_pipeline(mode)
            
            if error:
                response = f"❌ Error: {error}"
                st.error(response)
            else:
                try:
                    response = pipeline.run(query)
                    
                    # Display assistant response
                    st.markdown(f"""
                    <div class="assistant-message">
                        <strong>Assistant:</strong> {response}
                    </div>
                    """, unsafe_allow_html=True)
                    
                except Exception as e:
                    response = f"❌ Error processing query: {str(e)}"
                    st.error(response)
        
        # Add assistant response to chat history
        st.session_state.messages.append({"role": "assistant", "content": response})
        
        # Rerun to update the display
        st.rerun()

def display_sample_queries():
    """Display sample queries for users to try."""
    st.markdown("### 💡 Sample Queries")
    
    sample_queries = [
        "What is simple interest and how is it calculated?",
        "Explain the difference between simple and compound interest",
        "How do you calculate banker's gain?",
        "What is the present worth of money?",
        "Calculate compound interest on Rs 1000 for 2 years at 5%"
    ]
    
    cols = st.columns(2)
    
    for i, query in enumerate(sample_queries):
        col = cols[i % 2]
        with col:
            if st.button(f"💬 {query}", key=f"sample_{i}"):
                st.session_state.messages.append({"role": "user", "content": query})
                st.rerun()

def display_system_status():
    """Display system status and metrics."""
    st.markdown("### 📊 System Status")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
        <div class="metric-card">
            <h3>🤖</h3>
            <p>Grok API</p>
            <small>Ready</small>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-card">
            <h3>📚</h3>
            <p>Knowledge</p>
            <small>5 Entries</small>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="metric-card">
            <h3>💼</h3>
            <p>Applications</p>
            <small>5 Examples</small>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown("""
        <div class="metric-card">
            <h3>💬</h3>
            <p>Messages</p>
            <small>{} Total</small>
        </div>
        """.format(len(st.session_state.get("messages", []))), unsafe_allow_html=True)

def main():
    """Main application function."""
    # Display header
    display_header()
    
    # Display sidebar and get mode
    mode = display_sidebar()
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Chat interface
        display_chat_interface(mode)
        
        # Sample queries
        display_sample_queries()
    
    with col2:
        # System status
        display_system_status()
        
        # Features
        display_features()
        
        # Clear chat button
        if st.button("🗑️ Clear Chat", type="secondary"):
            st.session_state.messages = []
            st.rerun()
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #6c757d; padding: 1rem;">
        <p>🤖 RAGPlusSystem with Grok API | Built with ❤️ using Streamlit</p>
        <p><small>Set your XAI_API_KEY environment variable to get started</small></p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()