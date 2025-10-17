#!/usr/bin/env python3
"""
Streamlit Web Interface for RAGPlusSystem

This provides a user-friendly web interface for the RAG and RAG+ pipelines
with real-time query processing and detailed result visualization.
"""

import streamlit as st
import sys
import os
import json
import traceback
from pathlib import Path
from typing import Dict, Any, Optional

# Add current directory to path
sys.path.insert(0, os.path.abspath('.'))

# Import RAGPlusSystem components
try:
    from rag_plus_system.pipeline.rag_pipeline import RAGPipeline
    from rag_plus_system.pipeline.rag_plus_pipeline import RAGPlusPipeline
    from rag_plus_system.utils.config_manager import ConfigManager
    from rag_plus_system.utils.exceptions import RAGSystemError, ConfigurationError
except ImportError as e:
    st.error(f"Failed to import RAGPlusSystem components: {e}")
    st.stop()

# Page configuration
st.set_page_config(
    page_title="RAGPlusSystem Web Interface",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .pipeline-info {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .result-box {
        background-color: #ffffff;
        border: 1px solid #e0e0e0;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
    .error-box {
        background-color: #ffebee;
        border: 1px solid #f44336;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

def load_sample_queries() -> list:
    """Load sample queries for demonstration."""
    return [
        "What is simple interest?",
        "How do you calculate compound interest?",
        "What is banker's gain?",
        "Find the simple interest on Rs 1000 for 2 years at 5% per annum",
        "Calculate the compound interest on Rs 5000 for 3 years at 8% per annum",
        "What is the difference between simple and compound interest?"
    ]

def initialize_session_state():
    """Initialize Streamlit session state variables."""
    if 'pipeline' not in st.session_state:
        st.session_state.pipeline = None
    if 'pipeline_info' not in st.session_state:
        st.session_state.pipeline_info = None
    if 'query_history' not in st.session_state:
        st.session_state.query_history = []

def create_pipeline(config_path: Optional[str] = None, mode: str = "rag_plus") -> tuple:
    """Create and initialize pipeline with error handling."""
    try:
        # Load configuration
        config_manager = ConfigManager(config_path)
        config = config_manager.load_config()
        
        # Override mode
        config['mode'] = mode
        
        # Create pipeline
        if mode == 'rag':
            pipeline = RAGPipeline(config)
        else:
            pipeline = RAGPlusPipeline(config)
        
        # Initialize pipeline
        pipeline.initialize()
        
        return pipeline, None
        
    except Exception as e:
        return None, str(e)

def display_pipeline_info(pipeline):
    """Display pipeline information in sidebar."""
    if pipeline:
        info = pipeline.get_pipeline_info()
        
        st.sidebar.markdown("### 🔧 Pipeline Configuration")
        st.sidebar.markdown(f"**Type:** {info.get('pipeline_type', 'N/A')}")
        st.sidebar.markdown(f"**Mode:** {info.get('mode', 'N/A')}")
        st.sidebar.markdown(f"**Retriever:** {info.get('retriever_type', 'N/A')}")
        st.sidebar.markdown(f"**LLM:** {info.get('llm_type', 'N/A')}")
        
        return info
    return None

def display_corpus_stats():
    """Display corpus statistics."""
    try:
        # Load corpus files
        with open('data/knowledge_corpus.json', 'r', encoding='utf-8') as f:
            knowledge_data = json.load(f)
        
        with open('data/application_corpus.json', 'r', encoding='utf-8') as f:
            application_data = json.load(f)
        
        st.sidebar.markdown("### 📊 Corpus Statistics")
        st.sidebar.markdown(f"**Knowledge Entries:** {len(knowledge_data)}")
        st.sidebar.markdown(f"**Application Entries:** {len(application_data)}")
        
        # Show categories
        knowledge_categories = set(entry.get('category', 'unknown') for entry in knowledge_data)
        app_categories = set(entry.get('category', 'unknown') for entry in application_data)
        
        st.sidebar.markdown(f"**Knowledge Categories:** {', '.join(knowledge_categories)}")
        st.sidebar.markdown(f"**Application Categories:** {', '.join(app_categories)}")
        
    except Exception as e:
        st.sidebar.error(f"Failed to load corpus stats: {e}")

def process_query(pipeline, query: str, detailed: bool = False) -> Dict[str, Any]:
    """Process a query and return results."""
    try:
        if detailed and hasattr(pipeline, 'run_with_details'):
            result = pipeline.run_with_details(query)
            return {
                'success': True,
                'response': result['response'],
                'details': result,
                'error': None
            }
        else:
            response = pipeline.run(query)
            return {
                'success': True,
                'response': response,
                'details': None,
                'error': None
            }
    except Exception as e:
        return {
            'success': False,
            'response': None,
            'details': None,
            'error': str(e)
        }

def main():
    """Main Streamlit application."""
    initialize_session_state()
    
    # Header
    st.markdown('<h1 class="main-header">🔍 RAGPlusSystem Web Interface</h1>', unsafe_allow_html=True)
    
    # Sidebar configuration
    st.sidebar.title("⚙️ Configuration")
    
    # Pipeline mode selection
    mode = st.sidebar.selectbox(
        "Pipeline Mode",
        ["rag_plus", "rag"],
        help="RAG: Knowledge only, RAG+: Knowledge + Applications"
    )
    
    # Configuration file selection
    config_options = ["Default (config.yaml)", "Demo (demo_config.yaml)"]
    config_choice = st.sidebar.selectbox("Configuration", config_options)
    config_path = "demo_config.yaml" if "Demo" in config_choice else None
    
    # API Key input
    api_key = st.sidebar.text_input(
        "OpenAI API Key",
        type="password",
        help="Required for actual LLM queries"
    )
    
    # Initialize pipeline button
    if st.sidebar.button("🚀 Initialize Pipeline"):
        with st.spinner("Initializing pipeline..."):
            # Set API key if provided
            if api_key:
                os.environ['OPENAI_API_KEY'] = api_key
            
            pipeline, error = create_pipeline(config_path, mode)
            
            if pipeline:
                st.session_state.pipeline = pipeline
                st.session_state.pipeline_info = display_pipeline_info(pipeline)
                st.sidebar.success("✅ Pipeline initialized successfully!")
            else:
                st.sidebar.error(f"❌ Pipeline initialization failed: {error}")
    
    # Display pipeline info and corpus stats
    if st.session_state.pipeline:
        display_pipeline_info(st.session_state.pipeline)
    
    display_corpus_stats()
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("### 💬 Query Interface")
        
        # Sample queries
        sample_queries = load_sample_queries()
        selected_sample = st.selectbox(
            "Select a sample query (optional)",
            [""] + sample_queries,
            help="Choose a pre-defined query or enter your own below"
        )
        
        # Query input
        query = st.text_area(
            "Enter your query:",
            value=selected_sample,
            height=100,
            help="Ask questions about financial mathematics concepts or calculations"
        )
        
        # Query options
        col_opt1, col_opt2 = st.columns(2)
        with col_opt1:
            detailed_results = st.checkbox("Show detailed results", value=True)
        with col_opt2:
            auto_clear = st.checkbox("Auto-clear after query", value=False)
        
        # Process query button
        if st.button("🔍 Process Query", disabled=not st.session_state.pipeline or not query.strip()):
            if not st.session_state.pipeline:
                st.error("Please initialize the pipeline first!")
            elif not query.strip():
                st.error("Please enter a query!")
            else:
                with st.spinner("Processing query..."):
                    result = process_query(st.session_state.pipeline, query.strip(), detailed_results)
                    
                    # Add to history
                    import datetime
                    st.session_state.query_history.append({
                        'query': query.strip(),
                        'result': result,
                        'timestamp': str(datetime.datetime.now())
                    })
                    
                    # Display results
                    if result['success']:
                        st.markdown("### ✅ Response")
                        st.markdown(f'<div class="result-box">{result["response"]}</div>', unsafe_allow_html=True)
                        
                        # Show detailed results if available
                        if detailed_results and result['details']:
                            details = result['details']
                            
                            st.markdown("### 📊 Detailed Results")
                            
                            # Create tabs for different detail sections
                            tab1, tab2, tab3 = st.tabs(["Retrieval Results", "Prompt Stats", "Raw Data"])
                            
                            with tab1:
                                col_k, col_a = st.columns(2)
                                
                                with col_k:
                                    st.markdown("**Knowledge Results:**")
                                    knowledge_results = details.get('knowledge_results', [])
                                    for i, result in enumerate(knowledge_results[:3]):
                                        with st.expander(f"Knowledge {i+1} (Score: {result.get('score', 0):.3f})"):
                                            st.write(result.get('content', 'No content'))
                                
                                with col_a:
                                    st.markdown("**Application Results:**")
                                    app_results = details.get('application_results', [])
                                    for i, result in enumerate(app_results[:3]):
                                        with st.expander(f"Application {i+1} (Score: {result.get('score', 0):.3f})"):
                                            st.write(result.get('content', 'No content'))
                            
                            with tab2:
                                if 'prompt_stats' in details:
                                    stats = details['prompt_stats']
                                    st.json(stats)
                                else:
                                    st.info("No prompt statistics available")
                            
                            with tab3:
                                st.json(details)
                    
                    else:
                        st.markdown("### ❌ Error")
                        st.markdown(f'<div class="error-box">{result["error"]}</div>', unsafe_allow_html=True)
                    
                    # Clear query if auto-clear is enabled
                    if auto_clear:
                        st.rerun()
    
    with col2:
        st.markdown("### 📚 System Information")
        
        # System status
        if st.session_state.pipeline:
            st.success("🟢 Pipeline Active")
        else:
            st.warning("🟡 Pipeline Not Initialized")
        
        # Quick stats
        if st.session_state.query_history:
            st.metric("Queries Processed", len(st.session_state.query_history))
            
            # Recent queries
            st.markdown("**Recent Queries:**")
            for i, item in enumerate(reversed(st.session_state.query_history[-5:])):
                status = "✅" if item['result']['success'] else "❌"
                query_preview = item['query'][:30] + "..." if len(item['query']) > 30 else item['query']
                st.text(f"{status} {query_preview}")
        
        # Clear history button
        if st.button("🗑️ Clear History"):
            st.session_state.query_history = []
            st.rerun()
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666;">
        <p>RAGPlusSystem v1.0.0 | Built with Streamlit</p>
        <p>🔄 Dual Pipeline Architecture | 🎯 Strict Context Control | 🔌 Modular Design</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()