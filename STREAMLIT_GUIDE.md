# 🌟 RAGPlusSystem Web Interface Guide

## 🚀 Getting Started

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Set Up Environment Variables
```bash
# Copy the example environment file
cp .env.example .env

# Edit .env file and add your API key
# XAI_API_KEY=your-grok-api-key-here
```

**Or manually create .env file:**
```bash
# Create .env file with your configuration
echo "XAI_API_KEY=your-grok-api-key-here" > .env
echo "GROK_MODEL=grok-beta" >> .env
echo "PIPELINE_MODE=rag_plus" >> .env
```

### 3. Launch the App
```bash
# Easy way
python run_app.py

# Or directly
streamlit run streamlit_app.py
```

### 4. Open Your Browser
Navigate to `http://localhost:8501`

## ✨ Features

### 🎨 Beautiful Interface
- **Modern Design**: Gradient backgrounds and smooth animations
- **Responsive Layout**: Works on desktop and mobile
- **Dark Theme**: Easy on the eyes
- **Interactive Elements**: Hover effects and smooth transitions

### 🤖 Smart Configuration
- **Model Selection**: Choose between grok-beta and grok-vision-beta
- **Pipeline Modes**: Switch between RAG and RAG+ modes
- **Retriever Options**: Semantic or BM25 retrieval
- **Parameter Tuning**: Adjust temperature, max tokens, and result counts

### 💬 Chat Interface
- **Real-time Chat**: Instant responses from Grok API
- **Message History**: Keep track of your conversation
- **Sample Queries**: Quick-start with pre-made questions
- **Clear Chat**: Start fresh anytime

### 📊 System Monitoring
- **API Status**: Real-time connection status
- **Corpus Info**: Knowledge and application entry counts
- **Message Counter**: Track your usage
- **Configuration Display**: See current settings at a glance

## 🎯 Usage Tips

### Best Practices
1. **Start Simple**: Try the sample queries first
2. **Be Specific**: More detailed questions get better answers
3. **Use RAG+ Mode**: For practical examples and calculations
4. **Adjust Temperature**: Lower for factual, higher for creative responses

### Sample Queries to Try
- "What is simple interest and how is it calculated?"
- "Explain compound interest with an example"
- "Calculate banker's gain on Rs 1000 for 2 years at 8%"
- "What's the difference between present value and future value?"
- "How do you calculate effective annual rate?"

### Configuration Recommendations

**For Factual Q&A:**
- Model: grok-beta
- Mode: RAG+
- Temperature: 0.1
- Max Tokens: 500-1000

**For Creative Explanations:**
- Model: grok-vision-beta
- Mode: RAG+
- Temperature: 0.3-0.5
- Max Tokens: 1000-1500

## 🛠️ Troubleshooting

### Common Issues

**❌ "XAI_API_KEY environment variable not set"**
- Solution: Create .env file and add your Grok API key
- Check that .env file exists and contains: `XAI_API_KEY=your-key-here`

**❌ "Failed to initialize pipeline"**
- Check your internet connection
- Verify your API key is valid
- Ensure corpus files exist in the `data/` directory

**❌ "Connection timeout"**
- Try refreshing the page
- Check if the Grok API is accessible
- Reduce max_tokens if requests are too large

**❌ App won't start**
- Make sure all dependencies are installed: `pip install -r requirements.txt`
- Check if port 8501 is available
- Try running with: `streamlit run streamlit_app.py --server.port 8502`

### Performance Tips
- Use BM25 retriever for faster responses
- Reduce top_k values for quicker retrieval
- Lower max_tokens for faster generation
- Clear chat history periodically

## 🎨 Customization

### Themes and Colors
The app uses CSS custom properties for easy theming. You can modify the colors in the `streamlit_app.py` file:

```css
:root {
    --primary-color: #1f77b4;      /* Main brand color */
    --secondary-color: #ff7f0e;    /* Accent color */
    --success-color: #2ca02c;      /* Success indicators */
    --warning-color: #d62728;      /* Warning indicators */
}
```

### Adding New Features
The app is modular and easy to extend:
- Add new sample queries in `display_sample_queries()`
- Modify the sidebar in `display_sidebar()`
- Update styling in the CSS section
- Add new metrics in `display_system_status()`

## 📱 Mobile Experience

The app is fully responsive and works great on mobile devices:
- **Touch-friendly**: Large buttons and input areas
- **Responsive Design**: Adapts to different screen sizes
- **Mobile Chat**: Optimized chat interface for phones
- **Sidebar**: Collapsible on mobile for more space

## 🔒 Security Notes

- **API Keys**: Never commit API keys to version control
- **Local Only**: The app runs locally by default
- **No Data Storage**: Chat history is session-based only
- **HTTPS**: Use reverse proxy for production deployment

## 🚀 Deployment

### Local Network Access
```bash
streamlit run streamlit_app.py --server.address 0.0.0.0
```

### Production Deployment
For production, consider:
- Using a reverse proxy (nginx)
- Setting up HTTPS
- Implementing authentication
- Adding rate limiting
- Using environment variables for configuration

## 💡 Advanced Usage

### Custom Configuration
You can modify the default configuration in `streamlit_app.py`:

```python
config = {
    "llm": {
        "model_name": "grok-vision-beta",  # Change default model
        "max_tokens": 1500,                # Increase token limit
        "temperature": 0.2,                # Adjust creativity
    },
    "retriever": {
        "top_k_knowledge": 5,              # More knowledge results
        "top_k_application": 3,            # More examples
    }
}
```

### Integration with Other Tools
The Streamlit app can be integrated with:
- **Jupyter Notebooks**: For data analysis
- **FastAPI**: For REST API endpoints
- **Docker**: For containerized deployment
- **Cloud Platforms**: AWS, GCP, Azure deployment

## 🎉 Enjoy Your RAGPlusSystem!

The web interface makes it easy to explore the power of RAG with Grok API. Have fun asking questions and discovering insights!

For more help, check the main README.md or open an issue on GitHub.