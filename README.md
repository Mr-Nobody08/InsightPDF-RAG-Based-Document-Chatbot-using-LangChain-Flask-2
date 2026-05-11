# 📄 PDF Chatbot with LLM + Retrieval

An AI-powered chatbot that answers questions from uploaded PDFs.  
Built with Flask, LangChain, HuggingFace models, and FAISS/Chroma vector DB.

## 🚀 Features
- Upload PDF from web UI
- Ask questions interactively
- Uses embeddings + retrieval
- Runs with a local LLM (DialoGPT / DistilGPT2 fallback)
- Ready for Render/Heroku deployment

## 🔧 Running locally
```bash
pip install -r requirements.txt
python app.py
