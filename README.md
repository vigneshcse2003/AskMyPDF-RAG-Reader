# AskMyPDF - RAG-Powered PDF Question Answering System

A Retrieval-Augmented Generation (RAG) application that enables users to upload PDF documents and ask questions about their content. Built with Streamlit, LangChain, Google Gemini, and FAISS vector store for efficient document retrieval and accurate question answering.

## 🚀 Features

- **Multi-PDF Support**: Upload and process multiple PDF documents simultaneously
- **Interactive Chat Interface**: Real-time Q&A with conversational context
- **RAG Architecture**: Leverages retrieval-augmented generation for accurate, source-grounded responses
- **Vector Search**: FAISS-based semantic search for efficient document retrieval
- **Conversation Memory**: Maintains chat history for context-aware multi-turn conversations
- **User-Friendly UI**: Clean Streamlit interface for easy document upload and querying

## 🛠️ Tech Stack

- **Frontend**: Streamlit
- **LLM Framework**: LangChain
- **Language Model**: Google Gemini 2.5 Flash (`gemini-2.5-flash`)
- **Embeddings**: Google Generative AI (`text-embedding-004`)
- **Vector Store**: FAISS (Facebook AI Similarity Search)
- **PDF Processing**: PyPDF2
- **Python**: 3.8+

## 📋 Prerequisites

- Python 3.8 or higher
- Google API Key for Generative AI services
- pip package manager

## 🔧 Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd askmypdf-rag
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   python -m venv venv
   
   # On Windows
   venv\Scripts\activate
   
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**
   
   Create a `.env` file in the root directory:
   ```env
   GOOGLE_API_KEY=your_google_api_key_here
   ```
   
   To get your Google API Key:
   - Visit [Google AI Studio](https://makersuite.google.com/app/apikey)
   - Create a new API key
   - Copy and paste it into your `.env` file

## 🎯 Usage

1. **Start the Streamlit application**
   ```bash
   streamlit run app.py
   ```

2. **Upload PDF documents**
   - Click on "Upload your PDF Files" in the sidebar
   - Select one or more PDF files from your system
   - Click "Submit & Process" to ingest the documents

3. **Ask questions**
   - Once processing is complete, enter your question in the text input field
   - Press Enter or wait for the response
   - The system will retrieve relevant context from your PDFs and generate an answer

4. **Continue the conversation**
   - Ask follow-up questions to maintain context
   - The chat history is preserved throughout your session

## 📁 Project Structure

```
askmypdf-rag/
├── app.py                 # Main Streamlit application
├── src/
│   ├── __init__.py
│   └── helper.py         # Core RAG pipeline functions
├── requirements.txt       # Python dependencies
├── setup.py              # Package setup configuration
├── .env                  # Environment variables (create this)
├── .gitignore           # Git ignore rules
└── README.md            # Project documentation
```

## 🔍 How It Works

1. **Document Ingestion**
   - PDFs are parsed using PyPDF2 to extract raw text
   - Text is split into chunks (1000 characters with 20-character overlap) using recursive character splitting

2. **Vectorization**
   - Text chunks are embedded using Google's `text-embedding-004` model
   - Embeddings are stored in a FAISS vector store for efficient similarity search

3. **Query Processing**
   - User questions are processed through the conversational retrieval chain
   - Relevant document chunks are retrieved using semantic similarity search
   - Retrieved context is passed to Gemini 2.5 Flash model along with the question
   - The model generates an answer grounded in the retrieved context

4. **Conversation Management**
   - Chat history is maintained using LangChain's ConversationBufferMemory
   - Enables context-aware follow-up questions

## ⚙️ Configuration

### Chunking Parameters
In `src/helper.py`, you can modify:
- `chunk_size`: Size of text chunks (default: 1000)
- `chunk_overlap`: Overlap between chunks (default: 20)

### Model Parameters
- **LLM Model**: `gemini-2.5-flash` (can be changed in `get_conversational_chain()`)
- **Temperature**: 0.3 (controls randomness in responses)
- **Embedding Model**: `models/text-embedding-004`

## 🐛 Troubleshooting

**Issue**: `GOOGLE_API_KEY not found`
- **Solution**: Ensure your `.env` file exists in the root directory and contains a valid API key

**Issue**: PDF processing fails
- **Solution**: Verify PDF files are not corrupted or password-protected

**Issue**: Import errors
- **Solution**: Ensure all dependencies are installed: `pip install -r requirements.txt`

## 📝 License

This project is open source and available for personal and educational use.

## 👤 Author

Vignesh

## 🙏 Acknowledgments

- LangChain for the RAG framework
- Google Generative AI for LLM and embeddings
- Streamlit for the UI framework
- FAISS for efficient vector search

