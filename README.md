# RAG (Retrieval-Augmented Generation) System

A Python-based Retrieval-Augmented Generation (RAG) system that enables interactive question-answering over PDF documents using OpenAI's embeddings and language models, combined with FAISS for efficient similarity search.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [How It Works](#how-it-works)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Technical Details](#technical-details)
- [Troubleshooting](#troubleshooting)
- [Future Enhancements](#future-enhancements)

## 🎯 Overview

This RAG system allows you to:
- Extract text from PDF documents
- Create vector embeddings of the document content
- Store embeddings in a FAISS index for fast similarity search
- Answer questions based on the document content using OpenAI's GPT models
- Maintain conversation context across multiple questions

## ✨ Features

- **PDF Document Processing**: Extracts and processes text from PDF files
- **Text Chunking**: Splits documents into manageable chunks with configurable overlap
- **Vector Embeddings**: Uses OpenAI's `text-embedding-3-small` model to create embeddings
- **Fast Similarity Search**: Leverages FAISS (Facebook AI Similarity Search) for efficient vector retrieval
- **Interactive Q&A**: Command-line interface for asking questions interactively
- **Context Preservation**: Maintains conversation history across multiple questions
- **Error Handling**: Robust error handling for API calls and user input

## 🔧 How It Works

1. **Document Loading**: The system loads a PDF file from the `input/` directory
2. **Text Extraction**: Extracts all text content from the PDF pages
3. **Text Chunking**: Splits the text into chunks of 500 characters with 100-character overlap
4. **Embedding Generation**: Creates vector embeddings for each chunk using OpenAI's embedding model
5. **Index Creation**: Builds a FAISS index using L2 (Euclidean) distance for similarity search
6. **Query Processing**: 
   - Converts user questions into embeddings
   - Searches for the top-k most similar chunks
   - Retrieves relevant context from the document
   - Sends context and question to GPT-4o-mini for answer generation
7. **Interactive Loop**: Continuously accepts questions until the user types "exit"

## 📦 Prerequisites

- Python 3.7 or higher
- OpenAI API key
- PDF file(s) to process

## 🚀 Installation

1. **Clone the repository** (or navigate to the project directory):
   ```bash
   cd rag-basic
   ```

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## ⚙️ Configuration

1. **Create a `.env` file** in the project root directory:
   ```bash
   touch .env
   ```

2. **Add your OpenAI API key** to the `.env` file:
   ```
   OPENAI_API_KEY=your-api-key-here
   ```

   > **Note**: Replace `your-api-key-here` with your actual OpenAI API key. You can obtain one from [OpenAI's website](https://platform.openai.com/api-keys).

3. **Place your PDF file** in the `input/` directory:
   - The default file expected is `input/rag_input_1.pdf`
   - To use a different file, modify line 17 in `rag_system.py`

## 💻 Usage

1. **Ensure your PDF file is in the `input/` directory**:
   ```
   input/
     └── rag_input_1.pdf
   ```

2. **Run the script**:
   ```bash
   python rag_system.py
   ```

3. **The system will**:
   - Load and process the PDF
   - Create embeddings and build the FAISS index
   - Display a welcome message

4. **Ask questions interactively**:
   ```
   Enter your question: What is the main topic of this document?
   ```

5. **Type `exit` to quit**:
   ```
   Enter your question: exit
   ```

### Example Session

```
Total characters extracted: 15234
Total chunks created: 35
Total embeddings created: (35, 1536)
FAISS index created with: 35 vectors

============================================================
RAG System - Interactive Q&A
============================================================
Type your questions below. Type 'exit' to quit the program.
============================================================

Enter your question: What is the main topic?
Answer: The main topic of this document is...

Enter your question: Can you provide more details?
Answer: Based on the context...

Enter your question: exit
Thank you for using the RAG System. Goodbye!
```

## 📁 Project Structure

```
rag-basic/
├── input/                  # Directory for input PDF files
│   └── rag_input_1.pdf    # PDF file to process
├── rag_system.py          # Main RAG system implementation
├── requirements.txt       # Python dependencies
├── .env                   # Environment variables (create this)
└── README.md             # This file
```

## 🔬 Technical Details

### Dependencies

- **openai**: OpenAI API client for embeddings and chat completions
- **faiss-cpu**: Facebook AI Similarity Search library for vector similarity search
- **pypdf**: PDF text extraction
- **scikit-learn**: Machine learning utilities (cosine similarity)
- **numpy**: Numerical computing
- **python-dotenv**: Environment variable management

### Key Parameters

- **Chunk Size**: 500 characters (configurable in `split_text()` function)
- **Chunk Overlap**: 100 characters (configurable in `split_text()` function)
- **Embedding Model**: `text-embedding-3-small` (1536 dimensions)
- **LLM Model**: `gpt-4o-mini`
- **Top-K Retrieval**: 3 most similar chunks (configurable in `ask_question()`)

### FAISS Index

The system uses `faiss.IndexFlatL2`, which:
- Uses L2 (Euclidean) distance for similarity measurement
- Provides exact nearest neighbor search
- Is suitable for small to medium-sized datasets

### Context Management

The system maintains a `context_history` variable that accumulates retrieved chunks across the conversation, allowing for context-aware responses in follow-up questions.

## 🐛 Troubleshooting

### Issue: "OPENAI_API_KEY environment variable is not set"

**Solution**: 
- Ensure you have created a `.env` file in the project root
- Verify the `.env` file contains: `OPENAI_API_KEY=your-actual-key`
- Make sure `python-dotenv` is installed: `pip install python-dotenv`

### Issue: "FileNotFoundError: data/10k_report.pdf"

**Solution**: 
- Place your PDF file in the `input/` directory
- Update the file path in `rag_system.py` line 17 if using a different filename

### Issue: API Rate Limits

**Solution**: 
- The system makes multiple API calls during initialization (one per chunk)
- For large documents, consider:
  - Using a smaller chunk size
  - Implementing rate limiting
  - Using batch embedding API calls

### Issue: Memory Issues with Large PDFs

**Solution**: 
- Increase chunk size to reduce the number of embeddings
- Process documents in batches
- Consider using `faiss-cpu` with more efficient index types for larger datasets

## 🚀 Future Enhancements

Potential improvements for the system:

- [ ] Support for multiple PDF files
- [ ] Batch embedding API calls for better performance
- [ ] Configurable chunk size and overlap via command-line arguments
- [ ] Support for other document formats (DOCX, TXT, etc.)
- [ ] Persistent FAISS index storage (save/load index)
- [ ] Web interface using Streamlit or Flask
- [ ] Support for different embedding models
- [ ] Conversation history management (clear history option)
- [ ] Export conversation logs
- [ ] Support for GPU-accelerated FAISS (`faiss-gpu`)
- [ ] Advanced chunking strategies (sentence-based, semantic chunking)
- [ ] Metadata storage for chunks (page numbers, sections, etc.)

## 📝 License

This project is open source and available for educational and research purposes.

## 🤝 Contributing

Contributions, issues, and feature requests are welcome!

## 📧 Support

For issues or questions, please open an issue in the repository.

---

**Note**: This is a basic RAG implementation. For production use, consider adding error handling, logging, rate limiting, and more sophisticated retrieval strategies.