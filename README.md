## RAG (Retrieval-Augmented Generation) system using BGE embeddingswith with FAISS vector search.

This project implements a local Retrieval-Augmented Generation (RAG) pipeline designed to answer user questions based on PDF documents.

The system extracts text from documents, splits it into chunks, generates semantic embeddings using BAAI/bge-small-en, and indexes them with FAISS for efficient similarity search. At query time, the system retrieves the most relevant document segments and injects them into a prompt, allowing a local LLM (Qwen) to generate context-aware responses.

Key features:
- PDF ingestion and text extraction
- Chunking strategy with overlap
- Semantic search using vector embeddings
- FAISS-based similarity indexing
- Context-aware response generation
- Fully local execution (no external APIs)

This project is designed as a lightweight, extensible foundation for building document-based assistants, chatbots, or internal knowledge systems.
