# 🤖 YouTube Transcript RAG Assistant

A Retrieval-Augmented Generation (RAG) pipeline built with Python and LangChain that automatically fetches YouTube video transcripts, indexes them into a vector database (ChromaDB), and answers user questions strictly based on the video context using the Groq API.

---

## 📌 Features

- 📹 **Automated Transcript Extraction**: Fetches transcripts directly from YouTube videos via `youtube-transcript-api`.
- ✂️ **Smart Text Chunking**: Splits transcripts into overlapping, size-bounded chunks without loading large tokenizer or model packages.
- 🔍 **Vector Search & Persistence**: Generates local ONNX embeddings with FastEmbed and stores them in a local `ChromaDB` vector store.
- 🎯 **Strict Context-Grounded QA**: Uses custom prompt templates ensuring responses are strictly grounded in the video transcript (minimizing hallucinations).
- ⚡ **Groq LLM Integration**: Generates answers using the Groq API.

---

## 🏗️ Architecture & Workflow

```text
[ YouTube Video ID ]
         │
         ▼
[ YouTube Transcript API ] ──▶ Raw Transcript Text
         │
         ▼
[ Bounded Transcript Chunker ] ──▶ Text Chunks
         │
         ▼
[ FastEmbed ONNX Embeddings ] ──▶ Vector Embeddings
         │
         ▼
[ ChromaDB Vector Store ] (Saved in ./chroma_db)
         │
         ▼
[ User Query ] ──▶ [ Similarity Search Retriever ] ──▶ Context Chunks
                                                               │
                                                               ▼
[ Groq API ] ◄── [ RAG Prompt Template ]
         │
         ▼
  [ Final Answer ]
```

## Render Configuration

Set `GROQ_API_KEY` in the Render service's Environment settings to a valid, active Groq API key without quote characters, then redeploy. Do not paste the key into source code or commit it.
