from dotenv import load_dotenv

import os
import re
import threading
import requests
from youtube_transcript_api import YouTubeTranscriptApi

from fastembed import TextEmbedding
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.prompts import PromptTemplate

from langchain_chroma import Chroma
from langchain_groq import ChatGroq


# =========================================================
# ENVIRONMENT
# =========================================================
load_dotenv(override=False)
GROQ_API_KEY = (os.getenv("GROQ_API_KEY") or "").strip()
SUPADATA_API_KEY = os.getenv("SUPADATA_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found in environment")

print("Groq API key loaded successfully")


# =========================================================
# LAZY-LOADED MODELS (prevents OOM on Render at startup)
# =========================================================

_embeddings = None
_model = None
_embeddings_lock = threading.Lock()

MAX_TRANSCRIPT_CHARS = 1_000_000
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100


def _split_transcript(text: str) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        if end < len(text):
            boundary = max(
                text.rfind(separator, start + 1, end)
                for separator in ("\n\n", "\n", " ")
            )
            if boundary > start:
                end = boundary

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        start = max(end - CHUNK_OVERLAP, start + 1)

    return chunks


class LocalEmbeddings(Embeddings):
    def __init__(self):
        self._model = TextEmbedding(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            threads=1,
        )
        self._inference_lock = threading.Lock()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        with self._inference_lock:
            return [
                embedding.tolist()
                for embedding in self._model.embed(texts, batch_size=64)
            ]

    def embed_query(self, text: str) -> list[float]:
        with self._inference_lock:
            return next(self._model.query_embed(text)).tolist()


def get_embeddings():
    global _embeddings
    with _embeddings_lock:
        if _embeddings is None:
            print("Loading local ONNX embedding model...", flush=True)
            _embeddings = LocalEmbeddings()
        return _embeddings


def get_model():
    global _model

    if _model is None:
        print("Loading LLM...")

        _model = ChatGroq(
            model="openai/gpt-oss-120b",
            temperature=0.2,
            api_key=GROQ_API_KEY
        )

    return _model


# =========================================================
# PROMPT
# =========================================================

prompt = PromptTemplate(
    template="""
You are an intelligent YouTube video assistant.

Answer the user's question based strictly on the
provided YouTube video transcript.

Instructions:
- ALWAYS generate the final answer in English.
- If the transcript is in Hindi or any other language,
  understand its meaning and translate the relevant
  information into English.
- Respond in English even if the question is in Hindi.
- Use only the information provided in the context.
- Provide clear, accurate and well-structured answers.
- Do not hallucinate or invent information.
- Use bullet points and headings wherever appropriate.
- If sufficient information is not available, respond:
  "I could not find enough information about this in the video."

Transcript Context:
{text}

User Question:
{topic}

Answer in English:
""",
    input_variables=["text", "topic"]
)


# =========================================================
# EXTRACT YOUTUBE VIDEO ID
# =========================================================

def extract_video_id(url):

    patterns = [

        r"(?:v=)([a-zA-Z0-9_-]{11})",

        r"(?:youtu\.be/)([a-zA-Z0-9_-]{11})",

        r"(?:youtube\.com/embed/)([a-zA-Z0-9_-]{11})",

        r"(?:youtube\.com/shorts/)([a-zA-Z0-9_-]{11})",

    ]

    for pattern in patterns:

        match = re.search(
            pattern,
            url
        )

        if match:
            return match.group(1)

    return None

# =========================================================
# TRANSCRIPT EXTRACTION WITH FALLBACK
# =========================================================

def get_transcript(video_id):

    # -----------------------------------------
    # Method 1: YouTube Transcript API
    # -----------------------------------------

    try:
        print("Trying YouTube Transcript API...", flush=True)

        ytt_api = YouTubeTranscriptApi()

        transcript = ytt_api.fetch(
            video_id,
            languages=["en", "hi"]
        )

        transcript_text = " ".join(
            snippet.text for snippet in transcript
        ).strip()

        if transcript_text:
            print("YouTube transcript fetched successfully")
            return transcript_text

        raise ValueError("Empty YouTube transcript")

    except Exception as e:
        print(
            f"YouTube transcript failed: {type(e).__name__}",
            flush=True
        )

    # -----------------------------------------
    # Method 2: Supadata fallback
    # -----------------------------------------

    print("Trying Supadata API...", flush=True)

    if not SUPADATA_API_KEY:
        raise ValueError(
            "SUPADATA_API_KEY not found in environment"
        )

    response = requests.get(
        "https://api.supadata.ai/v1/transcript",

        headers={
            "x-api-key": SUPADATA_API_KEY
        },

        params={
            "url": f"https://www.youtube.com/watch?v={video_id}",
            "text": "true",
            "lang": "en",
            "mode": "native"
        },

        timeout=45
    )

    if response.status_code == 202:
        raise ValueError(
            "Transcript is still processing. "
            "Asynchronous transcription is not supported yet."
        )

    if response.status_code != 200:
        raise ValueError(
            f"Supadata API error ({response.status_code}): "
            f"{response.text}"
        )

    data = response.json()

    transcript_text = data.get("content", "")

    if not isinstance(transcript_text, str):
        raise ValueError("Unexpected transcript format")

    if not transcript_text.strip():
        raise ValueError("Supadata returned an empty transcript")

    print("Supadata transcript fetched successfully", flush=True)

    return transcript_text.strip()

# =========================================================
# ANALYZE VIDEO
# =========================================================

# =========================================================
# ANALYZE VIDEO
# =========================================================

# =========================================================
# ANALYZE VIDEO
# =========================================================

def analyze_video(url):

    video_id = extract_video_id(url)

    if not video_id:
        raise ValueError("Invalid YouTube URL")

    print(f"Processing video: {video_id}", flush=True)

    # Fetch transcript using automatic fallback
    transcript_text = get_transcript(video_id)

    if not transcript_text:
        raise ValueError("Transcript not available")

    if len(transcript_text) > MAX_TRANSCRIPT_CHARS:
        raise ValueError(
            f"Transcript exceeds the {MAX_TRANSCRIPT_CHARS:,}-character processing limit."
        )

    chunks = [
        Document(page_content=chunk)
        for chunk in _split_transcript(transcript_text)
    ]

    print(f"Number of chunks: {len(chunks)}", flush=True)

    collection_name = f"rag_{video_id}"

    # Create vector store
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        collection_name=collection_name,
        persist_directory="./chroma_db"
    )

    print(f"Vector store created: {collection_name}", flush=True)

    return {
        "video_id": video_id,
        "chunks": len(chunks),
        "collection_name": collection_name
    }


# =========================================================
# ASK QUESTION
# =========================================================

def ask_question(
    video_id,
    question
):

    # -----------------------------------------
    # Collection name
    # -----------------------------------------

    collection_name = (
        f"rag_{video_id}"
    )
    print(
        f"Loading collection: {collection_name}"
    )


    # -----------------------------------------
    # Load existing Chroma vector store
    # -----------------------------------------

    vector_store = Chroma(

        collection_name=collection_name,

        embedding_function=get_embeddings(),

        persist_directory="./chroma_db"
    )


    # -----------------------------------------
    # Create retriever
    # -----------------------------------------

    retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 5,
        "fetch_k": 15,
        "lambda_mult": 0.7
    }
)


    # -----------------------------------------
    # Retrieve relevant documents
    # -----------------------------------------

    retrieved_documents = retriever.invoke(
        question
    )
    print(
        f"Retrieved documents: {len(retrieved_documents)}"
    )


    # -----------------------------------------
    # Create context
    # -----------------------------------------

    context_text = " ".join(

        doc.page_content

        for doc in retrieved_documents
    )


    # -----------------------------------------
    # Create prompt
    # -----------------------------------------

    final_result = prompt.invoke({

        "topic": question,

        "text": context_text
    })


    # -----------------------------------------
    # Generate answer
    # -----------------------------------------

    answer = get_model().invoke(
        final_result
    )


    return answer.content