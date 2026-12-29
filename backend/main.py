import os

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from groq import AuthenticationError
from pydantic import BaseModel


# =========================================================
# CREATE FASTAPI APP
# =========================================================

app = FastAPI(
    title="YouTube RAG API",
    description="RAG based YouTube question answering API",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,

    allow_origins=[
        "https://you-tube-transcript-rag-assistant-five.vercel.app",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],

    allow_origin_regex=r"https://you-tube-transcript-rag-assistant-[a-zA-Z0-9-]+\.vercel\.app",

    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =========================================================
# REQUEST MODELS
# =========================================================

class VideoRequest(BaseModel):
    url: str


class QuestionRequest(BaseModel):
    video_id: str
    question: str


# =========================================================
# HOME
# =========================================================

@app.get("/")
def home():

    return {
        "message": "YouTube RAG API is running"
    }

# =========================================================
# ANALYZE VIDEO
# =========================================================

@app.post("/api/video/analyze")
def analyze_video_api(
    request: VideoRequest
):

    try:
        # Lazy import to avoid loading heavy ML models at startup
        from rag import analyze_video

        result = analyze_video(
            request.url
        )

        return {

            "video_id": result["video_id"],
            "chunks": result["chunks"],
            "title": "YouTube Video"
        }

    except Exception as e:
        print(
            "Analyze error:",
            str(e)
        )

        raise HTTPException(
            status_code=400,
            detail=str(e)
        )


# =========================================================
# ASK QUESTION
# =========================================================

@app.post("/api/video/ask")
def ask_question_api(
    request: QuestionRequest
):

    try:
        # Lazy import to avoid loading heavy ML models at startup
        from rag import ask_question

        answer = ask_question(
            request.video_id,
            request.question
        )

        return {
            "answer": answer
        }


    except AuthenticationError as e:
        print("Question error: Groq rejected the configured API key.", flush=True)
        raise HTTPException(
            status_code=502,
            detail=(
                "Groq rejected GROQ_API_KEY. Set a valid Groq API key in "
                "Render's Environment settings and redeploy."
            )
        ) from e

    except Exception as e:
        print(
            "Question error:",
            str(e)
        )


        raise HTTPException(
            status_code=400,
            detail=str(e)
        )


# =========================================================
# RUN WITH UVICORN
# =========================================================

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 10000))
    uvicorn.run("main:app", host="0.0.0.0", port=port)