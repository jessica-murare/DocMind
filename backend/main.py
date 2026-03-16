# backend/main.py
import sys
import asyncio
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from fastapi.responses import FileResponse
from fastapi import Response
from fastapi.staticfiles import StaticFiles



sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from pipeline import DocMindPipeline

# --- Global pipeline instance ---
# Loaded once when server starts, reused for every request
pipeline: DocMindPipeline = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load pipeline on startup, clean up on shutdown."""
    global pipeline
    print("Loading DocMind pipeline...")
    pipeline = DocMindPipeline(
        pdf_path="data/raw/infosys_annual_report.pdf",
    )
    pipeline.load_existing()
    print("Pipeline ready.")
    yield
    print("Shutting down.")


app = FastAPI(
    title="DocMind API",
    description="Ask questions about the Infosys Annual Report",
    version="1.0.0",
    lifespan=lifespan,
)

# Allow frontend to call the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Request / Response models ---
class QuestionRequest(BaseModel):
    question: str
    top_k: int = 5


class AnswerResponse(BaseModel):
    answer: str
    sources: list[str]
    num_chunks: int


# --- Routes ---
@app.get("/")
def root():
    return {"status": "ok", "service": "DocMind API"}

@app.get("/pdf")
def serve_pdf():
    """Serve the PDF file directly to the frontend viewer."""
    pdf_path = Path("data/raw/infosys_annual_report.pdf")
    if not pdf_path.exists():
        raise HTTPException(status_code=404, detail="PDF not found")
    
    headers = {
        "Content-Disposition": "inline",
        "X-Frame-Options": "ALLOWALL",        # allow iframe embedding
        "Access-Control-Allow-Origin": "*",
    }
    
    return FileResponse(
        pdf_path,
        media_type="application/pdf",
        filename="infosys_annual_report.pdf",
        headers=headers
    )

@app.get("/health")
def health():
    """Health check — useful for deployment monitoring."""
    return {
        "status": "ok",
        "vectors": pipeline.store.count() if pipeline else 0,
        "chunks_loaded": len(pipeline.chunks) if pipeline else 0,
    }


@app.post("/ask", response_model=AnswerResponse)
def ask(request: QuestionRequest):
    """
    Ask a question, get a full answer back at once.
    Use this for simple integrations.
    """
    if not pipeline:
        raise HTTPException(status_code=503, detail="Pipeline not ready")
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    result = pipeline.query(request.question, top_k=request.top_k)
    return AnswerResponse(
        answer=result["answer"],
        sources=result["sources"],
        num_chunks=result["num_chunks"],
    )


@app.post("/ask/stream")
def ask_stream(request: QuestionRequest):
    """
    Ask a question, get answer streamed token by token.
    Use this for the chat UI — no frozen feeling.
    """
    if not pipeline:
        raise HTTPException(status_code=503, detail="Pipeline not ready")
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    def generate():
        for token in pipeline.stream(request.question, top_k=request.top_k):
            # SSE format — frontend reads these as they arrive
            yield f"data: {token}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        }
    )


@app.get("/suggestions")
def suggestions():
    """Return suggested questions for the UI."""
    return {
        "suggestions": [
            "What was Infosys total revenue in fiscal 2025?",
            "How many employees does Infosys have?",
            "What are the key risk factors?",
            "What is the dividend per share?",
            "What is Infosys' strategy for AI?",
            "What was net profit in fiscal 2025?",
            "Which geographies contribute most to revenue?",
            "What are the main business segments?",
        ]
    }

app.mount("/app", StaticFiles(directory="frontend", html=True), name="frontend")
