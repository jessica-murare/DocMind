# DocMind

A production-grade document intelligence system that lets employees ask natural language questions about company documents. Built with a FastAPI backend, hybrid RAG pipeline, and a clean browser-based frontend with an embedded PDF viewer.

> Built on the Infosys Annual Report 2025 (20-F SEC filing, 359 pages) as a demonstration of enterprise document Q&A.

---

## Live Demo

Ask questions like:
- *"What was total revenue in fiscal 2025?"*
- *"How many employees does Infosys have?"*
- *"What is the dividend per share?"*
- *"What are the key risk factors?"*

And get grounded, cited answers — streamed token by token, no frozen UI.

---

## What makes this production-grade

Most RAG demos retrieve text and hope for the best. DocMind adds the layers that make it reliable:

**Multimodal parsing** — extracts text, tables (converted to markdown to preserve structure), and images (described by a vision model) from complex PDFs. Each content type is handled differently so financial tables don't become garbled text.

**Hybrid retrieval** — combines BM25 keyword search with Pinecone vector semantic search. Exact terms like "BEIR" or "₹22 dividend" are caught by keyword search; conceptual queries like "risk exposure" are caught by semantic search. The scores are normalised and merged.

**Cross-encoder re-ranking** — after hybrid retrieval fetches 15 candidates, a cross-encoder scores each (query, chunk) pair *jointly* — more accurate than embedding similarity which scores them independently. Only the top 5 re-ranked chunks reach the LLM.

**Citation enforcement** — the prompt explicitly instructs the model to refuse if retrieved chunks don't support the answer. Temperature is set to 0 for deterministic, hallucination-resistant responses.

**Streaming responses** — answers stream token by token over SSE so the UI never looks frozen, even on slow hardware.

**Cached chunks** — on first run, parsed chunks are saved to disk. All subsequent startups skip PDF parsing entirely — backend is ready in under 5 seconds.

---

## Architecture

```
Browser (frontend/index.html)
        │
        │  GET  /app          → serves the frontend
        │  GET  /pdf          → serves the PDF for inline viewer  
        │  POST /ask          → full answer (for sources)
        │  POST /ask/stream   → SSE token stream (for chat UI)
        │  GET  /suggestions  → suggested questions
        │
FastAPI Backend (backend/main.py)
        │
        ├── HybridRetriever
        │     ├── Pinecone (vector search)
        │     └── BM25Okapi (keyword search)
        │
        ├── CrossEncoder ReRanker
        │     └── ms-marco-MiniLM-L-6-v2
        │
        └── RAGGenerator
              └── Ollama (llama3.2, local)
```

---

## Tech Stack

| Component | Technology |
|---|---|
| Backend | FastAPI + Uvicorn |
| Frontend | Vanilla HTML/CSS/JS (no build step) |
| PDF parsing | pdfplumber |
| Vision (images) | Ollama LLaVA |
| LLM | Ollama llama3.2 (local) |
| Embeddings | Ollama nomic-embed-text (local) |
| Vector store | Pinecone (serverless) |
| Keyword search | BM25 (rank-bm25) |
| Re-ranker | sentence-transformers cross-encoder |
| Orchestration | LangChain |

---

## Project Structure

```
docmind/
├── backend/
│   └── main.py              # FastAPI app — all routes + pipeline init
├── frontend/
│   └── index.html           # PDF viewer + streaming chat UI
├── src/
│   ├── parser.py            # PDF text + table + image extraction
│   ├── chunking.py          # Content-aware chunking strategy
│   ├── vector_store.py      # Pinecone wrapper
│   ├── retriever.py         # Hybrid BM25 + vector + re-ranker
│   ├── generator.py         # Grounded generation + streaming
│   └── pipeline.py          # Composes all components
├── data/
│   ├── raw/                 # Source PDFs
│   ├── processed/           # Extracted images
│   └── cache/               # Pickled chunks for fast startup
├── .env                     # API keys (not committed)
└── requirements.txt
```

---

## Quickstart

### Prerequisites

- Python 3.11+
- [Ollama](https://ollama.com) installed and running
- [Pinecone](https://pinecone.io) free account

### 1. Clone and install

```bash
git clone https://github.com/jessica-murare/docmind.git
cd docmind
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Mac/Linux
pip install -r requirements.txt
```

### 2. Pull Ollama models

```bash
ollama pull llama3.2
ollama pull nomic-embed-text
ollama pull llava            # for image description
```

### 3. Set up Pinecone

Create a free index at [pinecone.io](https://pinecone.io):
- Index name: `docmind`
- Dimensions: `768`
- Metric: `cosine`
- Capacity: Serverless

Create `.env` in the project root:

```
PINECONE_API_KEY=your_key_here
PINECONE_INDEX=docmind
```

### 4. Add your PDF

Place your PDF in `data/raw/`. Update the filename in `backend/main.py` and `src/pipeline.py` if different from `infosys_annual_report.pdf`.

### 5. Index the document (run once)

```bash
python src/pipeline.py
```

This parses the PDF, embeds all chunks, uploads to Pinecone, and saves a local cache. Takes 10-15 minutes on first run. Never needs to run again unless the document changes.

### 6. Start the backend

```bash
uvicorn backend.main:app --reload --port 8000
```

Backend starts in under 5 seconds — no re-parsing, just connects to Pinecone and loads the cache.

### 7. Open the app

```
http://localhost:8000/app
```

---

## How chunking works

Different content types need different strategies:

**Text** — split recursively on paragraph → sentence → word boundaries using token counting (not character counting) for consistent chunk sizes of 500-600 tokens with 100-token overlap.

**Tables** — small tables are kept whole because splitting a financial table loses its meaning. Large tables are split on row boundaries only, with the header row repeated on every chunk so the LLM always knows what the columns mean.

**Images** — image descriptions from LLaVA are stored as single chunks and never split. The description is the entire semantic unit.

---

## API Reference

### `POST /ask`
Returns a complete answer synchronously.

```json
// Request
{ "question": "What was revenue in fiscal 2025?", "top_k": 5 }

// Response
{
  "answer": "Infosys reported total revenue of $19,277 million in fiscal 2025...",
  "sources": ["Page 66.0 (text)", "Page 67.0 (table)"],
  "num_chunks": 5
}
```

### `POST /ask/stream`
Streams the answer as Server-Sent Events. Each event is a token:

```
data: According
data:  to
data:  the
data:  context
...
data: [DONE]
```

### `GET /health`
```json
{ "status": "ok", "vectors": 826, "chunks_loaded": 826 }
```

### `GET /suggestions`
Returns suggested questions for the UI.

### `GET /pdf`
Serves the source PDF for the inline viewer.

---

## Extending to a new document

1. Place the new PDF in `data/raw/`
2. Update `pdf_path` in `backend/main.py` and `src/pipeline.py`
3. Delete the old Pinecone index vectors (or create a new index)
4. Delete `data/cache/chunks.pkl`
5. Run `python src/pipeline.py` to re-index
6. Restart the backend

---

## Deployment

The backend is a standard FastAPI app and can be deployed to any platform that runs Python:

**Railway / Render (recommended for free tier):**
- Connect GitHub repo
- Set environment variables: `PINECONE_API_KEY`, `PINECONE_INDEX`
- Start command: `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`

**Note on Ollama in production:** Ollama runs locally and cannot be deployed to serverless platforms. For cloud deployment, swap to Groq (LLM) and HuggingFace (embeddings) — the LangChain abstraction means this is a two-line change in `pipeline.py`.

---

## Roadmap

- [ ] Multi-document support — index multiple PDFs, query across all
- [ ] Page-level citation — highlight the exact page in the PDF viewer when answering
- [ ] Authentication — employee login before accessing company documents
- [ ] Groq + HuggingFace swap for full cloud deployment
- [ ] Support for `.docx` and `.pptx` files

---

## License

MIT