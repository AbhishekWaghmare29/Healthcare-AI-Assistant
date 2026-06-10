from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
import time
import os
import asyncio
from concurrent.futures import ThreadPoolExecutor

from app.rag import ingest_documents
from app.agent import route
from app.logger import get_logger

logger = get_logger(__name__)

app = FastAPI(
    title="Healthcare AI Assistant",
    description="RAG-powered healthcare assistant using Mistral 7B + FAISS",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Schemas ──────────────────────────────────────────────────────────────────

class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000, example="Can a patient request medication refill through telehealth?")

class SourceItem(BaseModel):
    filename: str
    page: object
    chunk_id: object
    score: float

class AskResponse(BaseModel):
    answer: str
    sources: list
    confidence: str
    route: str
    latency_ms: float

class IngestResponse(BaseModel):
    status: str
    documents_loaded: int = 0
    chunks_created: int = 0
    message: str = ""

class HealthResponse(BaseModel):
    status: str

_executor = ThreadPoolExecutor(max_workers=4)

# ─── API Endpoints ────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check():
    return {"status": "healthy"}

@app.post("/ingest", response_model=IngestResponse, tags=["Ingestion"])
async def ingest():
    logger.info("POST /ingest called")
    try:
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(_executor, ingest_documents)
        logger.info(f"Ingestion complete: {result}")
        return IngestResponse(**result)
    except Exception as e:
        logger.error(f"Ingestion failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ask", response_model=AskResponse, tags=["Query"])
async def ask(request: AskRequest):
    logger.info(f"POST /ask | question='{request.question[:80]}'")
    start = time.perf_counter()
    try:
        loop = asyncio.get_event_loop()
        routed = await asyncio.wait_for(
            loop.run_in_executor(_executor, route, request.question),
            timeout=180.0,
        )
    except asyncio.TimeoutError:
        logger.error("Query timed out after 180s")
        raise HTTPException(status_code=504, detail="Query timed out. The model may be loading — please try again.")
    except Exception as e:
        logger.error(f"Error processing question: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    result = routed["result"]
    route_name = routed["route"]

    if route_name == "appointment":
        return AskResponse(
            answer=str(result),
            sources=[],
            confidence="n/a",
            route=route_name,
            latency_ms=latency_ms,
        )

    return AskResponse(
        answer=result.get("answer", ""),
        sources=result.get("sources", []),
        confidence=result.get("confidence", "low"),
        route=route_name,
        latency_ms=latency_ms,
    )

# ─── Static UI (must be last) ─────────────────────────────────────────────────

static_dir = os.path.join(os.path.dirname(__file__), "static")
app.mount("/static", StaticFiles(directory=static_dir), name="static")

@app.get("/", include_in_schema=False)
def serve_ui():
    return FileResponse(os.path.join(static_dir, "index.html"))
