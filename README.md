# 🏥 Healthcare AI Assistant

A production-ready **Retrieval-Augmented Generation (RAG)** system for healthcare document Q&A, built with FastAPI, LangChain, Mistral 7B (via Ollama), and FAISS.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Client / Postman                         │
└────────────────────────────┬────────────────────────────────────┘
                             │ HTTP
┌────────────────────────────▼────────────────────────────────────┐
│                    FastAPI Application                          │
│  POST /ingest   POST /ask   GET /health                        │
└────────┬───────────────────┬────────────────────────────────────┘
         │                   │
         │           ┌───────▼──────────┐
         │           │   Router Agent   │
         │           │  (app/agent.py)  │
         │           └───┬──────────┬───┘
         │      appointment?        │ knowledge question
         │      ┌──────────┐   ┌────▼──────────────┐
         │      │  Mock    │   │   RAG Pipeline    │
         │      │ Slots DB │   │  (app/rag.py)     │
         │      └──────────┘   └────┬──────────────┘
         │                          │
         │                 ┌────────▼────────┐
         │                 │  FAISS VectorDB  │
         │                 │  similarity top-k│
         │                 └────────┬────────┘
         │                          │
         │                 ┌────────▼────────┐
┌────────▼────────┐         │  Mistral 7B     │
│  HuggingFace    │         │  (via Ollama)   │
│  Embeddings     │         └─────────────────┘
│ all-MiniLM-L6   │
└─────────────────┘
```

### End-to-End Workflow

**Ingestion (`POST /ingest`):**
1. Read TXT/PDF files from `/data`
2. Split into chunks (500 tokens, 50 overlap)
3. Generate embeddings via `all-MiniLM-L6-v2`
4. Index and persist to FAISS

**Query (`POST /ask`):**
1. Receive question
2. Router agent checks for appointment keywords
3. If appointment → mock slot response
4. If knowledge query → FAISS similarity search (top-5)
5. Inject retrieved context into Mistral prompt
6. Return grounded answer + citations + confidence

---

## Quick Start

### Prerequisites
- Docker & Docker Compose
- 8 GB RAM (Mistral 7B requires ~4 GB)

### Run with Docker Compose

```bash
# Clone or unzip the project
cd healthcare-ai-assistant

# Start services (first run pulls Mistral ~4GB)
docker compose up -d

# Wait ~60s for Ollama to pull Mistral, then check health
curl http://localhost:8000/health
# {"status":"healthy"}

# Ingest your healthcare documents
curl -X POST http://localhost:8000/ingest

# Ask a question
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Can a patient request medication refill through telehealth?"}'
```

### Run Locally (without Docker)

```bash
# 1. Install Ollama: https://ollama.ai
ollama pull mistral

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set env vars
cp .env .env.local
# Edit OLLAMA_BASE_URL=http://localhost:11434

# 5. Start API
uvicorn app.main:app --reload --port 8000
```

---

## API Reference

### `GET /health`
```json
{"status": "healthy"}
```

### `POST /ingest`
Processes all files in `/data`.
```json
{
  "status": "success",
  "documents_loaded": 3,
  "chunks_created": 47
}
```

### `POST /ask`
**Request:**
```json
{"question": "Can a patient request medication refill through telehealth?"}
```
**Response:**
```json
{
  "answer": "Yes. Patients may request medication refills through telehealth if the medication is not a controlled substance, the last in-person visit was within 12 months, and the condition is stable. [Source: telehealth_policy.txt, Section 2]",
  "sources": [
    {"filename": "telehealth_policy.txt", "page": 0, "chunk_id": 3, "score": 0.1142}
  ],
  "confidence": "high",
  "route": "rag",
  "latency_ms": 2341.5
}
```

**Appointment query:**
```json
{"question": "Schedule a cardiology appointment for next Monday"}
```
```json
{
  "answer": "{'department': 'Cardiology', 'date': 'next Monday', 'available_slots': ['10:00 AM', '11:30 AM', '03:00 PM'], 'booking_note': '...'}",
  "sources": [],
  "confidence": "n/a",
  "route": "appointment",
  "latency_ms": 890.2
}
```

---

## cURL Examples

```bash
# Health
curl http://localhost:8000/health

# Ingest documents
curl -X POST http://localhost:8000/ingest

# Knowledge query
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What conditions are eligible for telehealth?"}'

# Appointment query
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "I want to book a neurology appointment"}'
```

---

## Running Tests

```bash
pip install pytest pytest-asyncio httpx
pytest tests/ -v
```

---

## Configuration (`.env`)

| Variable | Default | Description |
|---|---|---|
| `MODEL_NAME` | `mistral` | Ollama model name |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | HuggingFace embedding model |
| `CHUNK_SIZE` | `500` | Characters per chunk |
| `CHUNK_OVERLAP` | `50` | Overlap between chunks |
| `TOP_K_RETRIEVAL` | `5` | Top chunks to retrieve |
| `OLLAMA_BASE_URL` | `http://ollama:11434` | Ollama service URL |

---

## Project Structure

```
healthcare-ai-assistant/
├── app/
│   ├── main.py          # FastAPI routes and schemas
│   ├── rag.py           # Document ingestion + RAG pipeline
│   ├── embeddings.py    # HuggingFace embeddings (singleton)
│   ├── llm.py           # Ollama/Mistral LLM (singleton)
│   ├── agent.py         # Router agent (appointment vs RAG)
│   ├── config.py        # Pydantic settings from .env
│   ├── prompts.py       # System prompts
│   └── logger.py        # Centralized logging
├── data/                # Drop TXT/PDF files here
├── vector_store/        # FAISS index (auto-created)
├── tests/
│   └── test_app.py      # Unit + API tests
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .env
└── README.md
```

---

## Hallucination Prevention

- LLM is instructed to answer **only from retrieved context**
- If answer contains "not found / not available / doesn't mention" → response is replaced with the standard unavailability message
- Confidence score is derived from FAISS similarity distance (not LLM self-assessment)
- No diagnosis, treatment, or emergency advice is ever generated

---

## Security & Compliance Notes

- All telehealth data handling should comply with **HIPAA** (45 CFR Parts 160 & 164)
- Encrypt data in transit (TLS 1.2+) and at rest (AES-256)
- Implement authentication (OAuth2/JWT) before production deployment
- Log all API access for audit trails
- Do not store PHI in vector store without de-identification
- Add rate limiting (slowapi) before public exposure

---

## Scalability

- Replace FAISS with **Pinecone / Weaviate** for distributed vector search
- Use **Redis** for embedding cache
- Add **Celery + Redis** for async ingestion jobs
- Deploy behind **NGINX** reverse proxy
- Use **Kubernetes** HPA for auto-scaling API pods
- Replace mock appointment system with real EMR integration (Epic FHIR API)

---

## Interview Q&A

**Q: Why FAISS over a cloud vector DB?**
A: FAISS is ideal for local/offline deployments with no network latency. For scale, Pinecone or Weaviate adds filtering and distributed search.

**Q: How do you prevent hallucinations?**
A: Strict prompt engineering (answer only from context), keyword-based fallback detection, and FAISS similarity thresholding.

**Q: What is the chunking strategy?**
A: RecursiveCharacterTextSplitter with 500-char chunks and 50-char overlap ensures semantic continuity across boundaries.

**Q: Why Mistral 7B over GPT-4?**
A: On-premise deployment (Ollama) ensures PHI never leaves the network, which is critical for HIPAA compliance.

**Q: How is confidence calculated?**
A: Based on FAISS L2 distance — lower distance = higher similarity = higher confidence.
