import os
from pathlib import Path
from typing import Optional

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from app.config import get_settings
from app.embeddings import get_embedding_model
from app.llm import get_llm
from app.prompts import HEALTHCARE_SYSTEM_PROMPT
from app.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()

_vector_store: Optional[FAISS] = None


# ─── Ingestion ────────────────────────────────────────────────────────────────

def load_documents(data_dir: str) -> list[Document]:
    docs: list[Document] = []
    data_path = Path(data_dir)

    if not data_path.exists():
        logger.warning(f"Data directory not found: {data_dir}")
        return docs

    supported = {".pdf", ".txt", ".md"}
    files_loaded = set()

    for file_path in data_path.iterdir():
        if not file_path.is_file() or file_path.suffix.lower() not in supported:
            continue
        try:
            if file_path.suffix.lower() == ".pdf":
                loader = PyPDFLoader(str(file_path))
                loaded = loader.load()
                for i, doc in enumerate(loaded):
                    doc.metadata.update({
                        "filename": file_path.name,
                        "source": str(file_path),
                        "chunk_id": i,
                    })
                docs.extend(loaded)
                logger.info(f"Loaded PDF: {file_path.name} ({len(loaded)} pages)")

            else:  # .txt or .md
                loader = TextLoader(str(file_path), encoding="utf-8")
                loaded = loader.load()
                for i, doc in enumerate(loaded):
                    doc.metadata.update({
                        "filename": file_path.name,
                        "source": str(file_path),
                        "chunk_id": i,
                        "page": 0,
                    })
                docs.extend(loaded)
                logger.info(f"Loaded {file_path.suffix.upper()}: {file_path.name}")

            files_loaded.add(file_path.name)

        except Exception as e:
            logger.error(f"Failed to load {file_path.name}: {e}")

    logger.info(f"Total files loaded: {len(files_loaded)}, raw docs: {len(docs)}")
    # Stash file count so ingest_documents can report it accurately
    for doc in docs:
        doc.metadata["_total_files"] = len(files_loaded)
    return docs


def split_documents(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i
    logger.info(f"Split into {len(chunks)} chunks")
    return chunks


def build_vector_store(chunks: list[Document]) -> FAISS:
    logger.info("Building FAISS vector store...")
    embeddings = get_embedding_model()
    store = FAISS.from_documents(chunks, embeddings)
    store_path = Path(settings.VECTOR_STORE_DIR)
    store_path.mkdir(parents=True, exist_ok=True)
    store.save_local(str(store_path))
    logger.info(f"Vector store saved to {store_path}")
    return store


def ingest_documents() -> dict:
    global _vector_store
    docs = load_documents(settings.DATA_DIR)
    if not docs:
        return {"status": "error", "message": "No documents found in data directory"}
    chunks = split_documents(docs)
    _vector_store = build_vector_store(chunks)
    files_count = docs[0].metadata.get("_total_files", len(docs)) if docs else 0
    return {
        "status": "success",
        "documents_loaded": files_count,
        "chunks_created": len(chunks),
    }


# ─── Retrieval ────────────────────────────────────────────────────────────────

def get_vector_store() -> Optional[FAISS]:
    global _vector_store
    if _vector_store is not None:
        return _vector_store
    store_path = Path(settings.VECTOR_STORE_DIR)
    index_file = store_path / "index.faiss"
    if index_file.exists():
        logger.info("Loading existing FAISS vector store from disk...")
        embeddings = get_embedding_model()
        _vector_store = FAISS.load_local(
            str(store_path),
            embeddings,
            allow_dangerous_deserialization=True,
        )
        logger.info("Vector store loaded successfully")
    else:
        logger.warning("No vector store found. Run /ingest first.")
    return _vector_store

from typing import Optional

def retrieve_context(question: str, top_k: Optional[int] = None) -> list[Document]:
    k = top_k or settings.TOP_K_RETRIEVAL
    store = get_vector_store()
    if store is None:
        return []
    results = store.similarity_search_with_score(question, k=k)
    docs = []
    for doc, score in results:
        doc.metadata["similarity_score"] = float(score)
        docs.append(doc)
    return docs


# ─── Generation ───────────────────────────────────────────────────────────────

def _score_to_confidence(docs: list[Document]) -> str:
    if not docs:
        return "none"
    scores = [d.metadata.get("similarity_score", 1.0) for d in docs]
    # Use best (lowest L2 distance) chunk — fairer than averaging weak chunks in
    best = min(scores)
    if best < 0.5:
        return "high"
    elif best < 1.0:
        return "medium"
    return "low"


def answer_question(question: str) -> dict:
    docs = retrieve_context(question)
    if not docs:
        return {
            "answer": "I could not find this information in the provided documents.",
            "sources": [],
            "confidence": "none",
        }

    context = "\n\n---\n\n".join([
        f"[Source: {d.metadata.get('filename', 'unknown')}, Page: {d.metadata.get('page', 'N/A')}]\n{d.page_content}"
        for d in docs
    ])

    prompt = HEALTHCARE_SYSTEM_PROMPT.format(context=context, question=question)
    llm = get_llm()
    raw_answer = llm.invoke(prompt)

    not_found_phrases = [
        "not found", "not available", "not mentioned", "no information",
        "cannot find", "doesn't mention", "does not mention",
    ]
    if any(p in raw_answer.lower() for p in not_found_phrases):
        raw_answer = "I could not find this information in the provided documents."

    # Strip inline source citations the LLM may have added (e.g. "[Source: ...]", "(Source: ...)")
    import re as _re
    raw_answer = _re.sub(r'\s*[\[\(]Source:[^\]\)]*[\]\)]', '', raw_answer).strip()
    raw_answer = _re.sub(r'\s*\[Source:[^\]]*\]', '', raw_answer).strip()

    sources = [
        {
            "filename": d.metadata.get("filename", "unknown"),
            "page": d.metadata.get("page", "N/A"),
            "chunk_id": d.metadata.get("chunk_id"),
            "score": round(d.metadata.get("similarity_score", 0), 4),
        }
        for d in docs
    ]

    return {
        "answer": raw_answer.strip(),
        "sources": sources,
        "confidence": _score_to_confidence(docs),
    }