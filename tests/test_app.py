"""
Tests for Healthcare AI Assistant
Run: pytest tests/ -v
"""

import pytest
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient


# ─── App client fixture ───────────────────────────────────────────────────────

@pytest.fixture
def client():
    from app.main import app
    return TestClient(app)


# ─── Health endpoint ──────────────────────────────────────────────────────────

def test_health_check(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


# ─── Ingest endpoint ──────────────────────────────────────────────────────────

@patch("app.main.ingest_documents")
def test_ingest_success(mock_ingest, client):
    mock_ingest.return_value = {
        "status": "success",
        "documents_loaded": 2,
        "chunks_created": 20,
    }
    response = client.post("/ingest")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["documents_loaded"] == 2
    assert data["chunks_created"] == 20


@patch("app.main.ingest_documents")
def test_ingest_error(mock_ingest, client):
    mock_ingest.side_effect = RuntimeError("disk full")
    response = client.post("/ingest")
    assert response.status_code == 500


# ─── Ask endpoint ─────────────────────────────────────────────────────────────

@patch("app.main.route")
def test_ask_rag_route(mock_route, client):
    mock_route.return_value = {
        "route": "rag",
        "result": {
            "answer": "Yes, patients can request medication refills via telehealth.",
            "sources": [{"filename": "telehealth_policy.txt", "page": 0, "chunk_id": 2, "score": 0.12}],
            "confidence": "high",
        },
    }
    response = client.post("/ask", json={"question": "Can I get a medication refill via telehealth?"})
    assert response.status_code == 200
    data = response.json()
    assert data["route"] == "rag"
    assert "answer" in data
    assert isinstance(data["sources"], list)
    assert data["confidence"] in ("high", "medium", "low", "none", "n/a")


@patch("app.main.route")
def test_ask_appointment_route(mock_route, client):
    mock_route.return_value = {
        "route": "appointment",
        "result": {
            "department": "Cardiology",
            "date": "next available",
            "available_slots": ["10:00 AM", "11:30 AM"],
            "booking_note": "Please call reception.",
        },
    }
    response = client.post("/ask", json={"question": "I want to schedule a cardiology appointment"})
    assert response.status_code == 200
    data = response.json()
    assert data["route"] == "appointment"


def test_ask_empty_question(client):
    response = client.post("/ask", json={"question": ""})
    assert response.status_code == 422  # Pydantic validation error


def test_ask_missing_body(client):
    response = client.post("/ask", json={})
    assert response.status_code == 422


# ─── Agent routing unit tests ─────────────────────────────────────────────────

def test_appointment_keyword_detection():
    from app.agent import is_appointment_query
    assert is_appointment_query("I want to book an appointment") is True
    assert is_appointment_query("schedule a visit to cardiology") is True
    assert is_appointment_query("What is telehealth?") is False
    assert is_appointment_query("Can I get a refill?") is False


def test_check_available_slots():
    from app.agent import check_available_slots
    result = check_available_slots("Cardiology", "2024-02-01")
    assert result["department"] == "Cardiology"
    assert isinstance(result["available_slots"], list)
    assert len(result["available_slots"]) > 0


def test_check_available_slots_unknown_dept():
    from app.agent import check_available_slots
    result = check_available_slots("UnknownSpecialty")
    # Should fall back to General slots
    assert isinstance(result["available_slots"], list)


# ─── RAG unit tests ───────────────────────────────────────────────────────────

def test_score_to_confidence():
    from app.rag import _score_to_confidence
    from langchain.schema import Document

    high_doc = Document(page_content="test", metadata={"similarity_score": 0.1})
    med_doc = Document(page_content="test", metadata={"similarity_score": 0.45})
    low_doc = Document(page_content="test", metadata={"similarity_score": 0.8})

    assert _score_to_confidence([high_doc]) == "high"
    assert _score_to_confidence([med_doc]) == "medium"
    assert _score_to_confidence([low_doc]) == "low"
    assert _score_to_confidence([]) == "none"


def test_load_documents_missing_dir():
    from app.rag import load_documents
    docs = load_documents("/nonexistent/path")
    assert docs == []


# ─── Config tests ─────────────────────────────────────────────────────────────

def test_settings_defaults():
    from app.config import Settings
    s = Settings()
    assert s.CHUNK_SIZE == 500
    assert s.CHUNK_OVERLAP == 50
    assert s.TOP_K_RETRIEVAL == 5
    assert "mistral" in s.MODEL_NAME
