import re
from typing import Any

from app.llm import get_llm
from app.prompts import APPOINTMENT_PROMPT
from app.logger import get_logger

logger = get_logger(__name__)

APPOINTMENT_KEYWORDS = {"appointment", "booking", "schedule", "book", "slot", "reserve"}

# Mock appointment data
MOCK_SLOTS = {
    "cardiology":   ["10:00 AM", "11:30 AM", "03:00 PM"],
    "neurology":    ["09:00 AM", "01:00 PM", "04:30 PM"],
    "orthopedics":  ["08:30 AM", "12:00 PM", "02:00 PM"],
    "general":      ["09:30 AM", "10:30 AM", "02:30 PM", "04:00 PM"],
    "dermatology":  ["11:00 AM", "01:30 PM", "03:30 PM"],
}


def is_appointment_query(question: str) -> bool:
    tokens = set(question.lower().split())
    matched = tokens & APPOINTMENT_KEYWORDS
    if matched:
        logger.info(f"Appointment keywords detected: {matched}")
        return True
    return False


def check_available_slots(department: str, date: str = "next available") -> dict:
    dept_key = department.lower().strip()
    slots = MOCK_SLOTS.get(dept_key, MOCK_SLOTS["general"])

    logger.info(f"Fetching slots for department={department}, date={date}")
    return {
        "department": department.title(),
        "date": date,
        "available_slots": slots,
        "booking_note": "Please call reception or use the patient portal to confirm your slot.",
    }


def handle_appointment(question: str) -> dict:
    """Extract department/date via regex, then return mock slots (no LLM call needed)."""
    q_lower = question.lower()

    # Fast keyword-based department detection — no LLM needed
    department = "General"
    for dept in MOCK_SLOTS:
        if dept in q_lower:
            department = dept.title()
            break

    # Simple date extraction: look for "next week", "tomorrow", day names, or default
    date = "next available"
    day_match = re.search(
        r"(tomorrow|next week|monday|tuesday|wednesday|thursday|friday|saturday|sunday)",
        q_lower,
    )
    if day_match:
        date = day_match.group(1).title()

    logger.info(f"Appointment extracted (regex): department={department}, date={date}")
    return check_available_slots(department, date)


def route(question: str) -> dict[str, Any]:
    """
    Router agent:
      - Appointment/booking/schedule queries → appointment handler
      - All others → RAG pipeline
    """
    if is_appointment_query(question):
        logger.info("Routing to: appointment handler")
        result = handle_appointment(question)
        return {"route": "appointment", "result": result}

    logger.info("Routing to: RAG pipeline")
    # Import here to avoid circular at module load time
    from app.rag import answer_question
    result = answer_question(question)
    return {"route": "rag", "result": result}
