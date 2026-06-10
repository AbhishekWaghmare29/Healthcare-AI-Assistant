from langchain_ollama import OllamaLLM
from app.config import get_settings
from app.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()

_llm = None


def get_llm() -> OllamaLLM:
    global _llm
    if _llm is None:
        logger.info(f"Initializing Ollama LLM: {settings.MODEL_NAME} @ {settings.OLLAMA_BASE_URL}")
        _llm = OllamaLLM(
            model=settings.MODEL_NAME,
            base_url=settings.OLLAMA_BASE_URL,
            temperature=0.1,
            num_predict=512,
            request_timeout=120.0,
        )
        logger.info("LLM initialized successfully")
    return _llm
