from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    MODEL_NAME: str = "mistral"
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 100
    OLLAMA_BASE_URL: str = "http://ollama:11434"
    DATA_DIR: str = "data"
    VECTOR_STORE_DIR: str = "vector_store"
    TOP_K_RETRIEVAL: int = 3
    LOG_LEVEL: str = "INFO"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


@lru_cache()
def get_settings() -> Settings:
    return Settings()
