# from pydantic import BaseSettings
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    LLM_BACKEND: str = "transformers" # or "ollama"
    LLM_MODEL: str = "google/flan-t5-small"
    INDEX_DIR: str = "data/index"
    TOP_K: int = 4
    LLM_TASK: str = "text2text-generation"
    MAX_NEW_TOKENS: int = 128
    TEMPERATURE: float = 0.2
    CHUNK_SIZE: int = 800
    CHUNK_OVERLAP: int = 100
    OLLAMA_URL: str = "http://ollama:11434"

settings = Settings()