"""
Конфигурация приложения через Pydantic Settings
Загружает переменные окружения из .env файла
"""
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Настройки приложения из переменных окружения"""
    
    # LLM Configuration (DeepSeek primary)
    llm_base_url: Optional[str] = None
    llm_api_key: Optional[str] = None
    llm_model: str = "deepseek-chat"
    
    # OpenAI Configuration (fallback)
    openai_api_key: Optional[str] = None
    openai_model: str = "gpt-3.5-turbo"
    
    # Langfuse Observability (optional)
    langfuse_public_key: Optional[str] = None
    langfuse_secret_key: Optional[str] = None
    langfuse_host: Optional[str] = "https://cloud.langfuse.com"
    
    # Paths
    docs_path: str = "./data/docs"
    index_path: str = "./data/index"
    audio_path: str = "./data/audio"
    
    # RAG Parameters
    chunk_size: int = 1000
    chunk_overlap: int = 100
    default_top_k: int = 4
    
    # Embedding model
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )
    
    def get_llm_config(self) -> dict:
        """Возвращает конфигурацию для LLM клиента"""
        if self.llm_base_url and self.llm_api_key:
            return {
                "provider": "deepseek",
                "base_url": self.llm_base_url,
                "api_key": self.llm_api_key,
                "model": self.llm_model
            }
        elif self.openai_api_key:
            return {
                "provider": "openai",
                "base_url": None,
                "api_key": self.openai_api_key,
                "model": self.openai_model
            }
        else:
            raise ValueError(
                "No LLM configuration found. Set either "
                "(LLM_BASE_URL + LLM_API_KEY) or OPENAI_API_KEY"
            )
    
    def has_langfuse(self) -> bool:
        """Проверяет, настроен ли Langfuse"""
        return bool(
            self.langfuse_public_key 
            and self.langfuse_secret_key 
            and self.langfuse_host
        )


# Singleton instance
settings = Settings()
