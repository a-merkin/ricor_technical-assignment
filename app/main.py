"""
Voice RAG Assistant - FastAPI Application
Главный модуль приложения
"""
import logging
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse

from app.core.config import settings
from app.api.routes import router

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle events для приложения"""
    # Startup
    logger.info("Starting Voice RAG Assistant...")
    
    # Создаем необходимые директории
    directories = [
        settings.docs_path,
        settings.index_path,
        settings.audio_path
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        logger.info(f"Ensured directory exists: {directory}")
    
    # Проверяем конфигурацию LLM
    try:
        llm_config = settings.get_llm_config()
        logger.info(f"LLM configured: provider={llm_config['provider']}, model={llm_config['model']}")
    except ValueError as e:
        logger.error(f"LLM configuration error: {str(e)}")
        logger.error("Please set either (LLM_BASE_URL + LLM_API_KEY) or OPENAI_API_KEY")
    
    # Проверяем Langfuse
    if settings.has_langfuse():
        logger.info("Langfuse tracing enabled")
    else:
        logger.info("Langfuse tracing disabled (set LANGFUSE_* env vars to enable)")
    
    logger.info("Application startup completed")
    
    yield
    
    # Shutdown
    logger.info("Shutting down Voice RAG Assistant...")


# Создаем FastAPI приложение
app = FastAPI(
    title="Voice RAG Assistant",
    description="RAG-система с поддержкой текстовых и голосовых запросов",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware (для тестирования из браузера)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # В production ограничить конкретными доменами
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Подключаем роутер с API endpoints
app.include_router(router, prefix="", tags=["api"])

# Статические файлы для аудио
audio_path = Path(settings.audio_path)
audio_path.mkdir(parents=True, exist_ok=True)

try:
    app.mount(
        "/audio",
        StaticFiles(directory=str(audio_path)),
        name="audio"
    )
    logger.info(f"Mounted static audio files from: {audio_path}")
except Exception as e:
    logger.warning(f"Failed to mount audio static files: {str(e)}")


# Обработчик ошибок
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Глобальный обработчик исключений"""
    logger.error(f"Unhandled exception: {str(exc)}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "detail": "Internal server error",
            "error": str(exc)
        }
    )


# Root endpoint
@app.get("/", tags=["root"])
async def root():
    """
    Корневой endpoint с информацией о приложении
    """
    return {
        "name": "Voice RAG Assistant",
        "version": "1.0.0",
        "description": "RAG-система с поддержкой текстовых и голосовых запросов",
        "endpoints": {
            "health": "GET /health",
            "reindex": "POST /documents/reindex",
            "text_query": "POST /text/query",
            "voice_query": "POST /voice/query"
        },
        "docs": "/docs",
        "redoc": "/redoc"
    }


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
