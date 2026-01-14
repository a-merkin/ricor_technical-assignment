"""
Langfuse интеграция для observability и трейсинга
Graceful fallback если Langfuse не настроен
"""
import logging
from typing import Optional, Dict, Any
from datetime import datetime

from app.core.config import settings

logger = logging.getLogger(__name__)


class TracingService:
    """Сервис для трейсинга запросов через Langfuse"""
    
    def __init__(self):
        """Инициализация трейсинг сервиса"""
        self.enabled = False
        self.langfuse = None
        self._warning_shown = False
        
        # Проверяем наличие конфигурации Langfuse
        if settings.has_langfuse():
            self._init_langfuse()
        else:
            logger.info(
                "Langfuse not configured. Tracing disabled. "
                "Set LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, and LANGFUSE_HOST to enable."
            )
    
    def _init_langfuse(self) -> None:
        """Инициализация Langfuse клиента"""
        try:
            from langfuse import Langfuse
            
            self.langfuse = Langfuse(
                public_key=settings.langfuse_public_key,
                secret_key=settings.langfuse_secret_key,
                host=settings.langfuse_host
            )
            self.enabled = True
            logger.info("Langfuse tracing enabled")
            
        except ImportError:
            logger.warning("Langfuse library not installed. Tracing disabled.")
        except Exception as e:
            logger.warning(f"Failed to initialize Langfuse: {str(e)}. Tracing disabled.")
    
    def _show_warning_once(self) -> None:
        """Показывает предупреждение один раз"""
        if not self._warning_shown:
            logger.debug("Tracing is disabled (Langfuse not configured)")
            self._warning_shown = True
    
    def create_trace(
        self,
        name: str,
        user_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        tags: Optional[list] = None
    ):
        """
        Создает новый trace
        
        Args:
            name: Имя trace
            user_id: ID пользователя (опционально)
            metadata: Метаданные trace
            tags: Теги для trace
            
        Returns:
            Trace object или None если трейсинг отключен
        """
        if not self.enabled:
            self._show_warning_once()
            return NoOpTrace()
        
        try:
            trace = self.langfuse.trace(
                name=name,
                user_id=user_id,
                metadata=metadata or {},
                tags=tags or []
            )
            return trace
            
        except Exception as e:
            logger.error(f"Error creating trace: {str(e)}")
            return NoOpTrace()
    
    def trace_request(
        self,
        endpoint: str,
        input_data: Dict[str, Any],
        output_data: Dict[str, Any],
        metadata: Optional[Dict[str, Any]] = None,
        duration_ms: Optional[float] = None
    ) -> None:
        """
        Трейсит HTTP запрос
        
        Args:
            endpoint: Название endpoint
            input_data: Входные данные
            output_data: Выходные данные
            metadata: Дополнительные метаданные
            duration_ms: Длительность запроса в миллисекундах
        """
        if not self.enabled:
            return
        
        try:
            trace_metadata = metadata or {}
            if duration_ms:
                trace_metadata["duration_ms"] = duration_ms
            
            trace = self.create_trace(
                name=endpoint,
                metadata=trace_metadata,
                tags=["api_request"]
            )
            
            # Добавляем span для запроса
            trace.span(
                name=f"{endpoint}_processing",
                input=input_data,
                output=output_data,
                metadata=trace_metadata
            )
            
        except Exception as e:
            logger.error(f"Error tracing request: {str(e)}")
    
    def trace_llm_call(
        self,
        trace,
        model: str,
        input_messages: list,
        output_text: str,
        metadata: Optional[Dict[str, Any]] = None
    ):
        """
        Трейсит LLM запрос
        
        Args:
            trace: Trace object
            model: Название модели
            input_messages: Входные сообщения
            output_text: Выходной текст
            metadata: Дополнительные метаданные
            
        Returns:
            Generation object или None
        """
        if not self.enabled or isinstance(trace, NoOpTrace):
            return None
        
        try:
            generation = trace.generation(
                name="llm_call",
                model=model,
                input=input_messages,
                output=output_text,
                metadata=metadata or {}
            )
            return generation
            
        except Exception as e:
            logger.error(f"Error tracing LLM call: {str(e)}")
            return None
    
    def trace_retrieval(
        self,
        trace,
        query: str,
        results: list,
        metadata: Optional[Dict[str, Any]] = None
    ):
        """
        Трейсит RAG retrieval
        
        Args:
            trace: Trace object
            query: Поисковый запрос
            results: Результаты поиска
            metadata: Дополнительные метаданные
            
        Returns:
            Span object или None
        """
        if not self.enabled or isinstance(trace, NoOpTrace):
            return None
        
        try:
            span = trace.span(
                name="rag_retrieval",
                input={"query": query},
                output={"results_count": len(results), "results": results},
                metadata=metadata or {}
            )
            return span
            
        except Exception as e:
            logger.error(f"Error tracing retrieval: {str(e)}")
            return None
    
    def flush(self) -> None:
        """Отправляет все накопленные события в Langfuse"""
        if self.enabled and self.langfuse:
            try:
                self.langfuse.flush()
            except Exception as e:
                logger.error(f"Error flushing Langfuse: {str(e)}")


class NoOpTrace:
    """No-op trace для использования когда Langfuse отключен"""
    
    def span(self, *args, **kwargs):
        """No-op span"""
        return self
    
    def generation(self, *args, **kwargs):
        """No-op generation"""
        return self
    
    def event(self, *args, **kwargs):
        """No-op event"""
        return self
    
    def score(self, *args, **kwargs):
        """No-op score"""
        return self
    
    def update(self, *args, **kwargs):
        """No-op update"""
        return self


# Singleton instance
_tracing_service: Optional[TracingService] = None


def get_tracing_service() -> TracingService:
    """Возвращает singleton instance трейсинг сервиса"""
    global _tracing_service
    if _tracing_service is None:
        _tracing_service = TracingService()
    return _tracing_service
