"""
API endpoints для Voice RAG Assistant
"""
import logging
import time
from typing import Optional
from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from pydantic import BaseModel, Field

from app.rag.indexer import get_indexer
from app.rag.retriever import get_retriever
from app.llm.client import get_llm_client
from app.voice.stt import get_stt_service
from app.voice.tts import get_tts_service
from app.observability.langfuse import get_tracing_service

logger = logging.getLogger(__name__)

router = APIRouter()


# ===== Request/Response Models =====

class TextQueryRequest(BaseModel):
    """Запрос для текстового поиска"""
    query: str = Field(..., description="Вопрос пользователя", min_length=1)
    top_k: Optional[int] = Field(None, description="Количество контекстов для поиска", ge=1, le=20)


class ContextItem(BaseModel):
    """Элемент контекста из RAG"""
    text: str
    source: str
    chunk_id: int
    score: float


class TextQueryResponse(BaseModel):
    """Ответ на текстовый запрос"""
    answer: str
    contexts: list[ContextItem]
    query: str


class VoiceQueryResponse(BaseModel):
    """Ответ на голосовой запрос"""
    answer: str
    contexts: list[ContextItem]
    transcript: str
    audio_url: str


class ReindexResponse(BaseModel):
    """Ответ на запрос реиндексации"""
    status: str
    docs_count: int
    chunks_count: int
    message: str


class HealthResponse(BaseModel):
    """Ответ health check"""
    status: str
    index_exists: bool
    index_stats: dict


# ===== Endpoints =====

@router.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint
    Проверяет статус приложения и наличие индекса
    """
    try:
        retriever = get_retriever()
        stats = retriever.get_stats()
        
        return HealthResponse(
            status="ok",
            index_exists=stats["index_exists"],
            index_stats=stats
        )
    except Exception as e:
        logger.error(f"Health check error: {str(e)}")
        return HealthResponse(
            status="ok",  # Приложение работает, даже если индекс не готов
            index_exists=False,
            index_stats={"error": str(e)}
        )


@router.post("/documents/reindex", response_model=ReindexResponse)
async def reindex_documents():
    """
    Переиндексация всех документов из ./data/docs
    Создает embeddings и сохраняет FAISS индекс
    """
    try:
        logger.info("Starting document reindexing...")
        start_time = time.time()
        
        indexer = get_indexer()
        result = indexer.reindex_documents()
        
        # Перезагружаем индекс в retriever
        retriever = get_retriever()
        retriever.reload_index()
        
        duration = time.time() - start_time
        
        logger.info(f"Reindexing completed in {duration:.2f}s")
        
        return ReindexResponse(
            status="success",
            docs_count=result["docs_count"],
            chunks_count=result["chunks_count"],
            message=f"Successfully indexed {result['docs_count']} documents "
                   f"into {result['chunks_count']} chunks in {duration:.2f}s"
        )
        
    except Exception as e:
        logger.error(f"Reindexing error: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Reindexing failed: {str(e)}"
        )


@router.post("/text/query", response_model=TextQueryResponse)
async def text_query(request: TextQueryRequest):
    """
    Обрабатывает текстовый запрос через RAG
    1. Retrieval: поиск релевантных чанков
    2. Generation: генерация ответа через LLM
    """
    start_time = time.time()
    tracing = get_tracing_service()
    trace = tracing.create_trace(
        name="text_query",
        metadata={"query": request.query, "top_k": request.top_k},
        tags=["text_query"]
    )
    
    try:
        logger.info(f"Processing text query: {request.query[:100]}...")
        
        # 1. Retrieval
        retriever = get_retriever()
        contexts = retriever.retrieve(
            query=request.query,
            top_k=request.top_k
        )
        
        if not contexts:
            logger.warning("No contexts found for query")
            return TextQueryResponse(
                answer="К сожалению, я не нашел релевантной информации в документах для ответа на ваш вопрос. Пожалуйста, убедитесь, что документы проиндексированы.",
                contexts=[],
                query=request.query
            )
        
        # Трейсим retrieval
        tracing.trace_retrieval(
            trace=trace,
            query=request.query,
            results=contexts,
            metadata={"top_k": len(contexts)}
        )
        
        # 2. Generation
        llm_client = get_llm_client()
        answer = llm_client.generate_rag_answer(
            query=request.query,
            contexts=contexts
        )
        
        # Трейсим LLM call
        tracing.trace_llm_call(
            trace=trace,
            model=llm_client.model,
            input_messages=[{"role": "user", "content": request.query}],
            output_text=answer,
            metadata={"contexts_count": len(contexts)}
        )
        
        # Формируем ответ
        context_items = [
            ContextItem(
                text=ctx["text"],
                source=ctx["source"],
                chunk_id=ctx["chunk_id"],
                score=ctx["score"]
            )
            for ctx in contexts
        ]
        
        duration_ms = (time.time() - start_time) * 1000
        logger.info(f"Text query completed in {duration_ms:.0f}ms")
        
        # Трейсим весь запрос
        tracing.trace_request(
            endpoint="text_query",
            input_data={"query": request.query, "top_k": request.top_k},
            output_data={"answer_length": len(answer), "contexts_count": len(contexts)},
            metadata={"duration_ms": duration_ms}
        )
        
        return TextQueryResponse(
            answer=answer,
            contexts=context_items,
            query=request.query
        )
        
    except Exception as e:
        logger.error(f"Text query error: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Query processing failed: {str(e)}"
        )
    finally:
        tracing.flush()


@router.post("/voice/query", response_model=VoiceQueryResponse)
async def voice_query(
    file: UploadFile = File(..., description="Аудио файл с вопросом"),
    top_k: Optional[int] = Form(None, description="Количество контекстов")
):
    """
    Обрабатывает голосовой запрос через RAG
    1. STT: преобразование аудио в текст
    2. Retrieval: поиск релевантных чанков
    3. Generation: генерация ответа через LLM
    4. TTS: преобразование ответа в речь
    """
    start_time = time.time()
    tracing = get_tracing_service()
    trace = tracing.create_trace(
        name="voice_query",
        metadata={"filename": file.filename, "top_k": top_k},
        tags=["voice_query"]
    )
    
    try:
        logger.info(f"Processing voice query from file: {file.filename}")
        
        # 1. STT - транскрипция аудио
        audio_bytes = await file.read()
        stt_service = get_stt_service()
        transcript = stt_service.transcribe_audio(
            audio_bytes=audio_bytes,
            filename=file.filename
        )
        
        logger.info(f"Transcribed: {transcript[:100]}...")
        
        # Трейсим STT
        trace.span(
            name="stt",
            input={"filename": file.filename, "size_bytes": len(audio_bytes)},
            output={"transcript": transcript},
            metadata={"transcript_length": len(transcript)}
        )
        
        # 2. Retrieval
        retriever = get_retriever()
        contexts = retriever.retrieve(
            query=transcript,
            top_k=top_k
        )
        
        if not contexts:
            logger.warning("No contexts found for voice query")
            answer = "К сожалению, я не нашел релевантной информации в документах для ответа на ваш вопрос."
        else:
            # Трейсим retrieval
            tracing.trace_retrieval(
                trace=trace,
                query=transcript,
                results=contexts,
                metadata={"top_k": len(contexts)}
            )
            
            # 3. Generation
            llm_client = get_llm_client()
            answer = llm_client.generate_rag_answer(
                query=transcript,
                contexts=contexts
            )
            
            # Трейсим LLM call
            tracing.trace_llm_call(
                trace=trace,
                model=llm_client.model,
                input_messages=[{"role": "user", "content": transcript}],
                output_text=answer,
                metadata={"contexts_count": len(contexts)}
            )
        
        # 4. TTS - синтез речи
        tts_service = get_tts_service()
        audio_filename = tts_service.synthesize_speech(answer)
        audio_url = f"/audio/{audio_filename}"
        
        logger.info(f"Generated TTS audio: {audio_filename}")
        
        # Трейсим TTS
        trace.span(
            name="tts",
            input={"text": answer},
            output={"audio_filename": audio_filename},
            metadata={"audio_url": audio_url}
        )
        
        # Формируем ответ
        context_items = [
            ContextItem(
                text=ctx["text"],
                source=ctx["source"],
                chunk_id=ctx["chunk_id"],
                score=ctx["score"]
            )
            for ctx in contexts
        ]
        
        duration_ms = (time.time() - start_time) * 1000
        logger.info(f"Voice query completed in {duration_ms:.0f}ms")
        
        # Трейсим весь запрос
        tracing.trace_request(
            endpoint="voice_query",
            input_data={
                "filename": file.filename,
                "transcript": transcript,
                "top_k": top_k
            },
            output_data={
                "answer_length": len(answer),
                "contexts_count": len(contexts),
                "audio_url": audio_url
            },
            metadata={"duration_ms": duration_ms}
        )
        
        return VoiceQueryResponse(
            answer=answer,
            contexts=context_items,
            transcript=transcript,
            audio_url=audio_url
        )
        
    except Exception as e:
        logger.error(f"Voice query error: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Voice query processing failed: {str(e)}"
        )
    finally:
        tracing.flush()
