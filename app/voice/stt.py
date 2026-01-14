"""
Speech-to-Text сервис с поддержкой OpenAI Whisper API и faster-whisper
"""
import os
import logging
import tempfile
from pathlib import Path
from typing import Optional

from app.core.config import settings

logger = logging.getLogger(__name__)


class STTService:
    """Сервис для преобразования речи в текст"""
    
    def __init__(self):
        """Инициализация STT сервиса"""
        self.openai_available = bool(settings.openai_api_key)
        self.faster_whisper_model = None
        
        if self.openai_available:
            logger.info("STT: Using OpenAI Whisper API")
        else:
            logger.info("STT: OpenAI API key not found, will use faster-whisper")
            self._init_faster_whisper()
    
    def _init_faster_whisper(self) -> None:
        """Инициализация faster-whisper для локального STT"""
        try:
            from faster_whisper import WhisperModel
            
            # Используем модель base как компромисс между скоростью и качеством
            model_size = "base"
            logger.info(f"Loading faster-whisper model: {model_size}")
            
            self.faster_whisper_model = WhisperModel(
                model_size,
                device="cpu",
                compute_type="int8"
            )
            logger.info("faster-whisper model loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load faster-whisper: {str(e)}")
            self.faster_whisper_model = None
    
    def transcribe_with_openai(
        self, 
        audio_path: str
    ) -> str:
        """
        Транскрибирует аудио через OpenAI Whisper API
        
        Args:
            audio_path: Путь к аудио файлу
            
        Returns:
            Транскрибированный текст
        """
        try:
            from openai import OpenAI
            
            client = OpenAI(api_key=settings.openai_api_key)
            
            with open(audio_path, 'rb') as audio_file:
                transcript = client.audio.transcriptions.create(
                    model="whisper-1",
                    file=audio_file,
                    response_format="text"
                )
            
            logger.info(f"OpenAI Whisper transcription successful: {len(transcript)} chars")
            return transcript
            
        except Exception as e:
            logger.error(f"OpenAI Whisper API error: {str(e)}")
            raise Exception(f"OpenAI STT failed: {str(e)}")
    
    def transcribe_with_faster_whisper(
        self, 
        audio_path: str
    ) -> str:
        """
        Транскрибирует аудио через faster-whisper локально
        
        Args:
            audio_path: Путь к аудио файлу
            
        Returns:
            Транскрибированный текст
        """
        if self.faster_whisper_model is None:
            raise Exception("faster-whisper model not initialized")
        
        try:
            segments, info = self.faster_whisper_model.transcribe(
                audio_path,
                beam_size=5,
                language=None  # Auto-detect language
            )
            
            # Собираем все сегменты в один текст
            transcript = " ".join([segment.text for segment in segments])
            
            logger.info(
                f"faster-whisper transcription successful: {len(transcript)} chars, "
                f"language: {info.language}"
            )
            return transcript
            
        except Exception as e:
            logger.error(f"faster-whisper error: {str(e)}")
            raise Exception(f"Local STT failed: {str(e)}")
    
    def transcribe_audio(
        self, 
        audio_bytes: bytes, 
        filename: str
    ) -> str:
        """
        Транскрибирует аудио файл в текст
        
        Args:
            audio_bytes: Байты аудио файла
            filename: Имя файла (для определения расширения)
            
        Returns:
            Транскрибированный текст
        """
        # Сохраняем временный файл
        suffix = Path(filename).suffix
        if not suffix:
            suffix = '.wav'
        
        with tempfile.NamedTemporaryFile(
            delete=False, 
            suffix=suffix
        ) as temp_file:
            temp_file.write(audio_bytes)
            temp_path = temp_file.name
        
        try:
            # Пробуем OpenAI API сначала
            if self.openai_available:
                try:
                    return self.transcribe_with_openai(temp_path)
                except Exception as e:
                    logger.warning(f"OpenAI STT failed, trying faster-whisper: {str(e)}")
                    if self.faster_whisper_model is None:
                        self._init_faster_whisper()
            
            # Fallback на faster-whisper
            if self.faster_whisper_model is not None:
                return self.transcribe_with_faster_whisper(temp_path)
            else:
                raise Exception(
                    "No STT service available. Set OPENAI_API_KEY or ensure "
                    "faster-whisper is properly installed"
                )
                
        finally:
            # Удаляем временный файл
            try:
                os.unlink(temp_path)
            except Exception as e:
                logger.warning(f"Failed to delete temp file {temp_path}: {str(e)}")


# Singleton instance
_stt_service: Optional[STTService] = None


def get_stt_service() -> STTService:
    """Возвращает singleton instance STT сервиса"""
    global _stt_service
    if _stt_service is None:
        _stt_service = STTService()
    return _stt_service
