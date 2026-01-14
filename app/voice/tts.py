"""
Text-to-Speech сервис с поддержкой gTTS и OpenAI TTS API
"""
import os
import logging
import time
import uuid
from pathlib import Path
from typing import Optional

from app.core.config import settings

logger = logging.getLogger(__name__)


class TTSService:
    """Сервис для преобразования текста в речь"""
    
    def __init__(self):
        """Инициализация TTS сервиса"""
        self.audio_path = Path(settings.audio_path)
        self.audio_path.mkdir(parents=True, exist_ok=True)
        
        self.openai_available = bool(settings.openai_api_key)
        self.gtts_available = self._check_gtts_available()
        
        if self.gtts_available:
            logger.info("TTS: Using gTTS (local)")
        elif self.openai_available:
            logger.info("TTS: Using OpenAI TTS API")
        else:
            logger.warning("TTS: No TTS service available")
    
    def _check_gtts_available(self) -> bool:
        """Проверяет доступность gTTS"""
        try:
            from gtts import gTTS
            return True
        except ImportError:
            logger.warning("gTTS not available")
            return False
    
    def synthesize_with_gtts(self, text: str, output_path: str) -> str:
        """
        Синтезирует речь через gTTS
        
        Args:
            text: Текст для синтеза
            output_path: Путь для сохранения аудио
            
        Returns:
            Путь к созданному файлу
        """
        try:
            from gtts import gTTS
            
            # Определяем язык (упрощенно - по первым символам)
            # gTTS поддерживает auto-detect, но лучше указать явно
            lang = 'ru' if any('\u0400' <= char <= '\u04FF' for char in text[:100]) else 'en'
            
            tts = gTTS(text=text, lang=lang, slow=False)
            tts.save(output_path)
            
            logger.info(f"gTTS synthesis successful: {output_path}, language: {lang}")
            return output_path
            
        except Exception as e:
            logger.error(f"gTTS error: {str(e)}")
            raise Exception(f"gTTS synthesis failed: {str(e)}")
    
    def synthesize_with_openai(self, text: str, output_path: str) -> str:
        """
        Синтезирует речь через OpenAI TTS API
        
        Args:
            text: Текст для синтеза
            output_path: Путь для сохранения аудио
            
        Returns:
            Путь к созданному файлу
        """
        try:
            from openai import OpenAI
            
            client = OpenAI(api_key=settings.openai_api_key)
            
            response = client.audio.speech.create(
                model="tts-1",
                voice="alloy",  # Можно выбрать: alloy, echo, fable, onyx, nova, shimmer
                input=text
            )
            
            # Сохраняем аудио
            response.stream_to_file(output_path)
            
            logger.info(f"OpenAI TTS synthesis successful: {output_path}")
            return output_path
            
        except Exception as e:
            logger.error(f"OpenAI TTS error: {str(e)}")
            raise Exception(f"OpenAI TTS synthesis failed: {str(e)}")
    
    def synthesize_speech(self, text: str) -> str:
        """
        Синтезирует речь из текста
        
        Args:
            text: Текст для синтеза
            
        Returns:
            Относительный путь к аудио файлу (для URL)
        """
        # Генерируем уникальное имя файла
        timestamp = int(time.time())
        unique_id = str(uuid.uuid4())[:8]
        filename = f"{timestamp}_{unique_id}.mp3"
        output_path = self.audio_path / filename
        
        # Ограничиваем длину текста для TTS
        max_length = 4000  # gTTS имеет ограничения
        if len(text) > max_length:
            text = text[:max_length] + "..."
            logger.warning(f"Text truncated to {max_length} characters for TTS")
        
        # Пробуем gTTS сначала (бесплатно и локально)
        if self.gtts_available:
            try:
                self.synthesize_with_gtts(text, str(output_path))
                return filename
            except Exception as e:
                logger.warning(f"gTTS failed, trying OpenAI TTS: {str(e)}")
        
        # Fallback на OpenAI TTS
        if self.openai_available:
            try:
                self.synthesize_with_openai(text, str(output_path))
                return filename
            except Exception as e:
                logger.error(f"OpenAI TTS failed: {str(e)}")
                raise Exception("All TTS services failed")
        
        raise Exception(
            "No TTS service available. Install gTTS or set OPENAI_API_KEY"
        )
    
    def cleanup_old_files(self, max_age_hours: int = 24) -> int:
        """
        Удаляет старые аудио файлы
        
        Args:
            max_age_hours: Максимальный возраст файлов в часах
            
        Returns:
            Количество удаленных файлов
        """
        deleted_count = 0
        current_time = time.time()
        max_age_seconds = max_age_hours * 3600
        
        try:
            for file_path in self.audio_path.glob("*.mp3"):
                file_age = current_time - file_path.stat().st_mtime
                if file_age > max_age_seconds:
                    file_path.unlink()
                    deleted_count += 1
            
            if deleted_count > 0:
                logger.info(f"Cleaned up {deleted_count} old audio files")
                
        except Exception as e:
            logger.error(f"Error during cleanup: {str(e)}")
        
        return deleted_count


# Singleton instance
_tts_service: Optional[TTSService] = None


def get_tts_service() -> TTSService:
    """Возвращает singleton instance TTS сервиса"""
    global _tts_service
    if _tts_service is None:
        _tts_service = TTSService()
    return _tts_service
