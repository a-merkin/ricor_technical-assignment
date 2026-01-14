"""
LLM клиент с поддержкой OpenAI-compatible API
Поддерживает DeepSeek и OpenAI
"""
import logging
from typing import List, Dict, Optional
from openai import OpenAI

from app.core.config import settings

logger = logging.getLogger(__name__)


class LLMClient:
    """Клиент для взаимодействия с LLM через OpenAI-compatible API"""
    
    def __init__(self):
        """Инициализация клиента на основе конфигурации"""
        self.config = settings.get_llm_config()
        
        # Инициализация OpenAI клиента с custom base_url для DeepSeek
        if self.config["base_url"]:
            self.client = OpenAI(
                api_key=self.config["api_key"],
                base_url=self.config["base_url"]
            )
            logger.info(f"Initialized LLM client with provider: {self.config['provider']}, base_url: {self.config['base_url']}")
        else:
            self.client = OpenAI(api_key=self.config["api_key"])
            logger.info(f"Initialized LLM client with provider: {self.config['provider']}")
        
        self.model = self.config["model"]
    
    def chat_completion(
        self, 
        messages: List[Dict[str, str]], 
        temperature: float = 0.7,
        max_tokens: Optional[int] = None
    ) -> str:
        """
        Выполняет chat completion запрос
        
        Args:
            messages: Список сообщений в формате [{"role": "user", "content": "..."}]
            temperature: Температура генерации (0.0 - 1.0)
            max_tokens: Максимальное количество токенов в ответе
            
        Returns:
            Текст ответа от LLM
        """
        try:
            logger.debug(f"Sending chat completion request with {len(messages)} messages")
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens
            )
            
            answer = response.choices[0].message.content
            logger.debug(f"Received response: {len(answer)} characters")
            
            return answer
            
        except Exception as e:
            logger.error(f"Error in chat completion: {str(e)}", exc_info=True)
            raise Exception(f"LLM request failed: {str(e)}")
    
    def generate_rag_answer(
        self, 
        query: str, 
        contexts: List[Dict[str, str]]
    ) -> str:
        """
        Генерирует ответ на основе query и контекстов из RAG
        
        Args:
            query: Вопрос пользователя
            contexts: Список контекстов с полями text, source, chunk_id
            
        Returns:
            Ответ от LLM
        """
        # Формируем промпт с контекстами
        context_text = "\n\n".join([
            f"[Документ: {ctx['source']}, Часть {ctx['chunk_id']}]\n{ctx['text']}"
            for ctx in contexts
        ])
        
        system_prompt = """Ты - полезный ассистент, который отвечает на вопросы на основе предоставленных документов.

Инструкции:
1. Используй ТОЛЬКО информацию из предоставленных документов для ответа
2. Если в документах нет информации для ответа, честно сообщи об этом
3. Отвечай кратко и по существу
4. Если возможно, ссылайся на источники документов
5. Отвечай на том же языке, на котором задан вопрос"""

        user_prompt = f"""Документы:
{context_text}

Вопрос: {query}

Ответ:"""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        return self.chat_completion(messages, temperature=0.3)


# Singleton instance
_llm_client: Optional[LLMClient] = None


def get_llm_client() -> LLMClient:
    """Возвращает singleton instance LLM клиента"""
    global _llm_client
    if _llm_client is None:
        _llm_client = LLMClient()
    return _llm_client
