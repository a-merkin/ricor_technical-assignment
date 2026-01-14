"""
Retriever для поиска похожих чанков в FAISS индексе
"""
import json
import logging
from pathlib import Path
from typing import List, Dict, Optional
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

from app.core.config import settings

logger = logging.getLogger(__name__)


class DocumentRetriever:
    """Класс для поиска релевантных чанков в FAISS индексе"""
    
    def __init__(self):
        """Инициализация retriever"""
        self.index_path = Path(settings.index_path)
        self.index_file = self.index_path / "index.faiss"
        self.metadata_file = self.index_path / "metadata.json"
        
        # Инициализация модели для embeddings (та же, что при индексации)
        logger.info(f"Loading embedding model: {settings.embedding_model}")
        self.embedding_model = SentenceTransformer(settings.embedding_model)
        
        # Загружаем индекс и метаданные при инициализации
        self.index: Optional[faiss.Index] = None
        self.metadata: Optional[List[Dict[str, str]]] = None
        self._load_index()
    
    def _load_index(self) -> None:
        """Загружает FAISS индекс и метаданные с диска"""
        try:
            if not self.index_file.exists():
                logger.warning(f"Index file not found: {self.index_file}")
                return
            
            if not self.metadata_file.exists():
                logger.warning(f"Metadata file not found: {self.metadata_file}")
                return
            
            # Загружаем FAISS индекс
            self.index = faiss.read_index(str(self.index_file))
            logger.info(f"Loaded FAISS index with {self.index.ntotal} vectors")
            
            # Загружаем метаданные
            with open(self.metadata_file, 'r', encoding='utf-8') as f:
                self.metadata = json.load(f)
            logger.info(f"Loaded metadata for {len(self.metadata)} chunks")
            
        except Exception as e:
            logger.error(f"Error loading index: {str(e)}", exc_info=True)
            self.index = None
            self.metadata = None
    
    def reload_index(self) -> None:
        """Перезагружает индекс с диска (для обновления после реиндексации)"""
        logger.info("Reloading index...")
        self._load_index()
    
    def is_index_loaded(self) -> bool:
        """Проверяет, загружен ли индекс"""
        return self.index is not None and self.metadata is not None
    
    def retrieve(
        self, 
        query: str, 
        top_k: int = None
    ) -> List[Dict[str, any]]:
        """
        Ищет наиболее релевантные чанки для запроса
        
        Args:
            query: Текст запроса
            top_k: Количество результатов (по умолчанию из settings)
            
        Returns:
            Список словарей с полями: text, source, chunk_id, score
        """
        if top_k is None:
            top_k = settings.default_top_k
        
        # Проверяем, что индекс загружен
        if not self.is_index_loaded():
            logger.warning("Index not loaded, returning empty results")
            return []
        
        try:
            # Создаем embedding для запроса
            query_embedding = self.embedding_model.encode(
                [query],
                convert_to_numpy=True
            )
            
            # Нормализуем если нужно (опционально)
            # faiss.normalize_L2(query_embedding)
            
            # Поиск в FAISS индексе
            # D - distances, I - indices
            distances, indices = self.index.search(
                query_embedding.astype('float32'), 
                min(top_k, self.index.ntotal)
            )
            
            # Формируем результаты
            results = []
            for idx, (distance, chunk_idx) in enumerate(zip(distances[0], indices[0])):
                if chunk_idx == -1:  # FAISS возвращает -1 если не нашел достаточно результатов
                    break
                
                chunk_data = self.metadata[chunk_idx]
                results.append({
                    "text": chunk_data["text"],
                    "source": chunk_data["source"],
                    "chunk_id": chunk_data["chunk_id"],
                    "score": float(distance)  # L2 distance (меньше = лучше)
                })
            
            logger.info(f"Retrieved {len(results)} chunks for query: {query[:50]}...")
            return results
            
        except Exception as e:
            logger.error(f"Error during retrieval: {str(e)}", exc_info=True)
            return []
    
    def get_stats(self) -> Dict[str, any]:
        """
        Возвращает статистику по индексу
        
        Returns:
            Словарь со статистикой
        """
        if not self.is_index_loaded():
            return {
                "index_exists": False,
                "total_chunks": 0,
                "unique_sources": 0
            }
        
        unique_sources = set(chunk["source"] for chunk in self.metadata)
        
        return {
            "index_exists": True,
            "total_chunks": len(self.metadata),
            "unique_sources": len(unique_sources),
            "sources": sorted(list(unique_sources))
        }


# Singleton instance
_retriever: Optional[DocumentRetriever] = None


def get_retriever() -> DocumentRetriever:
    """Возвращает singleton instance retriever"""
    global _retriever
    if _retriever is None:
        _retriever = DocumentRetriever()
    return _retriever
