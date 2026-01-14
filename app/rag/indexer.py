"""
Индексатор документов для RAG системы
Загружает документы, разбивает на чанки, создает embeddings и сохраняет в FAISS
"""
import os
import json
import logging
from pathlib import Path
from typing import List, Dict, Tuple
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from langchain.text_splitter import RecursiveCharacterTextSplitter

from app.core.config import settings

logger = logging.getLogger(__name__)


class DocumentIndexer:
    """Класс для индексации документов и создания FAISS индекса"""
    
    def __init__(self):
        """Инициализация индексатора"""
        self.docs_path = Path(settings.docs_path)
        self.index_path = Path(settings.index_path)
        self.chunk_size = settings.chunk_size
        self.chunk_overlap = settings.chunk_overlap
        
        # Инициализация модели для embeddings
        logger.info(f"Loading embedding model: {settings.embedding_model}")
        self.embedding_model = SentenceTransformer(settings.embedding_model)
        self.embedding_dim = self.embedding_model.get_sentence_embedding_dimension()
        
        # Text splitter для чанкинга
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
    
    def load_documents(self) -> List[Tuple[str, str]]:
        """
        Загружает все документы из директории docs
        
        Returns:
            Список кортежей (содержимое, имя_файла)
        """
        documents = []
        supported_extensions = ['.txt', '.md']
        
        if not self.docs_path.exists():
            logger.warning(f"Documents directory not found: {self.docs_path}")
            return documents
        
        for file_path in self.docs_path.rglob('*'):
            if file_path.is_file() and file_path.suffix in supported_extensions:
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        content = f.read()
                    
                    # Относительный путь от docs_path
                    relative_path = file_path.relative_to(self.docs_path)
                    documents.append((content, str(relative_path)))
                    logger.info(f"Loaded document: {relative_path} ({len(content)} chars)")
                    
                except Exception as e:
                    logger.error(f"Error loading {file_path}: {str(e)}")
        
        return documents
    
    def chunk_documents(
        self, 
        documents: List[Tuple[str, str]]
    ) -> List[Dict[str, str]]:
        """
        Разбивает документы на чанки
        
        Args:
            documents: Список (содержимое, имя_файла)
            
        Returns:
            Список словарей с полями: text, source, chunk_id
        """
        chunks = []
        
        for content, source in documents:
            # Разбиваем на чанки
            doc_chunks = self.text_splitter.split_text(content)
            
            # Добавляем метаданные
            for idx, chunk_text in enumerate(doc_chunks):
                chunks.append({
                    "text": chunk_text,
                    "source": source,
                    "chunk_id": idx
                })
            
            logger.info(f"Document {source} split into {len(doc_chunks)} chunks")
        
        return chunks
    
    def create_embeddings(self, chunks: List[Dict[str, str]]) -> np.ndarray:
        """
        Создает embeddings для всех чанков
        
        Args:
            chunks: Список чанков с текстом
            
        Returns:
            Numpy массив с embeddings
        """
        texts = [chunk["text"] for chunk in chunks]
        
        logger.info(f"Creating embeddings for {len(texts)} chunks...")
        embeddings = self.embedding_model.encode(
            texts,
            show_progress_bar=True,
            convert_to_numpy=True
        )
        
        logger.info(f"Created embeddings with shape: {embeddings.shape}")
        return embeddings
    
    def build_faiss_index(self, embeddings: np.ndarray) -> faiss.Index:
        """
        Создает FAISS индекс из embeddings
        
        Args:
            embeddings: Numpy массив с embeddings
            
        Returns:
            FAISS индекс
        """
        # Используем IndexFlatL2 для точного поиска (простой и надежный)
        index = faiss.IndexFlatL2(self.embedding_dim)
        
        # Нормализуем embeddings для косинусного сходства (опционально)
        # faiss.normalize_L2(embeddings)
        
        index.add(embeddings.astype('float32'))
        logger.info(f"Built FAISS index with {index.ntotal} vectors")
        
        return index
    
    def save_index(
        self, 
        index: faiss.Index, 
        metadata: List[Dict[str, str]]
    ) -> None:
        """
        Сохраняет FAISS индекс и метаданные на диск
        
        Args:
            index: FAISS индекс
            metadata: Метаданные чанков
        """
        # Создаем директорию если не существует
        self.index_path.mkdir(parents=True, exist_ok=True)
        
        # Сохраняем FAISS индекс
        index_file = self.index_path / "index.faiss"
        faiss.write_index(index, str(index_file))
        logger.info(f"Saved FAISS index to {index_file}")
        
        # Сохраняем метаданные
        metadata_file = self.index_path / "metadata.json"
        with open(metadata_file, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
        logger.info(f"Saved metadata to {metadata_file}")
    
    def reindex_documents(self) -> Dict[str, int]:
        """
        Полная переиндексация всех документов
        
        Returns:
            Словарь со статистикой: docs_count, chunks_count
        """
        logger.info("Starting document reindexing...")
        
        # 1. Загружаем документы
        documents = self.load_documents()
        if not documents:
            logger.warning("No documents found to index")
            return {"docs_count": 0, "chunks_count": 0}
        
        # 2. Разбиваем на чанки
        chunks = self.chunk_documents(documents)
        
        # 3. Создаем embeddings
        embeddings = self.create_embeddings(chunks)
        
        # 4. Строим FAISS индекс
        index = self.build_faiss_index(embeddings)
        
        # 5. Сохраняем индекс и метаданные
        self.save_index(index, chunks)
        
        logger.info(
            f"Reindexing completed: {len(documents)} documents, "
            f"{len(chunks)} chunks"
        )
        
        return {
            "docs_count": len(documents),
            "chunks_count": len(chunks)
        }


# Singleton instance
_indexer: DocumentIndexer = None


def get_indexer() -> DocumentIndexer:
    """Возвращает singleton instance индексатора"""
    global _indexer
    if _indexer is None:
        _indexer = DocumentIndexer()
    return _indexer
