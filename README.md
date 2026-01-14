# Voice RAG Assistant MVP

Голосовой RAG-ассистент на базе FastAPI с поддержкой текстовых и голосовых запросов, векторным хранилищем FAISS и интеграцией с LLM (DeepSeek/OpenAI).

##  Возможности

-  **Индексация документов**: автоматическая обработка `.txt` и `.md` файлов
-  **Текстовый поиск**: RAG-система с векторным поиском через FAISS
-  **Голосовые запросы**: загрузка аудио → STT → RAG → TTS → аудио ответ
-  **LLM интеграция**: DeepSeek (приоритет) или OpenAI с автоматическим fallback
-  **STT/TTS**: OpenAI Whisper API или локальный faster-whisper, gTTS или OpenAI TTS
-  **Observability**: опциональное логирование в Langfuse

##  Архитектура

```
Voice RAG Assistant
├── FastAPI (веб-сервер)
├── FAISS (векторное хранилище)
├── sentence-transformers (embeddings)
├── DeepSeek/OpenAI (LLM)
├── Whisper/faster-whisper (STT)
├── gTTS/OpenAI TTS (TTS)
└── Langfuse (трейсинг, опционально)
```

##  Требования

- Python 3.11+
- Docker & Docker Compose (опционально)
- API ключи:
  - DeepSeek API ИЛИ OpenAI API
  - Langfuse (опционально)

##  Быстрый старт

### Вариант 1: Docker Compose (рекомендуется)

1. **Клонируйте репозиторий и настройте окружение**:

```bash
# Скопируйте .env.example
cp .env.example .env

# Отредактируйте .env и добавьте API ключи
nano .env
```

2. **Добавьте документы для индексации**:

```bash
# Положите .txt или .md файлы в data/docs/
cp your-documents.txt data/docs/
```

3. **Запустите приложение**:

```bash
docker-compose up --build
```

4. **Приложение доступно на**: http://localhost:8000

### Вариант 2: Локальный запуск

1. **Установите зависимости**:

```bash
# Создайте виртуальное окружение
python -m venv venv
source venv/bin/activate  # Linux/Mac
# или
venv\Scripts\activate  # Windows

# Установите пакеты
pip install -r requirements.txt
```

2. **Настройте окружение**:

```bash
cp .env.example .env
# Отредактируйте .env файл
```

3. **Запустите приложение**:

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

##  Конфигурация

### Переменные окружения

Создайте файл `.env` на основе `.env.example`:

```bash
# ===== LLM Configuration =====
# Вариант 1: DeepSeek API (приоритет)
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_API_KEY=your_deepseek_api_key
LLM_MODEL=deepseek-chat

# Вариант 2: OpenAI API (fallback)
OPENAI_API_KEY=your_openai_api_key
OPENAI_MODEL=gpt-3.5-turbo

# ===== Langfuse (опционально) =====
LANGFUSE_PUBLIC_KEY=pk-lf-xxx
LANGFUSE_SECRET_KEY=sk-lf-xxx
LANGFUSE_HOST=https://cloud.langfuse.com

# ===== Paths =====
DOCS_PATH=./data/docs
INDEX_PATH=./data/index
AUDIO_PATH=./data/audio

# ===== RAG Parameters =====
CHUNK_SIZE=1000
CHUNK_OVERLAP=100
DEFAULT_TOP_K=4
```

### Fallback стратегии

**LLM**:
- Если задан `LLM_BASE_URL` → использует DeepSeek через OpenAI-compatible API
- Иначе → использует OpenAI API (требуется `OPENAI_API_KEY`)

**STT (Speech-to-Text)**:
- Приоритет: OpenAI Whisper API (если `OPENAI_API_KEY` задан)
- Fallback: faster-whisper локально (автоматически, модель `base`)

**TTS (Text-to-Speech)**:
- Приоритет: gTTS локально (бесплатно, требует интернет)
- Fallback: OpenAI TTS API (если gTTS недоступен)

##  API Endpoints

### GET /health

Проверка статуса приложения и индекса.

```bash
curl http://localhost:8000/health
```

**Ответ**:
```json
{
  "status": "ok",
  "index_exists": true,
  "index_stats": {
    "total_chunks": 42,
    "unique_sources": 3
  }
}
```

### POST /documents/reindex

Переиндексация всех документов из `./data/docs`.

```bash
curl -X POST http://localhost:8000/documents/reindex
```

**Ответ**:
```json
{
  "status": "success",
  "docs_count": 5,
  "chunks_count": 42,
  "message": "Successfully indexed 5 documents into 42 chunks in 3.45s"
}
```

### POST /text/query

Текстовый запрос через RAG.

```bash
curl -X POST http://localhost:8000/text/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Что такое FastAPI?",
    "top_k": 4
  }'
```

**Ответ**:
```json
{
  "answer": "FastAPI - это современный веб-фреймворк для Python...",
  "contexts": [
    {
      "text": "FastAPI является высокопроизводительным...",
      "source": "fastapi_docs.md",
      "chunk_id": 0,
      "score": 0.234
    }
  ],
  "query": "Что такое FastAPI?"
}
```

### POST /voice/query

Голосовой запрос через RAG (аудио → текст → RAG → аудио).

```bash
curl -X POST http://localhost:8000/voice/query \
  -F "file=@question.wav" \
  -F "top_k=4"
```

**Ответ**:
```json
{
  "answer": "FastAPI - это современный веб-фреймворк...",
  "contexts": [...],
  "transcript": "Что такое FastAPI?",
  "audio_url": "/audio/1234567890_abc123.mp3"
}
```

Скачать аудио ответ:
```bash
curl http://localhost:8000/audio/1234567890_abc123.mp3 -o answer.mp3
```

##  Примеры использования

### 1. Подготовка документов

```bash
# Создайте тестовый документ
echo "FastAPI - это современный веб-фреймворк для Python." > data/docs/test.txt
```

### 2. Индексация

```bash
curl -X POST http://localhost:8000/documents/reindex
```

### 3. Текстовый запрос

```bash
curl -X POST http://localhost:8000/text/query \
  -H "Content-Type: application/json" \
  -d '{"query": "Расскажи про FastAPI", "top_k": 3}'
```

### 4. Голосовой запрос

Запишите аудио вопрос (например, `question.wav`) и отправьте:

```bash
curl -X POST http://localhost:8000/voice/query \
  -F "file=@question.wav" \
  -F "top_k=3" \
  -o response.json

# Извлеките URL аудио ответа
cat response.json | jq -r '.audio_url'

# Скачайте аудио ответ
curl http://localhost:8000$(cat response.json | jq -r '.audio_url') -o answer.mp3
```

##  Разработка

### Структура проекта

```
ricor_technical-assignment/
├── app/
│   ├── main.py              # FastAPI приложение
│   ├── core/
│   │   └── config.py        # Конфигурация
│   ├── rag/
│   │   ├── indexer.py       # Индексация документов
│   │   └── retriever.py     # Поиск по индексу
│   ├── llm/
│   │   └── client.py        # LLM клиент
│   ├── voice/
│   │   ├── stt.py           # Speech-to-Text
│   │   └── tts.py           # Text-to-Speech
│   ├── observability/
│   │   └── langfuse.py      # Langfuse трейсинг
│   └── api/
│       └── routes.py        # API endpoints
├── data/
│   ├── docs/                # Входные документы
│   ├── index/               # FAISS индекс
│   └── audio/               # Сгенерированные аудио
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .env.example
└── README.md
```

### Логирование

Приложение логирует в stdout с уровнем INFO:

```bash
# Просмотр логов в Docker
docker-compose logs -f app
```

### Интерактивная документация

- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc
