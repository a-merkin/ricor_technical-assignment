# Voice RAG Assistant Dockerfile
FROM python:3.11-slim

# Устанавливаем рабочую директорию
WORKDIR /app

# Устанавливаем системные зависимости
# Для aarch64 нет wheels для av, поэтому нужны зависимости для сборки из исходников
RUN apt-get update && apt-get install -y \
    libsndfile1 \
    gcc \
    g++ \
    pkg-config \
    libavcodec-dev \
    libavformat-dev \
    libavutil-dev \
    libavdevice-dev \
    libavfilter-dev \
    libswscale-dev \
    libswresample-dev \
    python3-dev \
    && rm -rf /var/lib/apt/lists/*

# Копируем requirements и устанавливаем Python зависимости
COPY requirements.txt .

# Обновляем pip
RUN pip install --upgrade pip

# Устанавливаем зависимости
# PyAV 13+ совместим с FFmpeg 6.x/7.x (избегаем проблем с channel_layout)
RUN pip install --no-cache-dir -r requirements.txt

# Копируем код приложения
COPY app/ ./app/

# Создаем директории для данных
RUN mkdir -p data/docs data/index data/audio

# Экспонируем порт
EXPOSE 8000

# Переменные окружения по умолчанию
ENV PYTHONUNBUFFERED=1
ENV DOCS_PATH=./data/docs
ENV INDEX_PATH=./data/index
ENV AUDIO_PATH=./data/audio

# Команда запуска
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
