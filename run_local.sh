#!/bin/bash
# Скрипт для локального запуска приложения

set -e

echo "Starting Voice RAG Assistant locally..."

# Проверка Python версии
python_version=$(python --version 2>&1 | grep -oP '\d+\.\d+' | head -1)
echo "Python version: $python_version"

# Проверка наличия .env файла
if [ ! -f .env ]; then
    echo "[WARN] .env file not found. Copying from .env.example..."
    cp .env.example .env
    echo "[INFO] Please edit .env file with your API keys before running."
    exit 1
fi

# Создание директорий
mkdir -p data/docs data/index data/audio
echo "[OK] Created data directories"

# Проверка виртуального окружения
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python -m venv venv
fi

# Активация виртуального окружения
source venv/bin/activate

# Установка зависимостей
echo "Installing dependencies..."
pip install -r requirements.txt

# Запуск приложения
echo "Starting application on http://localhost:8000"
echo "Documentation: http://localhost:8000/docs"
echo ""
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
