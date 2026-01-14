#!/bin/bash
# Скрипт для тестирования API endpoints

set -e

API_URL="${API_URL:-http://localhost:8000}"

echo "Testing Voice RAG Assistant API"
echo "API URL: $API_URL"
echo ""

# Цвета для вывода
GREEN='\033[0;32m'
RED='\033[0;31m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 1. Health Check
echo -e "${BLUE}1. Testing GET /health${NC}"
response=$(curl -s -w "\n%{http_code}" "$API_URL/health")
http_code=$(echo "$response" | tail -n1)
body=$(echo "$response" | sed '$d')

if [ "$http_code" -eq 200 ]; then
    echo -e "${GREEN}[OK] Health check passed${NC}"
    echo "$body" | jq '.'
else
    echo -e "${RED}[FAIL] Health check failed (HTTP $http_code)${NC}"
fi
echo ""

# 2. Reindex Documents
echo -e "${BLUE}2. Testing POST /documents/reindex${NC}"
response=$(curl -s -w "\n%{http_code}" -X POST "$API_URL/documents/reindex")
http_code=$(echo "$response" | tail -n1)
body=$(echo "$response" | sed '$d')

if [ "$http_code" -eq 200 ]; then
    echo -e "${GREEN}[OK] Reindex successful${NC}"
    echo "$body" | jq '.'
else
    echo -e "${RED}[FAIL] Reindex failed (HTTP $http_code)${NC}"
    echo "$body"
fi
echo ""

# 3. Text Query
echo -e "${BLUE}3. Testing POST /text/query${NC}"
response=$(curl -s -w "\n%{http_code}" -X POST "$API_URL/text/query" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Что такое Fastapi?",
    "top_k": 3
  }')
http_code=$(echo "$response" | tail -n1)
body=$(echo "$response" | sed '$d')

if [ "$http_code" -eq 200 ]; then
    echo -e "${GREEN}[OK] Text query successful${NC}"
    echo "$body" | jq '{answer: .answer, contexts_count: (.contexts | length)}'
else
    echo -e "${RED}[FAIL] Text query failed (HTTP $http_code)${NC}"
    echo "$body"
fi
echo ""

# 4. Voice Query (если есть аудио файл)
echo -e "${BLUE}4. Testing POST /voice/query${NC}"

# Проверяем наличие аудио файла
if [ -f "question.wav" ] || [ -f "question.mp3" ] || [ -f "question.m4a" ]; then
    audio_file="question.wav"
    [ ! -f "$audio_file" ] && audio_file="question.mp3"
    [ ! -f "$audio_file" ] && audio_file="question.m4a"
    
    response=$(curl -s -w "\n%{http_code}" -X POST "$API_URL/voice/query" \
      -F "file=@$audio_file" \
      -F "top_k=3")
    http_code=$(echo "$response" | tail -n1)
    body=$(echo "$response" | sed '$d')
    
    if [ "$http_code" -eq 200 ]; then
        echo -e "${GREEN}[OK] Voice query successful${NC}"
        echo "$body" | jq '{transcript, answer_preview: (.answer | .[0:100]), audio_url, contexts_count: (.contexts | length)}'
        
        # Опционально: скачать аудио ответ
        audio_url=$(echo "$body" | jq -r '.audio_url')
        if [ "$audio_url" != "null" ] && [ -n "$audio_url" ]; then
            echo ""
            echo "Downloading audio response..."
            curl -s "$API_URL$audio_url" -o answer.mp3
            echo -e "${GREEN}[OK] Audio saved to answer.mp3${NC}"
            echo "   Play with: afplay answer.mp3 (MacOS) or mpg123 answer.mp3 (Linux)"
        fi
    else
        echo -e "${RED}[FAIL] Voice query failed (HTTP $http_code)${NC}"
        echo "$body"
    fi
else
    echo "[SKIP] Skipped (no audio file found)"
    echo "   Create question.wav, question.mp3, or question.m4a to test voice query"
    echo "   Example (MacOS): rec -r 16000 -c 1 question.wav trim 0 5"
fi
echo ""

# Summary
echo -e "${GREEN}[OK] API testing completed${NC}"
echo ""
echo "Full API documentation: $API_URL/docs"
