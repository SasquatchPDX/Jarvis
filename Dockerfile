# Multi-stage build for JARVIS AI with AMD ROCm support
# Stage 1: Build the React client
FROM node:20-slim AS client-builder

WORKDIR /app/client
COPY client/package*.json ./
RUN npm ci --legacy-peer-deps

COPY client/ ./
RUN npx vite build

# Stage 2: Python server with ROCm PyTorch for AMD GPU support
# Using official AMD ROCm PyTorch image - includes PyTorch with GPU support
FROM rocm/pytorch:latest

# Install additional system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    espeak-ng \
    libespeak-ng1 \
    libsndfile1 \
    portaudio19-dev \
    build-essential \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Create Linux-compatible requirements (PyTorch already installed in base image)
RUN cat > requirements.txt << 'EOF'
python-dotenv
fastapi[all]
uvicorn
flask
flask-cors
opencv-python-headless>=4.8.0
aiortc
nltk

# Weather MCP server dependencies
mcp>=1.2
httpx>=0.27
python-dateutil>=2.9
pytz

# Linux-compatible Kokoro TTS
kokoro-onnx>=0.4.0
onnxruntime>=1.16.0

# Whisper STT dependencies
soundfile

# Additional dependencies
numpy
loguru
requests
duckdb
icalendar
pandas
PyPDF2
markdown
nano-vectordb
EOF

# Install base dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Install pipecat ecosystem with Whisper support
# pipecat-ai[whisper] installs faster-whisper for NVIDIA CUDA
# openai-whisper uses PyTorch which supports AMD ROCm
RUN pip install --no-cache-dir 'pipecat-ai[openai,deepgram,rime,silero,whisper]' && \
    pip install --no-cache-dir pipecatcloud && \
    pip install --no-cache-dir --no-deps pipecat_ai_small_webrtc_prebuilt && \
    pip install --no-cache-dir openai-whisper

# Models are downloaded at runtime and cached in a volume
# This avoids re-downloading on every rebuild

# Verify pipecat and PyTorch GPU support
RUN python -c "import pipecat; print(f'Pipecat version: {pipecat.__version__}')" && \
    python -c "from pipecat.runner.types import RunnerArguments; print('pipecat.runner OK')" && \
    python -c "import pipecat_ai_small_webrtc_prebuilt; print('WebRTC prebuilt OK')" && \
    python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA available: {torch.cuda.is_available()}')"

# Copy docker utilities
COPY docker/ ./docker/
RUN chmod +x ./docker/entrypoint.sh

# Copy server code
COPY server/ ./server/

# Copy built client
COPY --from=client-builder /app/client/dist ./client/dist

# Create .env file for Docker (using localhost for host networking)
RUN echo "DEFAULT_LLM_PROVIDER=ollama" > ./server/.env && \
    echo "OLLAMA_MODEL=gpt-oss:20b" >> ./server/.env && \
    echo "OLLAMA_BASE_URL=http://localhost:11434/v1" >> ./server/.env && \
    echo "EMBEDDING_BASE_URL=http://localhost:11434" >> ./server/.env

# Create data directories (models downloaded at runtime and cached in volume)
RUN mkdir -p ./server/simple_rag_storage && \
    mkdir -p ./server/knowledge_base && \
    mkdir -p ./server/kokoro_models

# Expose ports (default ports, can be overridden via environment variables)
EXPOSE 7861 5002 9003

WORKDIR /app/server

ENTRYPOINT ["/app/docker/entrypoint.sh"]
# Default port 7861 for Prometheus (7860 is Cassandra)
CMD ["sh", "-c", "python bot.py --transport webrtc --host 0.0.0.0 --port ${BOT_PORT:-7861}"]
