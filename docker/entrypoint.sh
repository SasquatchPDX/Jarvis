#!/bin/bash
set -e

echo "=== JARVIS AI Docker Startup ==="

# Check GPU availability and PyTorch configuration
echo "Checking GPU availability..."
python -c "
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
print(f'HIP version: {getattr(torch.version, \"hip\", None)}')
print(f'CUDA version: {getattr(torch.version, \"cuda\", None)}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'GPU count: {torch.cuda.device_count()}')
    if torch.version.hip:
        print('Backend: AMD ROCm (HIP)')
    else:
        print('Backend: NVIDIA CUDA')
else:
    print('No GPU detected - will use CPU')
" 2>/dev/null || echo "⚠️ PyTorch check failed"

# Download Whisper models if not cached (first run only)
echo "Checking Whisper model cache..."

# large-v3 is the best quality model for GPU
if [ ! -f /root/.cache/whisper/large-v3.pt ]; then
    echo "📥 Downloading Whisper large-v3 model (best accuracy, first run will be cached)..."
    python -c "import whisper; whisper.load_model('large-v3')" 2>/dev/null && echo "✅ Whisper large-v3 model cached" || echo "⚠️ Whisper large-v3 download failed"
else
    echo "✅ Whisper large-v3 model already cached"
fi

# medium is fallback for CPU
if [ ! -f /root/.cache/whisper/medium.pt ]; then
    echo "📥 Downloading Whisper medium model (CPU fallback, first run will be cached)..."
    python -c "import whisper; whisper.load_model('medium')" 2>/dev/null && echo "✅ Whisper medium model cached" || echo "⚠️ Whisper medium download failed"
else
    echo "✅ Whisper medium model already cached"
fi

# Download Kokoro TTS models if not cached
KOKORO_CACHE="/root/.cache/kokoro"
mkdir -p "$KOKORO_CACHE"

echo "Checking Kokoro TTS model cache..."
if [ ! -f "$KOKORO_CACHE/kokoro-v1.0.onnx" ]; then
    echo "📥 Downloading Kokoro ONNX model (first run, will be cached)..."
    curl -L -o "$KOKORO_CACHE/kokoro-v1.0.onnx" \
        https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx \
        && echo "✅ Kokoro model cached" || echo "⚠️ Kokoro model download failed"
else
    echo "✅ Kokoro ONNX model already cached"
fi

if [ ! -f "$KOKORO_CACHE/voices-v1.0.bin" ]; then
    echo "📥 Downloading Kokoro voices (first run, will be cached)..."
    curl -L -o "$KOKORO_CACHE/voices-v1.0.bin" \
        https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin \
        && echo "✅ Kokoro voices cached" || echo "⚠️ Kokoro voices download failed"
else
    echo "✅ Kokoro voices already cached"
fi

# Link cached models to expected location
ln -sf "$KOKORO_CACHE/kokoro-v1.0.onnx" /app/server/kokoro_models/kokoro-v1.0.onnx
ln -sf "$KOKORO_CACHE/voices-v1.0.bin" /app/server/kokoro_models/voices-v1.0.bin

# Patch Kokoro TTS to use Linux-compatible version
echo "Patching Kokoro TTS for Linux compatibility..."
cp /app/docker/linux_kokoro_tts.py /app/server/kokoro_tts.py

# Create MLX compatibility stubs
cat > /app/server/mlx_compatibility.py << 'EOF'
"""Stub module for MLX compatibility on Linux."""
PATCHES_APPLIED = False
def apply_mlx_compatibility_patches():
    return False
EOF

echo "Patches applied successfully."

# Verify Kokoro TTS model files exist
if [ -f /app/server/kokoro_models/kokoro-v1.0.onnx ] && [ -f /app/server/kokoro_models/voices-v1.0.bin ]; then
    echo "✅ Kokoro TTS model files found - using af_heart voice"
else
    echo "⚠️ Kokoro TTS model files not found - TTS will use fallback (espeak)"
fi

# Create data directory for persistent storage (conversations, calendar)
mkdir -p /app/server/data
echo "Data directory created/verified."

# Wait for Ollama to be available and ensure embedding model exists
echo "Checking Ollama availability for RAG embeddings..."
OLLAMA_URL="${EMBEDDING_BASE_URL:-http://localhost:11434}"
OLLAMA_READY=false
for i in {1..10}; do
    if curl -s "${OLLAMA_URL}/api/tags" > /dev/null 2>&1; then
        OLLAMA_READY=true
        echo "✅ Ollama is accessible at ${OLLAMA_URL}"
        break
    fi
    echo "⏳ Waiting for Ollama... (attempt $i/10)"
    sleep 3
done

if [ "$OLLAMA_READY" = true ]; then
    # Check if embedding model is available, pull if not
    if ! curl -s "${OLLAMA_URL}/api/tags" | grep -q "nomic-embed-text"; then
        echo "📥 Pulling nomic-embed-text embedding model..."
        curl -s "${OLLAMA_URL}/api/pull" -d '{"name": "nomic-embed-text"}' > /dev/null 2>&1 || echo "⚠️ Could not pull embedding model"
    else
        echo "✅ nomic-embed-text embedding model available"
    fi

    # Initialize the RAG system if needed
    if [ ! -f /app/server/simple_rag_storage/knowledge_vectors.json ]; then
        echo "🔧 Initializing RAG system with knowledge base..."
        cd /app/server
        python -c "from simple_rag_system import initialize_simple_rag; initialize_simple_rag()" || echo "⚠️ RAG initialization failed"
    else
        echo "✅ RAG system already initialized"
    fi
else
    echo "⚠️ Ollama not available - RAG system will not be initialized"
    echo "⚠️ Make sure Ollama is running and accessible at ${OLLAMA_URL}"
fi

# Initialize calendar if needed (use CALENDAR_DB_PATH env var or default)
CALENDAR_PATH="${CALENDAR_DB_PATH:-/app/server/data/calendar.duckdb}"
if [ ! -f "$CALENDAR_PATH" ]; then
    echo "Initializing calendar database at $CALENDAR_PATH..."
    cd /app/server
    python -c "from txt2sql_calendar import init_calendar_db_from_ical; init_calendar_db_from_ical()" 2>/dev/null || echo "Calendar init skipped"
fi

echo "Starting JARVIS..."
exec "$@"
