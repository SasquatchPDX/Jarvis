# JARVIS - Voice AI Assistant

## Running on Prometheus (Ubuntu + AMD ROCm)

**JARVIS** is an intelligent AI assistant with professional charm and dry wit. Inspired by the iconic AI from Iron Man, JARVIS combines sophisticated intelligence with subtle British humor.

## Features

- **Real-time Voice Interaction** - Seamless STT/TTS pipeline with WebRTC
- **AMD GPU Acceleration** - PyTorch with ROCm for Whisper STT (large-v3 model)
- **External Knowledge Base** - Growing document store mounted from host
- **Local AI Processing** - Powered by gpt-oss (20B/120B models) via Ollama
- **RAG System** - Vector search with automatic embeddings
- **Blue Terminal UI** - Sci-fi themed React frontend
- **High-Quality TTS** - Kokoro ONNX for Linux-native text-to-speech

The entire system runs locally, ensuring privacy and low latency.

## System Requirements

- **OS**: Ubuntu 22.04 or 24.04
- **GPU**: AMD GPU with ROCm support (RX 6000/7000 series, MI series)
- **RAM**: 16GB+ recommended
- **VRAM**: 8GB+ for Whisper large-v3 model
- **Docker**: 20.10+ with GPU support
- **Ollama**: Running on host

## Quick Start

### 1. Install Prerequisites

**Ollama** (runs on host):
```bash
curl -fsSL https://ollama.com/install.sh | sh

# Pull the required models
ollama pull gpt-oss:20b
ollama pull nomic-embed-text
```

### 2. Build and Run

```bash
cd ~/prometheus_ai

# Build the Docker image
docker-compose up --build -d

# View logs
docker-compose logs -f
```

First startup downloads AI models (~3GB total) which are cached for future runs.

### 3. Run the Web Client

```bash
cd client
npm install
npm run dev -- --port 9003
```

### 4. Access JARVIS

Open **https://localhost:9003** in your browser.

## Knowledge Base

JARVIS uses an **external knowledge base** mounted from your host system:

```
/home/prometheus/prometheus_knowledge_base/
```

### Adding Documents

Simply add files to the knowledge base folder:
- Supported formats: `.txt`, `.md`, `.pdf`
- Documents are automatically chunked and embedded

### Re-indexing

After adding new documents, re-index the RAG system:

```bash
docker exec prometheus-ai python -c \
  "from simple_rag_system import initialize_simple_rag; initialize_simple_rag()"
```

## Port Reference

| Port | Service | Notes |
|------|---------|-------|
| 7861 | Voice bot (WebRTC) | Main voice interface |
| 5002 | API server | LLM provider switching |
| 9003 | Web UI (Vite) | Client dev server |
| 11434 | Ollama | Runs on host |

## Running Alongside Cassandra

JARVIS uses different ports so it can run simultaneously with Cassandra:

| Service | Cassandra | JARVIS |
|---------|-----------|--------|
| WebRTC | 7860 | 7861 |
| API | 5001 | 5002 |
| Web UI | 9002 | 9003 |

```bash
# Start both
cd ~/cbeam_cassandra-main && docker-compose up -d
cd ~/prometheus_ai && docker-compose up -d
```

## Docker Configuration

### AMD ROCm GPU Passthrough

```yaml
devices:
  - /dev/kfd:/dev/kfd
  - /dev/dri:/dev/dri
group_add:
  - video
environment:
  - HIP_VISIBLE_DEVICES=0
  - HSA_OVERRIDE_GFX_VERSION=11.0.0  # RDNA3 (RX 7000)
```

For RDNA2 (RX 6000): Change to `HSA_OVERRIDE_GFX_VERSION=10.3.0`

### Persistent Volumes

```yaml
volumes:
  - prometheus-data:/app/server/simple_rag_storage
  - prometheus-conversations:/app/server/data
  - /home/prometheus/prometheus_knowledge_base:/app/server/knowledge_base
  - prometheus-models:/root/.cache
```

## Commands Reference

```bash
# Start container
docker-compose up -d

# View logs
docker-compose logs -f

# Stop container
docker-compose down

# Rebuild after changes
docker-compose up --build -d

# Check GPU detection
docker exec prometheus-ai python -c "import torch; print(f'GPU: {torch.cuda.is_available()}')"

# Enter container shell
docker exec -it prometheus-ai bash

# Re-index knowledge base
docker exec prometheus-ai python -c \
  "from simple_rag_system import initialize_simple_rag; initialize_simple_rag()"
```

## Configuration

### Environment Variables

Set in `docker-compose.yml`:

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_MODEL` | gpt-oss:20b | Chat model |
| `BOT_PORT` | 7861 | WebRTC port |
| `API_PORT` | 5002 | API server port |
| `HIP_VISIBLE_DEVICES` | 0 | GPU device index |
| `HSA_OVERRIDE_GFX_VERSION` | 11.0.0 | ROCm GPU arch |

### LLM Models
- **Primary**: gpt-oss:20b (default)
- **Large**: gpt-oss:120b (higher quality)
- **Embeddings**: nomic-embed-text

## Troubleshooting

### GPU Not Detected

```bash
rocm-smi
ls -la /dev/kfd
groups $USER  # should include 'video' and 'render'
```

### Ollama Connection Issues

```bash
systemctl status ollama
curl http://localhost:11434/api/version
```

### WebRTC Issues

- Check port 7861 is not blocked
- Verify microphone permissions in browser

## Credits

Built with:
- [Pipecat](https://pipecat.ai/) - Voice AI framework
- [Ollama](https://ollama.ai/) - Local LLM runtime
- [OpenAI Whisper](https://github.com/openai/whisper) - Speech recognition
- [Kokoro ONNX](https://github.com/thewh1teagle/kokoro-onnx) - Text-to-speech
- [AMD ROCm](https://rocm.docs.amd.com/) - GPU compute platform
