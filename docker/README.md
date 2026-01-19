# Docker Deployment for c-beam CASSANDRA

This Docker setup runs c-beam CASSANDRA on Linux, connecting to your local bare-metal Ollama server.

## Prerequisites

1. **Ollama** running on your host machine (bare metal)
   - Install from https://ollama.ai/
   - Pull the required model: `ollama pull gpt-oss:20b`
   - Ensure Ollama is accessible on port 11434

2. **Docker** and **Docker Compose** installed

## Quick Start

```bash
cd ~/cbeam_cassandra-main

# Build and run
docker-compose up --build
```

This will:
- Build the Docker image with Kokoro TTS (ONNX backend for Linux)
- Start the voice bot server on port 7860
- Connect to your host's Ollama server

## Access the UI

Run the client on your host machine:
```bash
cd client
npm install
npm run dev -- --port 9002
```

Then open https://localhost:9002

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│  Docker Container                                            │
│  ┌─────────────────────────────────────────────────────────┐│
│  │  Python Bot Server (port 7860)                          ││
│  │  - WebRTC voice pipeline                                ││
│  │  - Kokoro TTS (ONNX backend)                            ││
│  │  - Whisper STT                                          ││
│  │  - RAG System                                           ││
│  └──────────────────────────┬──────────────────────────────┘│
└─────────────────────────────┼───────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│  Host Machine (Bare Metal)                                   │
│  ┌─────────────────────────────────────────────────────────┐│
│  │  Ollama Server (port 11434)                              ││
│  │  - gpt-oss:20b (LLM)                                     ││
│  │  - nomic-embed-text (embeddings)                         ││
│  └─────────────────────────────────────────────────────────┘│
│  ┌─────────────────────────────────────────────────────────┐│
│  │  React Client (port 9002)                                ││
│  │  - npm run dev                                           ││
│  └─────────────────────────────────────────────────────────┘│
└─────────────────────────────────────────────────────────────┘
```

## Kokoro TTS on Linux

The Docker setup uses **Kokoro ONNX** - a cross-platform version of the Kokoro TTS model. This provides the same high-quality voice synthesis as the original MLX version but runs on Linux via ONNX Runtime.

Fallback chain:
1. Kokoro ONNX (primary)
2. espeak-ng (fallback if ONNX fails)

## Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_BASE_URL` | `http://host.docker.internal:11434/v1` | Ollama API endpoint |
| `OLLAMA_MODEL` | `gpt-oss:20b` | LLM model to use |
| `EMBEDDING_BASE_URL` | `http://host.docker.internal:11434` | Embedding service URL |
| `DISABLE_MLX_WHISPER` | `1` | Use standard Whisper (not MLX) |

## Ports

| Port | Service |
|------|---------|
| 7860 | WebRTC bot server |
| 5001 | API server (model switching) |
| 9002 | Client (run on host) |

## Commands

```bash
# Build and start
docker-compose up --build

# Run in background
docker-compose up -d --build

# View logs
docker-compose logs -f

# Stop
docker-compose down

# Rebuild from scratch
docker-compose build --no-cache
```

## Troubleshooting

### Cannot connect to Ollama

```bash
# Check Ollama is running
curl http://localhost:11434/api/version

# Check model is available
ollama list

# Test from inside container
docker exec cbeam-cassandra curl http://host.docker.internal:11434/api/version
```

### TTS not working

```bash
# Check Kokoro ONNX
docker exec cbeam-cassandra python -c "import kokoro_onnx; print('OK')"

# Check espeak fallback
docker exec cbeam-cassandra espeak-ng --version
```

### WebRTC issues

1. Ensure port 7860 is not blocked
2. Check browser microphone permissions
3. Use HTTPS for production
