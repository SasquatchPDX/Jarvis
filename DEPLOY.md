# Quick Deploy: c-beam CASSANDRA on Ubuntu + AMD ROCm

## Prerequisites

1. **Docker** installed
2. **Ollama** running with the model pulled

```bash
# Install Ollama (if not already installed)
curl -fsSL https://ollama.com/install.sh | sh

# Pull the required model
ollama pull gpt-oss:20b
ollama pull nomic-embed-text
```

## Deploy

```bash
# 1. Copy the project folder to the new machine
#    (via scp, rsync, USB, etc.)

# 2. Navigate to the project
cd ~/cbeam_cassandra-main

# 3. Build and run
docker-compose up --build -d

# 4. Run the client
cd client
npm install
npm run dev -- --port 9002
```

## Access

Open https://localhost:9002 in your browser.

## Ports

| Port  | Service |
|-------|---------|
| 7860  | Voice bot (WebRTC) |
| 5001  | API server |
| 9002  | Web UI |
| 11434 | Ollama (host) |

## Commands

```bash
# View logs
docker-compose logs -f

# Stop
docker-compose down

# Restart
docker-compose up -d

# Rebuild after changes
docker-compose up --build -d
```

## Verify Ollama Connection

```bash
# From host
curl http://localhost:11434/api/version

# From inside container
docker exec cbeam-cassandra curl http://host.docker.internal:11434/api/version
```

## Troubleshooting

**Container can't reach Ollama?**
```bash
# Check Ollama is listening on all interfaces
sudo systemctl status ollama

# Or run Ollama with explicit host binding
OLLAMA_HOST=0.0.0.0 ollama serve
```

**Permission denied on Docker?**
```bash
sudo usermod -aG docker $USER
# Then log out and back in
```
