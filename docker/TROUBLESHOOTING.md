# Docker Deployment Troubleshooting Log

## Core Problem

The cbeam_cassandra codebase has **incompatible pipecat version requirements**:

| Feature | pipecat 0.0.76 | pipecat 0.0.99+ |
|---------|----------------|-----------------|
| `StopInterruptionFrame` | ✅ Available | ❌ Removed |
| `pipecat.runner` module | ❌ Not available | ✅ Available |

**The code requires BOTH features**, which don't exist in any single pipecat version.

---

## All Failed Attempts

### Attempt 1: Pin pipecat to 0.0.76
```dockerfile
pip install 'pipecat-ai[openai,deepgram,rime,silero]==0.0.76'
```
**Result**: `ModuleNotFoundError: No module named 'pipecat.runner'`

### Attempt 2: Use latest pipecat (0.0.99)
```dockerfile
pip install 'pipecat-ai[openai,deepgram,rime,silero]'
```
**Result**: `ImportError: cannot import name 'StopInterruptionFrame'`

### Attempt 3: Patch out StopInterruptionFrame at runtime via entrypoint.sh
```bash
python3 << 'PYTHON_PATCH'
content = re.sub(r'StopInterruptionFrame', '', content)
PYTHON_PATCH
```
**Result**: Still shows pipecat 0.0.76 - `pipecat_ai_small_webrtc_prebuilt` forces old version

### Attempt 4: Force reinstall pipecat after prebuilt package
```dockerfile
pip install --force-reinstall --no-deps 'pipecat-ai>=0.0.90'
```
**Result**: Still shows "Pipecat 0.0.76" at runtime

### Attempt 5: Various Docker cache clearing
```bash
docker builder prune -f
docker build --no-cache
docker rmi cbeam-cassandra
```
**Result**: Container still runs with pipecat 0.0.76

### Attempt 6: Remove StopInterruptionFrame from source files + skip pipecat_ai_small_webrtc_prebuilt
- Edited `server/bot.py` to remove StopInterruptionFrame imports/usage
- Edited `server/server.py` to remove StopInterruptionFrame imports/usage
- Changed Dockerfile to use `pipecat-ai[small-webrtc]` instead of `pipecat_ai_small_webrtc_prebuilt`

```dockerfile
RUN pip install --no-cache-dir 'pipecat-ai[openai,deepgram,rime,silero,small-webrtc]'
```
**Result**: STILL shows "Pipecat 0.0.76" at runtime - Docker cache issue persists

---

## Critical Issue: Docker Not Using New Builds

Despite all Dockerfile changes, the container CONSISTENTLY shows:
```
Pipecat 0.0.76 (Python 3.12.12)
```

This indicates Docker is NOT actually rebuilding with our changes. Possible causes:
1. docker-compose is using a named/tagged image that wasn't removed
2. There's a layer cache that `--no-cache` isn't clearing
3. The image name in docker-compose.yml doesn't match what we're building

---

## Commands to Completely Reset Docker

```bash
# Stop everything
sudo docker-compose down

# Remove ALL cbeam-related images
sudo docker images | grep -E "cbeam|cassandra" | awk '{print $3}' | xargs -r sudo docker rmi -f

# Remove the compose project images specifically
sudo docker rmi cbeam-cassandra 2>/dev/null
sudo docker rmi cbeam_cassandra-main-cbeam-cassandra 2>/dev/null
sudo docker rmi cbeam_cassandra-main_cbeam-cassandra 2>/dev/null

# Prune ALL build cache
sudo docker builder prune -af

# Remove volumes
sudo docker volume rm cbeam_cassandra-main_cbeam-data 2>/dev/null
sudo docker volume rm cbeam_cassandra-main_cbeam-conversations 2>/dev/null
sudo docker volume rm cbeam_cassandra-main_cbeam-calendar 2>/dev/null

# Verify no cbeam images remain
sudo docker images | grep -i cbeam
```

---

## Potential Solutions Not Yet Tried

### Solution A: Use docker-compose build explicitly
```bash
sudo docker-compose build --no-cache
sudo docker-compose up
```

### Solution B: Specify image name in docker-compose.yml
Ensure docker-compose.yml has:
```yaml
services:
  cbeam-cassandra:
    image: cbeam-cassandra:latest
    build:
      context: .
```

### Solution C: Build with explicit tag and verify
```bash
sudo docker build --no-cache -t cbeam-test:v1 .
sudo docker run --rm cbeam-test:v1 python -c "import pipecat; print(pipecat.__version__)"
```
This will confirm if the build itself is correct before docker-compose gets involved.

### Solution D: Check if pipecatcloud is also pinning pipecat
```bash
pip show pipecatcloud | grep Requires
```

### Solution E: Install pipecat FIRST, then other packages
```dockerfile
RUN pip install 'pipecat-ai[openai,deepgram,rime,silero]>=0.0.90'
RUN pip install pipecatcloud --no-deps
```

---

## Files Modified So Far

1. `server/bot.py` - Removed StopInterruptionFrame (lines 306-309, 945-958)
2. `server/server.py` - Removed StopInterruptionFrame (lines 17-21, 350-359)
3. `Dockerfile` - Multiple iterations
4. `docker/entrypoint.sh` - Multiple iterations
5. `docker/linux_kokoro_tts.py` - Created for Linux TTS support

---

## Next Debugging Steps

1. **Verify the build output** - Check what version pip actually installs during build
2. **Test image directly** - Run the built image with a simple python command to check pipecat version
3. **Check docker-compose image resolution** - Ensure compose is using our built image
