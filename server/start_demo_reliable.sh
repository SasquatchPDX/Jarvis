#!/bin/bash

# start_demo_reliable.sh - Maximum reliability startup for demos
# This script addresses the specific causes of segmentation faults

echo "🎬 Starting c-base demo bot with maximum reliability..."

# Function to wait for a process to fully terminate
wait_for_termination() {
    local max_attempts=30
    local attempt=0

    while [ $attempt -lt $max_attempts ]; do
        if ! pgrep -f "python.*bot" > /dev/null; then
            echo "✅ All bot processes terminated"
            return 0
        fi
        echo "⏳ Waiting for processes to terminate... ($((attempt + 1))/$max_attempts)"
        sleep 1
        attempt=$((attempt + 1))
    done

    echo "⚠️  Force killing remaining processes..."
    pkill -9 -f "python.*bot"
    sleep 2
}

# Function to check system resources
check_system_resources() {
    echo "🔍 Checking system resources..."

    # Check available memory (basic check)
    if command -v free >/dev/null 2>&1; then
        free -h
    elif command -v vm_stat >/dev/null 2>&1; then
        vm_stat | head -5
    fi

    # Check for semaphore leaks
    if command -v ipcs >/dev/null 2>&1; then
        echo "📊 Semaphore status:"
        ipcs -s 2>/dev/null | head -5 || echo "No semaphores detected"
    fi
}

# Function to set optimal environment
set_crash_prevention_env() {
    echo "⚙️  Setting crash prevention environment..."

    # Disable all GPU acceleration to prevent Metal crashes
    export METAL_FORCE_DISABLED=1
    export MLX_USE_CPU=1
    export PYTORCH_ENABLE_MPS=0
    export MTL_CAPTURE_ENABLED=0
    export CUDA_VISIBLE_DEVICES=""

    # Multiprocessing safety
    export MULTIPROCESSING_START_METHOD=spawn
    export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES
    export PYTHONDONTWRITEBYTECODE=1

    # Resource management
    export RESOURCE_TRACKER_IGNORE_WARNINGS=1
    export MALLOC_CHECK_=0  # Disable malloc checking for performance
    export PYTHONMALLOC=malloc  # Use system malloc instead of Python's

    # Pipecat specific
    export PIPECAT_DISABLE_MULTIPROCESSING=1
    export PIPECAT_LOG_LEVEL=INFO

    echo "✅ Environment configured for maximum stability"
}

# Function to check prerequisites
check_prerequisites() {
    echo "🔍 Checking prerequisites..."

    # Check if Ollama is running
    if ! curl -s http://localhost:11434/api/tags >/dev/null 2>&1; then
        echo "❌ Ollama is not running. Please start it with: ollama serve"
        exit 1
    fi
    echo "✅ Ollama is running"

    # Check if virtual environment is active
    if [ -z "$VIRTUAL_ENV" ]; then
        if [ -f "../venv/bin/activate" ]; then
            echo "🐍 Activating virtual environment..."
            source ../venv/bin/activate
        elif [ -f ".venv/bin/activate" ]; then
            echo "🐍 Activating virtual environment..."
            source .venv/bin/activate
        else
            echo "⚠️  No virtual environment found, using system Python"
        fi
    else
        echo "✅ Virtual environment active: $VIRTUAL_ENV"
    fi

    # Check for bot.py
    if [ ! -f "bot.py" ]; then
        echo "❌ bot.py not found. Please run from the server directory."
        exit 1
    fi
    echo "✅ bot.py found"
}

# Function to aggressive cleanup
aggressive_cleanup() {
    echo "🧹 Performing aggressive cleanup..."

    # Kill all Python processes that might be bots
    pkill -f "python.*bot" 2>/dev/null || true
    pkill -f "uvicorn.*7860" 2>/dev/null || true
    pkill -f "pipecat" 2>/dev/null || true

    # Wait for clean termination
    wait_for_termination

    # Free the ports
    echo "🔌 Freeing ports..."
    lsof -ti:7860 | xargs -r kill -9 2>/dev/null || true
    lsof -ti:8765 | xargs -r kill -9 2>/dev/null || true  # Common Pipecat port

    # Clean up semaphores (macOS/Linux compatible)
    if command -v ipcs >/dev/null 2>&1; then
        echo "🧹 Cleaning semaphores..."
        # Remove semaphores owned by current user (safe)
        ipcs -s | grep $(whoami) | awk '{print $2}' | xargs -r -I {} ipcrm -s {} 2>/dev/null || true
    fi

    # Force garbage collection in Python processes
    python3 -c "import gc; gc.collect()" 2>/dev/null || true

    sleep 3
    echo "✅ Cleanup complete"
}

# Function to start bot with monitoring
start_monitored_bot() {
    echo "🚀 Starting bot with monitoring..."

    # Start bot in background (no timeout needed on macOS)
    python bot.py --host 0.0.0.0 --port 7860 &
    BOT_PID=$!

    # Monitor for the first 60 seconds - calendar initialization takes time
    echo "👀 Monitoring startup (calendar loading can take 30-60 seconds)..."
    for i in {1..60}; do
        if ! kill -0 $BOT_PID 2>/dev/null; then
            echo "💥 Bot crashed during startup!"
            return 1
        fi

        # Check if it's listening on the port (indicates successful start)
        if lsof -i:7860 >/dev/null 2>&1; then
            echo ""
            echo "✅ Bot is listening on port 7860"
            echo "🎯 Demo bot started successfully! PID: $BOT_PID"
            echo "🌍 WebRTC endpoint: http://0.0.0.0:7860"
            echo "🎤 Ready for voice interactions with Cassandra AI"
            echo "📚 Features: RAG knowledge base, c-base calendar, grumpy AI personality"
            echo ""
            echo "🔊 Bot is running in foreground - press Ctrl+C to stop"

            # Wait for the bot process (runs in foreground)
            wait $BOT_PID
            return $?
        fi

        sleep 1
        if [ $((i % 10)) -eq 0 ]; then
            echo "⏳ Still initializing... ($i/60 seconds)"
        else
            echo -n "."
        fi
    done

    echo ""
    echo "⚠️  Bot didn't start listening on port 7860 within 60 seconds"
    echo "This may indicate a system issue. Check the logs above."
    kill $BOT_PID 2>/dev/null || true
    return 1
}

# Main execution
main() {
    check_system_resources
    set_crash_prevention_env
    check_prerequisites
    aggressive_cleanup

    echo ""
    echo "🎭 All systems ready for c-base Cassandra AI demo!"
    echo "📋 Features enabled: RAG knowledge base, calendar integration, voice interaction"
    echo ""

    # Attempt to start the bot
    if start_monitored_bot; then
        echo "🏁 Demo bot session ended normally"
        exit 0
    else
        echo "💥 Demo bot failed to start or crashed"
        echo "🔧 Try running the basic fallback: python -m pipecat.runner.run --transport webrtc --host 0.0.0.0 --port 7860"
        exit 1
    fi
}

# Handle signals gracefully
trap 'echo "🛑 Demo interrupted, cleaning up..."; aggressive_cleanup; exit 0' INT TERM

# Run main function
main "$@"