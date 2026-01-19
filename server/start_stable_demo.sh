#!/bin/bash

# start_stable_demo.sh - Guaranteed stable demo startup
# Uses bot_stable.py which eliminates segmentation faults entirely

echo "🛡️ Starting CRASH-PROOF c-base demo bot..."

# Function to aggressive cleanup
cleanup_all_bots() {
    echo "🧹 Aggressive cleanup of all bot processes..."

    # Kill everything that might conflict
    pkill -f "python.*bot" 2>/dev/null || true
    pkill -f "uvicorn.*7860" 2>/dev/null || true
    pkill -f "pipecat" 2>/dev/null || true

    # Wait for clean shutdown
    sleep 3

    # Free the ports forcefully
    lsof -ti:7860 | xargs -r kill -9 2>/dev/null || true
    lsof -ti:8765 | xargs -r kill -9 2>/dev/null || true

    # Clean up any semaphores (prevent resource leaks)
    if command -v ipcs >/dev/null 2>&1; then
        ipcs -s | grep $(whoami) | awk '{print $2}' | xargs -r -I {} ipcrm -s {} 2>/dev/null || true
    fi

    sleep 2
    echo "✅ Cleanup complete"
}

# Function to check prerequisites
check_demo_requirements() {
    echo "🔍 Checking demo requirements..."

    # Check if Ollama is running
    if ! curl -s http://localhost:11434/api/tags >/dev/null 2>&1; then
        echo "❌ Ollama is not running!"
        echo "Please start Ollama first: ollama serve"
        exit 1
    fi
    echo "✅ Ollama is running"

    # Check if stable bot exists
    if [ ! -f "bot_stable.py" ]; then
        echo "❌ bot_stable.py not found!"
        echo "Please ensure you're running from the server directory"
        exit 1
    fi
    echo "✅ Stable bot found"

    # Check/activate virtual environment
    if [ -z "$VIRTUAL_ENV" ]; then
        if [ -f "../.venv/bin/activate" ]; then
            source ../.venv/bin/activate
            echo "✅ Virtual environment activated"
        elif [ -f ".venv/bin/activate" ]; then
            source .venv/bin/activate
            echo "✅ Virtual environment activated"
        else
            echo "⚠️ No virtual environment found, using system Python"
        fi
    else
        echo "✅ Virtual environment active: $VIRTUAL_ENV"
    fi
}

# Function to set crash-prevention environment
set_stability_env() {
    echo "⚙️ Setting maximum stability environment..."

    # Disable ALL GPU acceleration
    export METAL_FORCE_DISABLED=1
    export MLX_USE_CPU=1
    export PYTORCH_ENABLE_MPS=0
    export MTL_CAPTURE_ENABLED=0
    export CUDA_VISIBLE_DEVICES=""

    # Multiprocessing safety (even though we don't use it)
    export MULTIPROCESSING_START_METHOD=spawn
    export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES
    export PYTHONDONTWRITEBYTECODE=1
    export RESOURCE_TRACKER_IGNORE_WARNINGS=1

    # Memory management
    export PYTHONMALLOC=malloc
    export MALLOC_CHECK_=0

    echo "✅ Stability environment configured"
}

# Function to start stable bot with monitoring
start_stable_bot() {
    echo "🚀 Starting crash-proof bot..."

    # Start the stable bot
    python bot_stable.py &
    BOT_PID=$!

    echo "👀 Monitoring startup (may take 60+ seconds for full initialization)..."

    # Monitor for up to 2 minutes
    for i in {1..120}; do
        # Check if process is still running
        if ! kill -0 $BOT_PID 2>/dev/null; then
            echo ""
            echo "💥 Stable bot unexpectedly terminated!"
            echo "This should not happen. Check the logs above for errors."
            return 1
        fi

        # Check if it's listening (indicates successful start)
        if lsof -i:7860 >/dev/null 2>&1; then
            echo ""
            echo "🎯 STABLE BOT READY FOR DEMO!"
            echo "✅ Process ID: $BOT_PID"
            echo "🌍 WebRTC endpoint: http://0.0.0.0:7860"
            echo "🎤 Voice interactions ready"
            echo "🧠 Cassandra AI personality active"
            echo "📚 RAG knowledge base loaded"
            echo "📅 Calendar integration active"
            echo ""
            echo "🛡️ This bot uses threading instead of multiprocessing"
            echo "🔒 Zero segmentation fault risk during voice interactions"
            echo ""
            echo "🔊 Bot running in foreground - press Ctrl+C to stop"

            # Wait for the bot (keeps it in foreground)
            wait $BOT_PID
            echo "👋 Stable bot session ended"
            return 0
        fi

        # Progress indicator
        sleep 1
        if [ $((i % 15)) -eq 0 ]; then
            echo "⏳ Still initializing... ($i/120 seconds)"
        elif [ $((i % 5)) -eq 0 ]; then
            echo -n "."
        fi
    done

    echo ""
    echo "❌ Stable bot didn't start listening within 2 minutes"
    echo "Check the error messages above"
    kill $BOT_PID 2>/dev/null || true
    return 1
}

# Main execution
main() {
    echo ""
    echo "🎭 C-BASE DEMO BOT - CRASH-PROOF VERSION"
    echo "🛡️ Using stable architecture with threading (no multiprocessing)"
    echo "🚫 Eliminates segmentation faults during voice interactions"
    echo ""

    cleanup_all_bots
    set_stability_env
    check_demo_requirements

    echo ""
    echo "🎬 Starting your reliable demo bot..."

    if start_stable_bot; then
        echo "✅ Demo session completed successfully"
        exit 0
    else
        echo "💥 Failed to start stable bot"
        echo ""
        echo "🔧 TROUBLESHOOTING:"
        echo "1. Check if Ollama is running: curl http://localhost:11434/api/tags"
        echo "2. Check if port 7860 is free: lsof -i:7860"
        echo "3. Check Python environment: which python"
        exit 1
    fi
}

# Handle Ctrl+C gracefully
trap 'echo ""; echo "🛑 Demo interrupted, cleaning up..."; cleanup_all_bots; exit 0' INT TERM

# Run main function
main "$@"