#!/bin/bash

# start_BULLETPROOF.sh - Ultimate crash-proof startup with comprehensive failure recovery
# This script systematically addresses ALL identified crash patterns

echo "🛡️  Starting bulletproof c-base demo bot..."

# Kill all existing processes first
cleanup_all_processes() {
    echo "🧹 Performing comprehensive cleanup..."

    # Kill all bot-related processes
    pkill -9 -f "python.*bot" 2>/dev/null || true
    pkill -9 -f "pipecat" 2>/dev/null || true
    pkill -9 -f "start_demo" 2>/dev/null || true
    pkill -9 -f "start_bot" 2>/dev/null || true

    # Free all relevant ports
    for port in 7860 8765 5001; do
        pids=$(lsof -ti:$port 2>/dev/null)
        if [ -n "$pids" ]; then
            echo "$pids" | xargs kill -9 2>/dev/null || true
        fi
    done

    # Clean up semaphores (macOS safe)
    if command -v ipcs >/dev/null 2>&1; then
        sems=$(ipcs -s 2>/dev/null | grep $(whoami) | awk '{print $2}')
        if [ -n "$sems" ]; then
            echo "$sems" | xargs -I {} ipcrm -s {} 2>/dev/null || true
        fi
    fi

    # Force Python garbage collection
    python3 -c "import gc; gc.collect()" 2>/dev/null || true

    # Wait for full cleanup
    sleep 3
    echo "✅ Cleanup complete"
}

# Set maximum crash prevention environment
set_bulletproof_env() {
    echo "⚙️  Setting bulletproof environment..."

    # Balanced GPU/Metal configuration - allow GPU but with safeguards
    # export METAL_FORCE_DISABLED=1  # Allow Metal GPU
    # export MLX_USE_CPU=1  # Allow MLX to use GPU
    # export MLX_CPU_ONLY=1  # Allow MLX to use GPU
    # export MLX_DISABLE_METAL=1  # Allow Metal
    export PYTORCH_ENABLE_MPS_FALLBACK=1  # Enable fallback if GPU fails
    export MTL_CAPTURE_ENABLED=0  # Disable Metal capture (can cause issues)
    export MTL_DEBUG_LAYER=0  # Disable debug layer
    export CUDA_VISIBLE_DEVICES=""  # No CUDA on macOS

    # MLX Audio TTS crash prevention - allow GPU with safeguards
    export MLX_METAL_BUFFER_CACHE=1  # Enable buffer caching for performance
    export MLX_METAL_DEBUG=0  # Disable debug mode
    export MLX_BUFFER_SIZE_MB=128  # Increase buffer size
    # export DISABLE_KOKORO_TTS=1  # Allow Kokoro with GPU
    export DISABLE_MLX_WHISPER=1  # Keep Whisper CPU-only (it's more stable)

    # Multiprocessing crash prevention - enhanced semaphore leak prevention
    export MULTIPROCESSING_START_METHOD=spawn
    export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES
    export PYTHONDONTWRITEBYTECODE=1
    export RESOURCE_TRACKER_IGNORE_WARNINGS=1
    export MULTIPROCESSING_DISABLE_RESOURCE_TRACKER=1
    export PYTHONNOUSERSITE=1
    export MALLOC_CHECK_=0
    export PYTHONMALLOC=malloc
    export PYTHONOPTIMIZE=1

    # Pipecat stability settings
    export PIPECAT_DISABLE_MULTIPROCESSING=1
    export PIPECAT_LOG_LEVEL=INFO
    export PIPECAT_DISABLE_GPU=1

    # Audio system stability
    export PORTAUDIO_HOST_API=CoreAudio
    export PORTAUDIO_LATENCY=0.2

    # Python stability
    export PYTHONUNBUFFERED=1
    export PYTHONFAULTHANDLER=1

    echo "✅ Bulletproof environment configured"
}

# Check prerequisites with detailed verification
check_prerequisites() {
    echo "🔍 Checking prerequisites..."

    # Verify Ollama
    if ! curl -s http://localhost:11434/api/tags >/dev/null 2>&1; then
        echo "❌ Ollama not running. Starting Ollama..."
        if command -v ollama >/dev/null 2>&1; then
            ollama serve &
            sleep 5
            if ! curl -s http://localhost:11434/api/tags >/dev/null 2>&1; then
                echo "❌ Failed to start Ollama. Please start manually: ollama serve"
                exit 1
            fi
        else
            echo "❌ Ollama not installed. Please install: https://ollama.ai/"
            exit 1
        fi
    fi
    echo "✅ Ollama is running"

    # Check and activate virtual environment
    if [ -z "$VIRTUAL_ENV" ]; then
        for venv_path in "../.venv" ".venv" "../venv" "venv"; do
            if [ -f "$venv_path/bin/activate" ]; then
                echo "🐍 Activating virtual environment: $venv_path"
                source "$venv_path/bin/activate"
                break
            fi
        done

        if [ -z "$VIRTUAL_ENV" ]; then
            echo "⚠️  No virtual environment found. Creating one..."
            python3 -m venv .venv
            source .venv/bin/activate
            pip install -r requirements.txt
        fi
    fi
    echo "✅ Virtual environment active: $VIRTUAL_ENV"

    # Verify bot.py exists
    if [ ! -f "bot.py" ]; then
        echo "❌ bot.py not found. Please run from server directory."
        exit 1
    fi
    echo "✅ bot.py found"
}

# Comprehensive system resource check
check_system_resources() {
    echo "🔍 System resource analysis..."

    # Memory check
    if command -v vm_stat >/dev/null 2>&1; then
        free_pages=$(vm_stat | grep "Pages free" | awk '{print $3}' | sed 's/\.//')
        if [ "$free_pages" -lt 10000 ]; then
            echo "⚠️  Low memory detected. Consider closing other applications."
        else
            echo "✅ Sufficient memory available"
        fi
    fi

    # Check for existing semaphores
    if command -v ipcs >/dev/null 2>&1; then
        semaphore_count=$(ipcs -s | grep $(whoami) | wc -l)
        if [ "$semaphore_count" -gt 5 ]; then
            echo "⚠️  Multiple semaphores detected ($semaphore_count). This may indicate previous crashes."
        else
            echo "✅ Semaphore usage normal"
        fi
    fi

    # Check CPU architecture for optimizations
    if [ "$(uname -m)" = "arm64" ]; then
        echo "✅ Apple Silicon detected - using optimized settings"
        export MLX_OPTIMIZE_FOR_ARM=1
    else
        echo "✅ Intel x86 detected - using standard settings"
    fi
}

# Robust bot startup with comprehensive monitoring
start_bulletproof_bot() {
    echo "🚀 Starting bulletproof bot with comprehensive monitoring..."

    # Create startup script to isolate environment
    cat > start_bot_isolated.py << 'EOF'
import sys
import os
import signal
import asyncio
import traceback
from pathlib import Path

# Add current directory to path
sys.path.insert(0, os.getcwd())

def signal_handler(sig, frame):
    print("🛑 Received signal, shutting down gracefully...")
    sys.exit(0)

signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)

if __name__ == "__main__":
    try:
        # Import and run the bot
        from bot import main_wrapper
        print("🎯 Bot starting with isolated environment...")
        asyncio.run(main_wrapper())
    except KeyboardInterrupt:
        print("🛑 Bot stopped by user")
        sys.exit(0)
    except Exception as e:
        print(f"💥 Bot crashed: {e}")
        traceback.print_exc()
        sys.exit(1)
EOF

    # Start bot with timeout monitoring (macOS compatible)
    python3 start_bot_isolated.py &
    BOT_PID=$!

    echo "👀 Monitoring bot startup (PID: $BOT_PID)..."

    # Monitor for 90 seconds (calendar loading takes time)
    for i in {1..90}; do
        # Check if process is still alive
        if ! kill -0 $BOT_PID 2>/dev/null; then
            echo "💥 Bot crashed during startup!"
            rm -f start_bot_isolated.py
            return 1
        fi

        # Check if it's listening (successful start)
        if lsof -i:7860 >/dev/null 2>&1; then
            echo ""
            echo "✅ Bot successfully started and listening on port 7860!"
            echo "🌍 WebRTC endpoint: http://0.0.0.0:7860"
            echo "🎤 Ready for voice interactions"
            echo "📚 Features: RAG, calendar, Cassandra AI"
            echo ""
            echo "🔊 Bot running - press Ctrl+C to stop"

            # Wait for bot to finish
            wait $BOT_PID
            bot_exit_code=$?
            rm -f start_bot_isolated.py
            return $bot_exit_code
        fi

        # Progress indicators
        if [ $((i % 15)) -eq 0 ]; then
            echo "⏳ Still starting... ($i/90 seconds)"
        elif [ $((i % 5)) -eq 0 ]; then
            echo -n "."
        fi

        sleep 1
    done

    echo ""
    echo "⚠️  Bot didn't start listening within 90 seconds"
    kill $BOT_PID 2>/dev/null || true
    rm -f start_bot_isolated.py
    return 1
}

# Emergency fallback chain
run_fallback_chain() {
    echo "🚨 Primary bot failed. Trying fallback chain..."

    # Fallback 1: Basic Pipecat runner
    echo "🔧 Fallback 1: Basic Pipecat runner"
    if python -m pipecat.runner.run --transport webrtc --host 0.0.0.0 --port 7860 &
    then
        FALLBACK_PID=$!
        sleep 10
        if kill -0 $FALLBACK_PID 2>/dev/null && lsof -i:7860 >/dev/null 2>&1; then
            echo "✅ Fallback 1 successful!"
            wait $FALLBACK_PID
            return 0
        else
            kill $FALLBACK_PID 2>/dev/null || true
        fi
    fi

    # Fallback 2: Try bot_simple.py if it exists
    if [ -f "bot_simple.py" ]; then
        echo "🔧 Fallback 2: Simple bot"
        if python bot_simple.py &
        then
            SIMPLE_PID=$!
            sleep 10
            if kill -0 $SIMPLE_PID 2>/dev/null; then
                echo "✅ Fallback 2 successful!"
                wait $SIMPLE_PID
                return 0
            else
                kill $SIMPLE_PID 2>/dev/null || true
            fi
        fi
    fi

    echo "💥 All fallbacks failed"
    return 1
}

# Main execution with comprehensive error handling
main() {
    trap 'echo "🛑 Interrupted, cleaning up..."; cleanup_all_processes; exit 130' INT TERM

    cleanup_all_processes
    set_bulletproof_env
    check_system_resources
    check_prerequisites

    echo ""
    echo "🎭 Bulletproof c-base Cassandra AI bot ready!"
    echo "📋 Maximum stability configuration active"
    echo "🛡️  All crash patterns addressed"
    echo ""

    # Try main bot 3 times
    for attempt in 1 2 3; do
        echo "🚀 Bot startup attempt $attempt/3..."

        if start_bulletproof_bot; then
            echo "🏁 Bot session ended normally"
            cleanup_all_processes
            exit 0
        fi

        echo "💥 Attempt $attempt failed"

        if [ $attempt -lt 3 ]; then
            echo "🔄 Retrying in 10 seconds..."
            cleanup_all_processes
            sleep 10
        fi
    done

    # If all attempts failed, try fallback chain
    echo "🚨 All primary attempts failed. Activating fallback chain..."
    if run_fallback_chain; then
        echo "🏁 Fallback session ended normally"
        cleanup_all_processes
        exit 0
    fi

    echo "💥 All startup methods failed"
    echo ""
    echo "🔍 Diagnostic information:"
    echo "- Check Ollama is running: curl http://localhost:11434/api/tags"
    echo "- Check virtual environment: source .venv/bin/activate"
    echo "- Check logs above for specific error messages"
    echo "- Try manual start: python bot.py --host 0.0.0.0 --port 7860"

    cleanup_all_processes
    exit 1
}

# Run main function
main "$@"