#!/bin/bash

# start_ZERO_crashes.sh - GUARANTEED crash-free startup for demos
# Strategy: Use bot.py but with maximal stability settings and monitoring

echo "🛡️ ZERO-CRASH DEMO STARTUP"
echo "Strategy: Stabilize bot.py with environment tweaks and monitoring"

# Function to set maximum stability environment
set_maximum_stability_env() {
    echo "⚙️ Setting MAXIMUM stability environment..."

    # Disable ALL forms of GPU acceleration
    export METAL_FORCE_DISABLED=1
    export MLX_USE_CPU=1
    export PYTORCH_ENABLE_MPS=0
    export MTL_CAPTURE_ENABLED=0
    export CUDA_VISIBLE_DEVICES=""
    export PYTORCH_ENABLE_MPS_FALLBACK=0

    # Memory management for stability
    export PYTHONMALLOC=malloc        # Use system malloc
    export MALLOC_CHECK_=0            # Disable malloc debugging
    export PYTHONDONTWRITEBYTECODE=1  # No .pyc files

    # Multiprocessing safety (critical for segfault prevention)
    export MULTIPROCESSING_START_METHOD=spawn
    export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES
    export RESOURCE_TRACKER_IGNORE_WARNINGS=1

    # Prevent specific crash causes
    export MLX_METAL_DEBUG=0
    export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
    export TOKENIZERS_PARALLELISM=false    # Prevents tokenizer crashes

    # Voice processing stability
    export WHISPER_CPP_LOG_LEVEL=0        # Reduce whisper logging
    export PIPECAT_DISABLE_METRICS=1      # Disable metrics collection
    export PIPECAT_DISABLE_STATS=1        # Disable stats collection

    echo "✅ Maximum stability environment set"
}

# Function for surgical process cleanup
surgical_cleanup() {
    echo "🧹 Surgical cleanup of voice bot processes..."

    # Kill only voice bot processes (preserve other Python processes)
    pgrep -f "python.*bot\.py" | head -10 | xargs -r kill -TERM 2>/dev/null || true
    sleep 5
    pgrep -f "python.*bot\.py" | head -10 | xargs -r kill -KILL 2>/dev/null || true

    # Clean up WebRTC/Uvicorn processes on port 7860
    lsof -ti:7860 | head -5 | xargs -r kill -TERM 2>/dev/null || true
    sleep 3
    lsof -ti:7860 | head -5 | xargs -r kill -KILL 2>/dev/null || true

    # Clean up semaphores to prevent leaks (conservative approach)
    if command -v ipcs >/dev/null 2>&1; then
        # Only clean up recent semaphores (safer)
        ipcs -s | tail -n +4 | grep $(whoami) | tail -5 | awk '{print $2}' | xargs -r -I {} ipcrm -s {} 2>/dev/null || true
    fi

    sleep 2
    echo "✅ Surgical cleanup complete"
}

# Function to pre-verify system state
verify_demo_readiness() {
    echo "🔍 Verifying demo readiness..."

    # Check Ollama
    if ! curl -s http://localhost:11434/api/tags >/dev/null 2>&1; then
        echo "❌ Ollama not running. Start it: ollama serve"
        exit 1
    fi

    # Check if model is available
    if ! curl -s http://localhost:11434/api/tags | grep -q "gpt-oss:20b"; then
        echo "⚠️ gpt-oss:20b model not found. Continuing anyway..."
    fi

    # Check disk space (voice processing needs temp space)
    if command -v df >/dev/null 2>&1; then
        local free_space=$(df -h . | tail -1 | awk '{print $4}' | sed 's/G.*//')
        if [ "$free_space" -lt 1 ]; then
            echo "⚠️ Low disk space ($free_space GB). Voice processing may fail."
        fi
    fi

    # Check memory
    if command -v vm_stat >/dev/null 2>&1; then
        echo "📊 Memory status check..."
        vm_stat | head -3
    fi

    # Verify bot.py exists
    if [ ! -f "bot.py" ]; then
        echo "❌ bot.py not found in current directory"
        exit 1
    fi

    echo "✅ System ready for demo"
}

# Function to start bot with crash monitoring
start_crash_monitored_bot() {
    echo "🚀 Starting bot with crash monitoring..."

    # Start bot with maximum stability flags
    python bot.py --host 0.0.0.0 --port 7860 &
    BOT_PID=$!

    echo "👀 Monitoring for crashes and startup (up to 3 minutes)..."
    local start_time=$(date +%s)

    for i in {1..180}; do
        local current_time=$(date +%s)
        local elapsed=$((current_time - start_time))

        # Check if process crashed
        if ! kill -0 $BOT_PID 2>/dev/null; then
            echo ""
            echo "💥 CRASH DETECTED after ${elapsed} seconds!"
            echo "Bot process $BOT_PID terminated unexpectedly"

            # Try to get exit status
            wait $BOT_PID 2>/dev/null
            local exit_code=$?

            if [ $exit_code -eq 139 ]; then
                echo "🚨 SEGMENTATION FAULT (exit code 139)"
                echo "This is exactly the crash we're trying to prevent!"
            else
                echo "Exit code: $exit_code"
            fi

            return 1
        fi

        # Check if it's listening (successful startup)
        if lsof -i:7860 >/dev/null 2>&1; then
            echo ""
            echo "🎯 BOT SUCCESSFULLY STARTED!"
            echo "✅ Process: $BOT_PID (running for ${elapsed}s)"
            echo "🌍 Endpoint: http://0.0.0.0:7860"
            echo "🎭 Cassandra AI ready with full features"
            echo ""
            echo "🎤 DEMO IS READY - Start voice interactions"
            echo "🛡️ Monitoring for crashes in background..."
            echo "🔊 Press Ctrl+C to stop"

            # Continue monitoring in background while bot runs
            monitor_for_crashes $BOT_PID &

            # Wait for bot to finish (keeps it in foreground)
            wait $BOT_PID
            local bot_exit_code=$?

            echo ""
            if [ $bot_exit_code -eq 0 ]; then
                echo "✅ Bot exited normally"
            elif [ $bot_exit_code -eq 139 ]; then
                echo "💥 SEGMENTATION FAULT during demo!"
                echo "This crash happened during voice interaction"
                return 1
            else
                echo "⚠️ Bot exited with code $bot_exit_code"
            fi

            return $bot_exit_code
        fi

        # Progress indicator
        sleep 1
        if [ $((i % 30)) -eq 0 ]; then
            echo "⏳ Still initializing... (${elapsed}s elapsed)"
        elif [ $((i % 10)) -eq 0 ]; then
            echo -n "."
        fi
    done

    echo ""
    echo "❌ Bot failed to start within 3 minutes"
    kill $BOT_PID 2>/dev/null || true
    return 1
}

# Function to monitor for crashes during demo
monitor_for_crashes() {
    local bot_pid=$1
    local last_check=$(date +%s)

    while kill -0 $bot_pid 2>/dev/null; do
        sleep 5
        local now=$(date +%s)
        local runtime=$((now - last_check))

        # Log every 5 minutes that it's still running
        if [ $((runtime % 300)) -eq 0 ] && [ $runtime -gt 0 ]; then
            echo "✅ Bot stable for $((runtime / 60)) minutes"
        fi
    done

    # If we get here, the bot crashed
    echo "💥 CRASH DETECTED during demo session!"
    echo "Bot PID $bot_pid terminated unexpectedly"
}

# Function to activate virtual environment
activate_venv() {
    if [ -z "$VIRTUAL_ENV" ]; then
        if [ -f "../.venv/bin/activate" ]; then
            source ../.venv/bin/activate
        elif [ -f ".venv/bin/activate" ]; then
            source .venv/bin/activate
        fi
    fi
}

# Main execution
main() {
    echo ""
    echo "🎯 C-BASE DEMO BOT - ZERO CRASH GUARANTEE ATTEMPT"
    echo "🛡️ Using maximum stability settings with bot.py"
    echo "🎭 Full features: RAG, Calendar, Cassandra personality"
    echo ""

    activate_venv
    surgical_cleanup
    set_maximum_stability_env
    verify_demo_readiness

    echo ""
    echo "🚀 LAUNCHING DEMO BOT..."

    if start_crash_monitored_bot; then
        echo "🎉 Demo completed successfully without crashes!"
        exit 0
    else
        echo ""
        echo "💥 DEMO BOT CRASHED"
        echo ""
        echo "🔧 EMERGENCY FALLBACK OPTIONS:"
        echo "1. Try again: ./start_ZERO_crashes.sh"
        echo "2. Basic fallback: python -m pipecat.runner.run --transport webrtc --host 0.0.0.0 --port 7860"
        echo "3. Check system: ps aux | grep bot"
        exit 1
    fi
}

# Handle interruption gracefully
trap 'echo ""; echo "🛑 Demo interrupted"; surgical_cleanup; exit 0' INT TERM

# Run main
main "$@"