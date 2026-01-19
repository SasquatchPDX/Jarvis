#!/bin/bash

# start_bot_production.sh - Production startup script with monitoring and auto-restart
# This script ensures maximum reliability for demos and production use

echo "🛡️  Starting c-base voice bot in production mode..."

# Function to check if Ollama is running
check_ollama() {
    if curl -s http://localhost:11434/api/tags >/dev/null 2>&1; then
        echo "✅ Ollama is running"
        return 0
    else
        echo "❌ Ollama is not running. Please start Ollama first:"
        echo "   ollama serve"
        return 1
    fi
}

# Function to cleanup existing processes
cleanup_processes() {
    echo "🧹 Cleaning up existing bot processes..."

    # Kill any existing bot processes
    pkill -f "python.*bot.*\.py" 2>/dev/null || true
    pkill -f "uvicorn.*7860" 2>/dev/null || true

    # Wait for cleanup
    echo "⏳ Waiting for process cleanup..."
    sleep 3

    # Check if port 7860 is still in use
    if lsof -i:7860 >/dev/null 2>&1; then
        echo "⚠️  Port 7860 still in use. Finding and killing process..."
        lsof -ti:7860 | xargs -r kill -9
        sleep 2
    fi

    # Verify port is free
    if lsof -i:7860 >/dev/null 2>&1; then
        echo "❌ ERROR: Port 7860 is still occupied. Please check manually:"
        lsof -i:7860
        exit 1
    fi

    echo "✅ Port 7860 is free"
}

# Function to start the bot with monitoring
start_bot_with_monitoring() {
    local restart_count=0
    local max_restarts=10
    local success_duration=300  # Consider it successful if it runs for 5 minutes

    while [ $restart_count -lt $max_restarts ]; do
        local start_time=$(date +%s)
        echo "🚀 Starting bot (attempt $((restart_count + 1))/$max_restarts)..."

        # Set environment variables for maximum stability
        export METAL_FORCE_DISABLED=1
        export MLX_USE_CPU=1
        export PYTORCH_ENABLE_MPS=0
        export MTL_CAPTURE_ENABLED=0
        export PYTHONDONTWRITEBYTECODE=1
        export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES

        # Start the bot
        python bot_resilient.py
        local exit_code=$?
        local end_time=$(date +%s)
        local runtime=$((end_time - start_time))

        if [ $exit_code -eq 0 ]; then
            echo "✅ Bot exited normally"
            break
        elif [ $exit_code -eq 130 ]; then
            echo "🛑 Bot interrupted by user (Ctrl+C)"
            break
        else
            restart_count=$((restart_count + 1))

            if [ $runtime -gt $success_duration ]; then
                # If it ran for more than 5 minutes, reset restart counter
                restart_count=0
                echo "🔄 Bot ran successfully for ${runtime}s, resetting restart counter"
            fi

            echo "💥 Bot crashed with exit code $exit_code after ${runtime}s"

            if [ $restart_count -lt $max_restarts ]; then
                local wait_time=$((restart_count * 5))
                echo "⏳ Waiting ${wait_time} seconds before restart..."
                sleep $wait_time

                # Clean up any leftover processes
                cleanup_processes
            else
                echo "❌ Maximum restart attempts ($max_restarts) reached. Please check the logs."
                exit 1
            fi
        fi
    done
}

# Main execution
main() {
    # Check prerequisites
    if ! check_ollama; then
        exit 1
    fi

    # Check if we're in the right directory
    if [ ! -f "bot_resilient.py" ]; then
        echo "❌ bot_resilient.py not found. Please run from the server directory."
        exit 1
    fi

    # Activate virtual environment if it exists
    if [ -f "../venv/bin/activate" ]; then
        echo "🐍 Activating virtual environment..."
        source ../venv/bin/activate
    elif [ -f ".venv/bin/activate" ]; then
        echo "🐍 Activating virtual environment..."
        source .venv/bin/activate
    else
        echo "⚠️  No virtual environment found, using system Python"
    fi

    # Clean up any existing processes
    cleanup_processes

    # Check if API server is running
    if curl -s http://localhost:5001/health >/dev/null 2>&1; then
        echo "✅ API server is running on port 5001"
    else
        echo "⚠️  API server not detected on port 5001"
        echo "   You may want to start it with: python api_server.py &"
    fi

    # Start bot with monitoring
    echo "🎬 Starting production bot with auto-restart..."
    start_bot_with_monitoring
}

# Handle Ctrl+C gracefully
trap 'echo "🛑 Received interrupt signal, cleaning up..."; cleanup_processes; exit 0' INT TERM

# Run main function
main "$@"