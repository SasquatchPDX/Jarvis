#!/bin/bash

# start_bot_clean.sh - Clean startup script for the voice bot
# This script ensures no conflicting processes before starting

echo "🧹 Cleaning up existing bot processes..."

# Kill any existing bot processes
pkill -f "python.*bot\.py" 2>/dev/null || true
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

echo "✅ Port 7860 is free. Starting bot with crash prevention..."

# Set additional crash prevention environment variables
export METAL_FORCE_DISABLED=1
export MLX_USE_CPU=1
export PYTORCH_ENABLE_MPS=0
export MTL_CAPTURE_ENABLED=0
export MULTIPROCESSING_START_METHOD=spawn
export RESOURCE_TRACKER_IGNORE_WARNINGS=1

# Activate virtual environment
source ../venv/bin/activate

# Start the original bot with crash protection
echo "🚀 Starting bot with crash protection..."
python bot.py --host 0.0.0.0 --port 7860