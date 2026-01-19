#!/bin/bash

# Startup script for c-base voice bot with API server for LLM switching

echo "🚀 Starting c-base voice bot with API server..."

# Keep GPU acceleration but fix memory management
export PYTORCH_ENABLE_MPS_FALLBACK=1  # Fallback to CPU if GPU fails, but prefer GPU
export MLX_GPU_ALLOCATOR=max_memory   # Better GPU memory management for MLX
export OPENCV_AVFOUNDATION_SKIP_AUTH=1

# Memory management settings (keep GPU enabled)
export MALLOC_CHECK_=0
export MALLOC_PERTURB_=0  # Prevent malloc debug issues
export NSZombieEnabled=NO # Disable zombie objects

# Python multiprocessing settings for macOS
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES

# GPU memory optimization without disabling
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0  # Allow aggressive GPU memory use
export MLX_METAL_CAPTURE=0  # Disable Metal debugging that can cause issues

# Function to cleanup background processes
cleanup() {
    echo "🛑 Shutting down services..."
    kill $API_PID 2>/dev/null
    kill $BOT_PID 2>/dev/null
    exit 0
}

# Trap cleanup on script exit
trap cleanup SIGINT SIGTERM EXIT

# Start API server in background
echo "🌐 Starting API server on port 5000..."
python3 api_server.py &
API_PID=$!

# Give API server a moment to start
sleep 2

# Start the bot
echo "🎮 GPU acceleration enabled, launching bot on port 7860..."
python3 -X dev -W ignore::DeprecationWarning bot.py --host 0.0.0.0 --port 7860 &
BOT_PID=$!

echo "✅ Services started:"
echo "   - Bot: http://localhost:7860"
echo "   - API: http://localhost:5000"
echo "   - Health: http://localhost:5000/health"
echo ""
echo "Press Ctrl+C to stop all services"

# Wait for both processes
wait