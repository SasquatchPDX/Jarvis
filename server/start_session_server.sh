#!/bin/bash

# Start the session-aware bot server for multiple simultaneous conversations
# This replaces the standard Pipecat runner with our session-aware implementation

echo "🚀 Starting C-Base Voice Bot Session Server..."
echo "✨ Multiple simultaneous conversations enabled!"
echo ""

# Check if virtual environment exists and activate it
if [ -d "venv" ]; then
    echo "🔧 Activating virtual environment..."
    source venv/bin/activate
else
    echo "⚠️  Virtual environment not found. Make sure to run this from the server directory."
fi

# Check if required dependencies are installed
echo "🔍 Checking dependencies..."
python -c "import pipecat" 2>/dev/null || {
    echo "❌ Pipecat not found. Please install with: pip install -r requirements.txt"
    exit 1
}

# Set environment variables for crash prevention
export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES
export MLX_USE_CPU=1
export PYTORCH_ENABLE_MPS=0
export MTL_CAPTURE_ENABLED=0
export MULTIPROCESSING_START_METHOD=spawn
export PYTHONDONTWRITEBYTECODE=1

echo "🤖 Starting session-aware bot server on port 7860..."
echo "🔗 WebRTC endpoint: http://localhost:7860/api/offer"
echo "📊 Session status: http://localhost:7860/api/sessions"
echo ""
echo "Press Ctrl+C to stop the server"
echo ""

# Run the session-aware bot launcher
python session_bot_launcher.py