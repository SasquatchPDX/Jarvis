#!/bin/bash

# Startup script for c-base voice bot with GPU acceleration enabled but memory issues fixed

echo "🚀 Starting c-base voice bot with GPU acceleration enabled..."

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

# Start the server with optimized Python settings
echo "🎮 GPU acceleration enabled, launching bot..."
python3 -X dev -W ignore::DeprecationWarning bot.py --host 0.0.0.0 --port 7860