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
