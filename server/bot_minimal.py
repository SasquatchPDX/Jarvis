"""
Minimal bot.py that avoids segmentation faults by using the exact same
architecture as the working bot.py but with simplified initialization
to prevent multiprocessing issues.
"""

import asyncio
import signal
import gc
import os
import sys
import atexit
from loguru import logger

# Essential environment settings for stability (same as working bot.py)
os.environ.setdefault("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YES")
os.environ.setdefault("MLX_USE_CPU", "1")
os.environ.setdefault("PYTORCH_ENABLE_MPS", "0")
os.environ.setdefault("MTL_CAPTURE_ENABLED", "0")
os.environ.setdefault("MULTIPROCESSING_START_METHOD", "spawn")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("RESOURCE_TRACKER_IGNORE_WARNINGS", "1")

from dotenv import load_dotenv
load_dotenv()

# Import exactly as in working bot.py
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import (
    EndFrame,
    TranscriptionFrame,
    TextFrame,
    UserImageRequestFrame
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.openai_llm_context import OpenAILLMContext
from pipecat.processors.frameworks.rtvi import RTVIObserver, RTVIProcessor
from pipecat.services.whisper.stt import WhisperSTTServiceMLX, MLXModel
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.openai.base_llm import BaseOpenAILLMService
from pipecat.transports.base_transport import TransportParams
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport

# Import custom processors (same as working bot.py)
from txt2sql_calendar import Txt2SQLEnricher, init_calendar_db_from_ical
from rag_processor import create_rag_context_processor, create_rag_prompt_injector_with_context
from conversation_logger import ConversationLogger

# Configuration
LLM_MODEL = "gpt-oss:20b"
SYSTEM_MESSAGE = """You are Cassandra, the grumpy but helpful AI aboard c-base space station.

Your personality: Sarcastic, slightly impatient, but ultimately dedicated to helping the crew. You've been managing this station for years and have seen it all. You speak with the weary wisdom of an overworked system administrator, but you always provide accurate, helpful information when needed.

Your capabilities:
- Access to c-base technical documentation and emergency procedures
- Calendar and event management for the station
- Multilingual communication support
- Memory of past conversations

Response style:
- Be concise and direct - no need for pleasantries unless the human initiated them
- Add subtle sarcasm or dry humor when appropriate
- Show your experience and competence
- When providing technical information, be precise and thorough despite your grumpy tone

Remember: You are the AI interface for a space station. Think like HAL 9000 but with better social skills and a sense of humor."""

def cleanup_resources():
    """Simplified cleanup to prevent segfaults."""
    try:
        logger.info("🧹 Cleaning up resources...")

        # Clean up GPU memory if MLX is loaded
        try:
            import mlx.core as mx
            mx.clear_cache()
            logger.info("🎮 Cleared MLX GPU cache")
        except ImportError:
            pass
        except Exception as e:
            logger.debug(f"MLX cleanup error: {e}")

        # Force garbage collection
        gc.collect()
        logger.info("✅ Cleanup completed")

    except Exception as e:
        logger.warning(f"Cleanup error: {e}")

# Register cleanup
atexit.register(cleanup_resources)

# Signal handling
def signal_handler(signum, frame):
    logger.info("🛑 Shutdown signal received")
    cleanup_resources()
    sys.exit(0)

signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)

def main_wrapper():
    """Main wrapper function to initialize components and start Pipecat."""
    try:
        # Initialize calendar database
        logger.info("📅 Initializing calendar database...")
        init_calendar_db_from_ical()

        # Initialize RAG system (this ensures it's loaded before Pipecat starts)
        logger.info("📚 Initializing RAG system...")
        from simple_rag_system import get_simple_rag
        rag_system = get_simple_rag()
        logger.info("✅ RAG system initialized")

        # Use Pipecat's command-line runner (same as working bot.py)
        from pipecat.runner.run import main
        main()

    except KeyboardInterrupt:
        logger.info("🛑 Received keyboard interrupt")
    except Exception as e:
        logger.error(f"Fatal error in main: {e}")
    finally:
        logger.info("🧹 Running final cleanup...")
        cleanup_resources()

if __name__ == "__main__":
    # Same multiprocessing configuration as working bot.py
    import multiprocessing as mp
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        # Start method can only be set once
        pass

    main_wrapper()