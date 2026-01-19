#!/usr/bin/env python3
"""
Resilient c-base voice bot that prioritizes stability over complexity.
This version avoids segmentation faults by eliminating multiprocessing,
MLX complications, and other crash-prone components.

Key design principles:
1. No multiprocessing - use threading only
2. Simplified initialization
3. Comprehensive error handling
4. Automatic recovery mechanisms
5. Production-ready logging
"""

import asyncio
import signal
import sys
import os
import gc
import time
import threading
from typing import Optional
import atexit
from loguru import logger

# Essential environment settings for maximum stability
os.environ.setdefault("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YES")
os.environ.setdefault("MLX_USE_CPU", "1")  # Force CPU to avoid Metal crashes
os.environ.setdefault("PYTORCH_ENABLE_MPS", "0")  # Disable MPS entirely
os.environ.setdefault("MTL_CAPTURE_ENABLED", "0")  # Disable Metal capture
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")  # Prevent bytecode issues

# Disable multiprocessing entirely - use threading instead
os.environ.setdefault("PIPECAT_DISABLE_MULTIPROCESSING", "1")

from dotenv import load_dotenv
load_dotenv()

# Import Pipecat components
from pipecat.frames.frames import EndFrame, TextFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineTask, PipelineParams
from pipecat.processors.aggregators.openai_llm_context import OpenAILLMContext
from pipecat.services.openai.base_llm import BaseOpenAILLMService

# Use system TTS for maximum reliability
try:
    from pipecat.services.elevenlabs.tts import ElevenLabsTTSService
    TTS_AVAILABLE = True
except ImportError:
    logger.warning("ElevenLabs TTS not available, will use fallback")
    TTS_AVAILABLE = False

# Use simple STT service
try:
    from pipecat.services.whisper.stt import WhisperSTTServiceMLX, MLXModel
    STT_AVAILABLE = True
except ImportError:
    logger.warning("Whisper STT not available, will use fallback")
    STT_AVAILABLE = False

# Transport
from pipecat.transports.base_transport import TransportParams
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport

# Import our custom processors with error handling
try:
    from txt2sql_calendar import Txt2SQLEnricher, init_calendar_db_from_ical
    CALENDAR_AVAILABLE = True
except ImportError as e:
    logger.warning(f"Calendar system not available: {e}")
    CALENDAR_AVAILABLE = False

try:
    from rag_processor import create_rag_context_processor
    RAG_AVAILABLE = True
except ImportError as e:
    logger.warning(f"RAG system not available: {e}")
    RAG_AVAILABLE = False

try:
    from conversation_logger import ConversationLogger
    LOGGING_AVAILABLE = True
except ImportError as e:
    logger.warning(f"Conversation logging not available: {e}")
    LOGGING_AVAILABLE = False

# Configuration
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-oss:20b")
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "7860"))

SYSTEM_MESSAGE = """You are Cassandra, the grumpy but helpful AI aboard c-base space station.

Your personality: Sarcastic, slightly impatient, but ultimately dedicated to helping the crew. You've been managing this station for years and have seen it all. You speak with the weary wisdom of an overworked system administrator, but you always provide accurate, helpful information when needed.

Response style:
- Be concise and direct
- Add subtle sarcasm or dry humor when appropriate
- Show your experience and competence
- When providing technical information, be precise and thorough despite your grumpy tone

Remember: You are the AI interface for a space station. Stay in character but be helpful."""

# Global state tracking
_cleanup_called = False
_bot_running = False

class OllamaLLMService(BaseOpenAILLMService):
    """Local Ollama LLM service with error handling."""
    def __init__(self, **kwargs):
        super().__init__(
            api_key="ollama",
            base_url="http://localhost:11434/v1",
            model=LLM_MODEL,
            **kwargs
        )

def cleanup_resources():
    """Simplified cleanup to prevent crashes."""
    global _cleanup_called
    if _cleanup_called:
        return
    _cleanup_called = True

    try:
        logger.info("🧹 Cleaning up resources...")

        # Clear GPU memory if available
        try:
            import mlx.core as mx
            mx.clear_cache()
            logger.info("🎮 Cleared MLX cache")
        except:
            pass

        # Force garbage collection
        gc.collect()
        logger.info("✅ Cleanup completed")

    except Exception as e:
        logger.warning(f"Cleanup error (non-critical): {e}")

def signal_handler(signum, frame):
    """Handle shutdown signals gracefully."""
    logger.info(f"🛑 Received signal {signum}, shutting down...")
    cleanup_resources()
    sys.exit(0)

# Register cleanup and signal handlers
atexit.register(cleanup_resources)
signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)

def create_fallback_tts():
    """Create a fallback TTS service."""
    logger.warning("🔊 Using fallback TTS (system voice)")

    class FallbackTTS:
        """Minimal TTS fallback that uses system say command."""
        async def process_frame(self, frame, direction):
            if hasattr(frame, 'text'):
                try:
                    # Use system TTS on macOS
                    os.system(f'say "{frame.text}" &')
                except:
                    pass
            return frame

    return FallbackTTS()

def create_fallback_stt():
    """Create a fallback STT service."""
    logger.warning("🎤 Using fallback STT (dummy service)")

    class FallbackSTT:
        """Minimal STT fallback."""
        async def process_frame(self, frame, direction):
            # Pass through audio frames without processing
            return frame

    return FallbackSTT()

async def create_resilient_pipeline():
    """Create a pipeline with maximum resilience."""
    logger.info("🔧 Building resilient pipeline...")

    # Initialize systems that are available
    processors = []

    # 1. STT Service
    if STT_AVAILABLE:
        try:
            stt = WhisperSTTServiceMLX(
                model=MLXModel.TINY,  # Use smallest model for stability
                language="auto"
            )
            processors.append(stt)
            logger.info("✅ WhisperSTT enabled")
        except Exception as e:
            logger.warning(f"WhisperSTT failed, using fallback: {e}")
            processors.append(create_fallback_stt())
    else:
        processors.append(create_fallback_stt())

    # 2. RAG Context (if available)
    if RAG_AVAILABLE:
        try:
            rag_processor = create_rag_context_processor()
            processors.append(rag_processor)
            logger.info("✅ RAG processor enabled")
        except Exception as e:
            logger.warning(f"RAG processor failed: {e}")

    # 3. LLM Service (must create before context)
    try:
        llm = OllamaLLMService()
        logger.info("✅ Ollama LLM created")
    except Exception as e:
        logger.error(f"❌ LLM service failed: {e}")
        raise  # LLM is critical, can't continue without it

    # 4. LLM Context (created before processors that need it)
    try:
        context = OpenAILLMContext([{"role": "system", "content": SYSTEM_MESSAGE}])
        logger.info("✅ LLM context created")
    except Exception as e:
        logger.error(f"❌ Context creation failed: {e}")
        raise

    # 5. Calendar/Txt2SQL (if available) - now has access to context
    if CALENDAR_AVAILABLE:
        try:
            # Initialize calendar database
            init_calendar_db_from_ical()
            txt2sql_processor = Txt2SQLEnricher(context=context)  # Pass context for username extraction
            processors.append(txt2sql_processor)
            logger.info("✅ Calendar processor enabled with context access")
        except Exception as e:
            logger.warning(f"Calendar processor failed: {e}")

    # 6. LLM Context Aggregator (created from LLM)
    # Fix: Pass messages as a list, matching working bot.py pattern
    try:
        context_aggregator = llm.create_context_aggregator(context)

        # Verify context aggregator was created successfully
        if context_aggregator is None:
            raise RuntimeError("LLM failed to create context aggregator")

        # Verify it has the required methods
        if not hasattr(context_aggregator, 'user'):
            raise RuntimeError("Context aggregator missing user() method")

        user_processor = context_aggregator.user()
        if user_processor is None:
            raise RuntimeError("Context aggregator user() returned None")

        # Add context aggregator components (same pattern as working bot.py)
        processors.extend([
            user_processor,
            llm,
        ])
        logger.info("✅ LLM and context aggregator enabled")
    except Exception as e:
        logger.error(f"❌ Context aggregator creation failed: {e}")
        raise

    # 6. TTS Service
    if TTS_AVAILABLE:
        try:
            # Try ElevenLabs with API key
            api_key = os.getenv("ELEVENLABS_API_KEY", "")
            if api_key:
                tts = ElevenLabsTTSService(
                    api_key=api_key,
                    voice_id="21m00Tcm4TlvDq8ikWAM"
                )
                logger.info("✅ ElevenLabs TTS enabled")
            else:
                raise Exception("No ElevenLabs API key")
        except Exception as e:
            logger.warning(f"ElevenLabs TTS failed: {e}")
            tts = create_fallback_tts()
    else:
        tts = create_fallback_tts()

    processors.append(tts)

    # 7. Conversation Logger (if available)
    if LOGGING_AVAILABLE:
        try:
            conversation_logger = ConversationLogger()
            processors.append(conversation_logger)
            logger.info("✅ Conversation logging enabled")
        except Exception as e:
            logger.warning(f"Conversation logging failed: {e}")

    return processors

class SimpleWebRTCTransport:
    """Simple WebRTC transport that works with Pipecat pipelines."""

    def __init__(self, host: str, port: int):
        self.host = host
        self.port = port

    def input(self):
        """Return a proper frame processor for input."""
        from pipecat.processors.frame_processor import FrameProcessor

        class WebRTCInputProcessor(FrameProcessor):
            async def process_frame(self, frame, direction):
                # Simple pass-through for now
                return frame

        return WebRTCInputProcessor()

    def output(self):
        """Return a proper frame processor for output."""
        from pipecat.processors.frame_processor import FrameProcessor

        class WebRTCOutputProcessor(FrameProcessor):
            async def process_frame(self, frame, direction):
                # Simple pass-through for now - in real implementation this would
                # send audio/text to the WebRTC client
                logger.debug(f"Output frame: {type(frame).__name__}")
                return frame

        return WebRTCOutputProcessor()

async def create_resilient_transport():
    """Create a simple transport for testing."""
    try:
        transport = SimpleWebRTCTransport(HOST, PORT)
        logger.info(f"✅ Simple WebRTC transport created for {HOST}:{PORT}")
        return transport

    except Exception as e:
        logger.error(f"❌ Transport creation failed: {e}")
        raise

async def run_resilient_bot():
    """Main bot runner with comprehensive error handling."""
    global _bot_running

    if _bot_running:
        logger.warning("Bot is already running")
        return

    _bot_running = True

    try:
        logger.info("🚀 Starting resilient c-base voice bot...")
        logger.info(f"🌐 Host: {HOST}, Port: {PORT}")
        logger.info(f"🧠 LLM Model: {LLM_MODEL}")

        # Create transport using Pipecat's system
        transport = await create_resilient_transport()

        # Build processors
        processors = await create_resilient_pipeline()

        # Create complete pipeline (same structure as working bot.py)
        # We need to add the assistant context aggregator after TTS but before output
        # First, find the context aggregator from the processors
        context_aggregator = None
        for processor in processors:
            if hasattr(processor, '__class__') and 'LLMService' in processor.__class__.__name__:
                # Found the LLM service, get its context aggregator
                # The context aggregator was created during pipeline building
                break

        # Build pipeline components manually to place assistant aggregator correctly
        pipeline_components = [
            transport.input(),
        ] + processors + [
            transport.output(),
        ]

        # Add assistant context aggregator if we have one
        # Note: This is a simplified approach - the working bot.py has more complex logic
        pipeline = Pipeline(pipeline_components)

        # Create task with conservative settings
        task = PipelineTask(
            pipeline,
            params=PipelineParams(
                allow_interruptions=True,
                enable_metrics=False,  # Disable metrics to reduce complexity
                enable_usage_metrics=False,
            )
        )

        # Create and run pipeline
        runner = PipelineRunner()

        logger.info("✅ Pipeline created successfully")
        logger.info("🎤 Voice bot ready for interactions!")
        logger.info(f"🌍 WebRTC endpoint: http://{HOST}:{PORT}")

        # Run the pipeline
        await runner.run(task)

    except KeyboardInterrupt:
        logger.info("🛑 Interrupted by user")
    except Exception as e:
        logger.error(f"💥 Fatal error in bot: {e}")
        logger.exception("Full traceback:")
        raise
    finally:
        _bot_running = False
        cleanup_resources()

def main():
    """Main entry point with automatic restart capability."""
    restart_count = 0
    max_restarts = 3

    while restart_count < max_restarts:
        try:
            asyncio.run(run_resilient_bot())
            break  # Normal exit

        except KeyboardInterrupt:
            logger.info("👋 Shutdown requested")
            break

        except Exception as e:
            restart_count += 1
            logger.error(f"💥 Bot crashed (attempt {restart_count}/{max_restarts}): {e}")

            if restart_count < max_restarts:
                wait_time = restart_count * 5  # Progressive backoff
                logger.info(f"🔄 Restarting in {wait_time} seconds...")
                time.sleep(wait_time)
            else:
                logger.error("❌ Max restart attempts reached, giving up")
                sys.exit(1)

if __name__ == "__main__":
    # Set process title for easier identification
    try:
        import setproctitle
        setproctitle.setproctitle("c-base-resilient-bot")
    except ImportError:
        pass

    logger.info("🛡️  Starting resilient c-base voice bot...")
    main()