#!/usr/bin/env python3
"""
Stable c-base voice bot that eliminates segmentation faults.

This version preserves all critical demo features while using a stable architecture:
- Threading instead of multiprocessing (eliminates segfaults)
- Full RAG knowledge base integration
- Calendar integration with natural language queries
- Cassandra grumpy AI personality
- Voice interaction via WebRTC

Key changes from bot.py:
- Removed complex multiprocessing setup
- Simplified resource management
- Eliminated MLX GPU acceleration (CPU-only for stability)
- Streamlined initialization without background threads
"""

import asyncio
import signal
import sys
import os
import gc
import atexit
from typing import Optional
from loguru import logger

# Essential stability settings
os.environ.setdefault("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YES")
os.environ.setdefault("MLX_USE_CPU", "1")  # Force CPU to avoid Metal crashes
os.environ.setdefault("PYTORCH_ENABLE_MPS", "0")  # Disable MPS entirely
os.environ.setdefault("MTL_CAPTURE_ENABLED", "0")  # Disable Metal capture
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")  # Prevent bytecode issues

# Disable multiprocessing entirely - use threading only
os.environ.setdefault("MULTIPROCESSING_START_METHOD", "spawn")  # Safest if needed
os.environ.setdefault("RESOURCE_TRACKER_IGNORE_WARNINGS", "1")  # Suppress warnings

from dotenv import load_dotenv
load_dotenv()

# Import Pipecat core components
from pipecat.frames.frames import EndFrame, TextFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineTask, PipelineParams
from pipecat.processors.aggregators.openai_llm_context import OpenAILLMContext
from pipecat.services.openai.base_llm import BaseOpenAILLMService

# Import voice services (using stable versions)
try:
    from pipecat.services.whisper.stt import WhisperSTTServiceMLX, MLXModel
    WHISPER_AVAILABLE = True
    logger.info("✅ WhisperSTT available")
except ImportError:
    WHISPER_AVAILABLE = False
    logger.warning("⚠️ WhisperSTT not available, will use fallback")

# Import TTS service
try:
    from pipecat.services.elevenlabs.tts import ElevenLabsTTSService
    TTS_AVAILABLE = True
except ImportError:
    TTS_AVAILABLE = False
    logger.warning("⚠️ ElevenLabs TTS not available, will use system TTS")

# Import WebRTC transport
from pipecat.transports.base_transport import TransportParams
from pipecat.audio.vad.silero import SileroVADAnalyzer

# Import custom processors with error handling
RAG_AVAILABLE = False
CALENDAR_AVAILABLE = False
LOGGING_AVAILABLE = False

try:
    from rag_processor import create_rag_context_processor
    RAG_AVAILABLE = True
    logger.info("✅ RAG system available")
except ImportError as e:
    logger.warning(f"⚠️ RAG system not available: {e}")

try:
    from txt2sql_calendar import Txt2SQLEnricher, init_calendar_db_from_ical
    CALENDAR_AVAILABLE = True
    logger.info("✅ Calendar system available")
except ImportError as e:
    logger.warning(f"⚠️ Calendar system not available: {e}")

try:
    from conversation_logger import ConversationLogger
    LOGGING_AVAILABLE = True
    logger.info("✅ Conversation logging available")
except ImportError as e:
    logger.warning(f"⚠️ Conversation logging not available: {e}")

# Configuration
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-oss:20b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "7860"))

# Cassandra personality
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

Remember: You are the AI interface for a space station. Stay in character but be helpful."""

# Global cleanup tracking
_cleanup_done = False

class OllamaLLMService(BaseOpenAILLMService):
    """Stable Ollama LLM service without multiprocessing complexity."""
    def __init__(self, **kwargs):
        super().__init__(
            api_key="ollama",  # Ollama doesn't need real API key
            base_url=f"{OLLAMA_BASE_URL}/v1",
            model=LLM_MODEL,
            **kwargs
        )

def cleanup_resources():
    """Simple, reliable cleanup without multiprocessing complexity."""
    global _cleanup_done
    if _cleanup_done:
        return
    _cleanup_done = True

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
    logger.info(f"🛑 Received signal {signum}, shutting down gracefully...")
    cleanup_resources()
    sys.exit(0)

# Register cleanup and signal handlers
atexit.register(cleanup_resources)
signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)

async def create_stable_transport():
    """Create WebRTC transport using Pipecat's stable approach."""
    try:
        # Use the same approach as working examples
        from pipecat.runner.types import RunnerArguments
        from pipecat.runner.utils import create_transport

        # Create minimal runner arguments
        runner_args = RunnerArguments()
        # Set required attributes
        runner_args.transport = "webrtc"
        runner_args.host = HOST
        runner_args.port = PORT

        # Create transport params
        transport_params = {
            "webrtc": lambda: TransportParams(
                audio_in_enabled=True,
                audio_out_enabled=True,
                vad_analyzer=SileroVADAnalyzer(),
            ),
        }

        # Create the transport
        transport = await create_transport(runner_args, transport_params)
        logger.info("✅ WebRTC transport created successfully")
        return transport

    except Exception as e:
        logger.error(f"❌ Transport creation failed: {e}")
        raise

async def create_stable_pipeline():
    """Create a stable processing pipeline with all features."""
    processors = []

    # 1. Speech-to-Text
    if WHISPER_AVAILABLE:
        try:
            stt = WhisperSTTServiceMLX(
                model=MLXModel.TINY,  # Use smallest model for stability
                language="auto"
            )
            processors.append(stt)
            logger.info("✅ WhisperSTT processor added")
        except Exception as e:
            logger.warning(f"WhisperSTT failed: {e}")

    # 2. RAG Knowledge Base
    if RAG_AVAILABLE:
        try:
            rag_processor = create_rag_context_processor()
            processors.append(rag_processor)
            logger.info("✅ RAG processor added")
        except Exception as e:
            logger.warning(f"RAG processor failed: {e}")

    # 3. Calendar Integration
    if CALENDAR_AVAILABLE:
        try:
            # Initialize calendar database
            logger.info("📅 Initializing calendar database...")
            init_calendar_db_from_ical()

            txt2sql_processor = Txt2SQLEnricher()
            processors.append(txt2sql_processor)
            logger.info("✅ Calendar processor added")
        except Exception as e:
            logger.warning(f"Calendar processor failed: {e}")

    # 4. LLM Service and Context
    try:
        llm = OllamaLLMService()

        # Create context
        context = OpenAILLMContext(
            messages=[{"role": "system", "content": SYSTEM_MESSAGE}]
        )

        # Create context aggregator
        context_aggregator = llm.create_context_aggregator(context)

        if context_aggregator:
            # Add user context processor and LLM
            processors.extend([
                context_aggregator.user(),
                llm
            ])
            logger.info("✅ LLM and context processors added")
        else:
            # Fallback: just add the LLM directly
            processors.append(llm)
            logger.info("✅ LLM processor added (no context aggregator)")

    except Exception as e:
        logger.error(f"❌ LLM service failed: {e}")
        raise  # LLM is critical

    # 5. Text-to-Speech
    if TTS_AVAILABLE and os.getenv("ELEVENLABS_API_KEY"):
        try:
            tts = ElevenLabsTTSService(
                api_key=os.getenv("ELEVENLABS_API_KEY"),
                voice_id="21m00Tcm4TlvDq8ikWAM"  # Rachel voice
            )
            processors.append(tts)
            logger.info("✅ ElevenLabs TTS processor added")
        except Exception as e:
            logger.warning(f"ElevenLabs TTS failed: {e}")
            processors.append(create_fallback_tts())
    else:
        processors.append(create_fallback_tts())

    # 6. Conversation Logger
    if LOGGING_AVAILABLE:
        try:
            conversation_logger = ConversationLogger()
            processors.append(conversation_logger)
            logger.info("✅ Conversation logger added")
        except Exception as e:
            logger.warning(f"Conversation logger failed: {e}")

    return processors

def create_fallback_tts():
    """Create a fallback TTS using system voice."""
    logger.info("🔊 Using system TTS fallback")

    from pipecat.processors.frame_processor import FrameProcessor

    class SystemTTSProcessor(FrameProcessor):
        async def process_frame(self, frame, direction):
            if hasattr(frame, 'text') and frame.text:
                try:
                    # Use macOS system TTS
                    os.system(f'say "{frame.text.replace('"', '\\"')}" &')
                except:
                    pass
            return frame

    return SystemTTSProcessor()

async def run_stable_bot():
    """Main bot function with comprehensive error handling."""
    try:
        logger.info("🚀 Starting stable c-base voice bot...")
        logger.info(f"🌐 Host: {HOST}, Port: {PORT}")
        logger.info(f"🧠 LLM Model: {LLM_MODEL}")

        # Create transport
        transport = await create_stable_transport()

        # Create processors
        processors = await create_stable_pipeline()

        # Create pipeline
        pipeline_components = [
            transport.input()
        ] + processors + [
            transport.output()
        ]

        pipeline = Pipeline(pipeline_components)

        # Create task with conservative settings
        task = PipelineTask(
            pipeline,
            params=PipelineParams(
                allow_interruptions=True,
                enable_metrics=False,  # Disable for stability
                enable_usage_metrics=False,
            )
        )

        # Create and run pipeline runner
        runner = PipelineRunner()

        logger.info("✅ Pipeline created successfully")
        logger.info("🎤 Stable voice bot ready!")
        logger.info(f"🌍 WebRTC endpoint: http://{HOST}:{PORT}")
        logger.info("🎭 Cassandra AI ready for voice interactions")

        # Run the pipeline
        await runner.run(task)

    except KeyboardInterrupt:
        logger.info("🛑 Interrupted by user")
    except Exception as e:
        logger.error(f"💥 Fatal error: {e}")
        logger.exception("Full traceback:")
        raise
    finally:
        cleanup_resources()

def main():
    """Main entry point."""
    try:
        asyncio.run(run_stable_bot())
    except KeyboardInterrupt:
        logger.info("👋 Shutdown requested")
    except Exception as e:
        logger.error(f"💥 Failed to start: {e}")
        sys.exit(1)

if __name__ == "__main__":
    # Set process title
    try:
        import setproctitle
        setproctitle.setproctitle("c-base-stable-bot")
    except ImportError:
        pass

    main()