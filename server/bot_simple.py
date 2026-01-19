"""
Simplified bot.py for c-base voice bot without multiprocessing complexity.
This version avoids the segmentation faults and semaphore leaks by using
a simpler threading model instead of multiprocessing.
"""

import asyncio
import signal
import sys
import os
from dotenv import load_dotenv
from loguru import logger

# Essential environment settings for stability
os.environ.setdefault("MULTIPROCESSING_START_METHOD", "spawn")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YES")

# Disable GPU usage entirely to prevent Metal crashes
os.environ.setdefault("MLX_USE_CPU", "1")
os.environ.setdefault("PYTORCH_ENABLE_MPS", "0")
os.environ.setdefault("MTL_CAPTURE_ENABLED", "0")

# Load environment variables
load_dotenv()

from pipecat.frames.frames import EndFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineTask
from pipecat.processors.aggregators.openai_llm_context import (
    OpenAILLMContext,
    OpenAILLMContextFrame
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.whisper.stt import WhisperSTTServiceMLX, MLXModel

# Import our custom processors
from txt2sql_calendar import Txt2SQLEnricher, init_calendar_db_from_ical, DB_POLICY
from simple_rag_system import get_simple_rag, RAGContextProcessor
from multilingual_rag_processor import MultilingualProcessor
from conversation_logger import ConversationLogger

# Bot configuration
LLM_MODEL = "gpt-oss:20b"
STT_MODEL = "whisper-1"
TTS_VOICE = "nova"
OLLAMA_URL = "http://localhost:11434"

# Global variables for cleanup
_pipeline_task = None
_transport = None

def cleanup_resources():
    """Simple cleanup without multiprocessing complexity."""
    try:
        logger.info("🧹 Cleaning up resources...")
        
        # Clean up MLX if available
        try:
            import mlx.core as mx
            mx.clear_cache()
            logger.info("🎮 Cleared MLX cache")
        except ImportError:
            pass
        except Exception as e:
            logger.debug(f"MLX cleanup error: {e}")
        
        logger.info("✅ Cleanup complete")
    except Exception as e:
        logger.error(f"Cleanup error: {e}")

def signal_handler(signum, frame):
    """Handle shutdown signals gracefully."""
    logger.info(f"🛑 Received signal {signum}, shutting down...")
    cleanup_resources()
    sys.exit(0)

async def create_pipeline(room_url: str, token: str):
    """Create the voice processing pipeline."""
    global _transport
    
    # Initialize calendar database
    logger.info("📅 Initializing calendar database...")
    init_calendar_db_from_ical()
    
    # Initialize RAG system
    logger.info("🧠 Initializing RAG system...")
    rag = get_simple_rag()
    
    # Configure transport
    _transport = DailyTransport(
        room_url,
        token,
        "Cassandra",
        DailyParams(
            audio_out_enabled=True,
            audio_in_enabled=True,
            transcription_enabled=False,
            vad_enabled=True,
            vad_analyzer=SileroVADAnalyzer()
        ),
    )
    
    # Configure services
    stt = WhisperSTTService(api_key="dummy-key", model=STT_MODEL)
    
    # Use a simpler LLM configuration
    llm = OpenAILLMService(
        api_key="dummy-key",
        base_url=f"{OLLAMA_URL}/v1",
        model=LLM_MODEL
    )
    
    tts = CartesiaTTSService(
        api_key="dummy-key",
        voice_id=TTS_VOICE,
        cartesia_version="2024-06-10",
    )
    
    # Configure context with system message
    context = OpenAILLMContext(
        [
            {
                "role": "system",
                "content": f"""You are Cassandra, the sarcastic but ultimately helpful AI of the c-base space station. 
You have access to the station's knowledge base and calendar system.

{DB_POLICY}

Stay in character as a grumpy but knowledgeable station AI who's seen it all.
Be concise in your responses - this is voice chat, not an essay."""
            }
        ]
    )
    
    # Create processors
    conversation_logger = ConversationLogger()
    txt2sql_enricher = Txt2SQLEnricher()
    rag_processor = RAGContextProcessor(rag)
    multilingual_processor = MultilingualProcessor()
    
    # Build pipeline
    pipeline = Pipeline([
        _transport.input(),
        stt,
        conversation_logger,
        txt2sql_enricher,
        rag_processor,
        multilingual_processor,
        context,
        llm,
        tts,
        _transport.output(),
        conversation_logger,
    ])
    
    return pipeline

async def main():
    """Main bot function."""
    global _pipeline_task
    
    # Set up signal handlers
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    logger.info("🚀 Starting Cassandra voice bot...")
    
    try:
        # Create Daily room
        daily_rest_helper = DailyRESTHelper(
            daily_api_key=os.getenv("DAILY_API_KEY", ""),
            daily_api_url=os.getenv("DAILY_API_URL", "https://api.daily.co/v1")
        )
        
        room: DailyRoomObject = await daily_rest_helper.create_room(
            DailyRoomParams(
                properties=DailyRoomProperties(
                    exp=60 * 60,  # 1 hour
                    enable_chat=False,
                    enable_knocking=False,
                    enable_prejoin_ui=False,
                    enable_network_ui=False,
                    enable_noise_cancellation_ui=False,
                )
            )
        )
        
        logger.info(f"📹 Daily room created: {room.url}")
        
        # Create pipeline
        pipeline = await create_pipeline(room.url, room.token)
        
        # Create and run pipeline task
        _pipeline_task = PipelineTask(pipeline)
        
        logger.info("🎙️ Cassandra is online and ready for voice chat!")
        logger.info(f"🌐 Room URL: {room.url}")
        
        # Run the pipeline
        await _pipeline_task
        
    except KeyboardInterrupt:
        logger.info("👋 Shutdown requested by user")
    except Exception as e:
        logger.error(f"❌ Bot error: {e}")
        raise
    finally:
        cleanup_resources()

if __name__ == "__main__":
    # Import additional dependencies here to avoid early loading
    from pipecat.vad.silero import SileroVADAnalyzer
    from pipecat.services.cartesia import CartesiaTTSService
    from pipecat.transports.daily import DailyParams
    
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("👋 Cassandra shutting down...")
    except Exception as e:
        logger.error(f"❌ Fatal error: {e}")
        sys.exit(1)