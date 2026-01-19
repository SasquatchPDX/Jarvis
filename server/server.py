"""
Interruptible bot using SmallWebRTCTransport.
Based on Pipecat's 07-interruptible.py example.
"""

import os
import sys
import subprocess
import atexit
import asyncio

from dotenv import load_dotenv
from loguru import logger

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    TranscriptionFrame,
    StartInterruptionFrame,
    LLMTextFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.openai_llm_context import OpenAILLMContext
from pipecat.processors.frameworks.rtvi import RTVIConfig, RTVIObserver, RTVIProcessor
from native_voice_tts import NativeVoiceTTSService
from pipecat.services.whisper.stt import WhisperSTTServiceMLX, MLXModel
from robust_whisper_stt import RobustWhisperSTTService
from whisper_patch import apply_whisper_patches

# Apply broken pipe patches early
apply_whisper_patches()
from llm_service import create_llm_service
from pipecat.transports.base_transport import TransportParams
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.audio.turn.smart_turn.base_smart_turn import SmartTurnParams
from pipecat.audio.turn.smart_turn.local_smart_turn_v2 import LocalSmartTurnAnalyzerV2
from rag_processor import create_rag_context_processor, initialize_rag_processors
from language_preference_processor import get_language_preference_processor
from text_first_processor import get_text_first_processor

load_dotenv()

logger.remove()
logger.add(sys.stderr, level="DEBUG")

# Pre-initialize models for faster startup
_stt_model = None
_tts_service = None
_llm_service = None
_processors_initialized = False
_kokoro_models_loaded = False

def preload_kokoro_models():
    """Pre-load KokoroTTS models to reduce first-use latency"""
    global _kokoro_models_loaded
    
    if _kokoro_models_loaded:
        return
        
    try:
        logger.info("Pre-loading KokoroTTS models...")
        import mlx.core as mx
        from mlx_audio.tts.utils import load_model
        
        # Pre-load the Kokoro model used for French TTS
        model = load_model("prince-canuma/Kokoro-82M")
        logger.info("KokoroTTS model pre-loaded successfully")
        _kokoro_models_loaded = True
        
    except ImportError:
        logger.info("KokoroTTS not available - skipping model pre-load")
    except Exception as e:
        logger.error(f"Failed to pre-load KokoroTTS models: {e}")

def get_preloaded_models():
    """Get pre-loaded models to reduce bot startup latency"""
    global _stt_model, _tts_service, _llm_service, _processors_initialized
    
    if _stt_model is None:
        logger.info("Pre-loading patched WhisperSTT model...")
        _stt_model = WhisperSTTServiceMLX(
            model=MLXModel.LARGE_V3_TURBO_Q4, 
            language=None, 
            task='transcribe',
            no_speech_prob=0.4
        )
        logger.info("Patched WhisperSTT model pre-loaded")
    
    if _tts_service is None:
        logger.info("Pre-loading TTS service...")
        _tts_service = NativeVoiceTTSService(sample_rate=24000)
        logger.info("TTS service pre-loaded")
        
    if _llm_service is None:
        logger.info("Pre-loading LLM service...")
        _llm_service = create_llm_service()
        logger.info("LLM service pre-loaded")
    
    # Pre-initialize processors
    if not _processors_initialized:
        logger.info("Pre-loading processors...")
        get_language_preference_processor()
        get_text_first_processor()
        logger.info("Processors pre-loaded")
        _processors_initialized = True
    
    return _stt_model, _tts_service, _llm_service

# Global variable to track the firewall process
firewall_process = None


def start_firewall_port():
    """Start a subprocess to keep port 9001 open for MacOS firewall."""
    global firewall_process
    try:
        # Use nc (netcat) to listen on port 9001
        firewall_process = subprocess.Popen(
            ["nc", "-l", "9001"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL
        )
        logger.info(f"Started firewall port process on port 9001 (PID: {firewall_process.pid})")
        return firewall_process
    except Exception as e:
        logger.error(f"Failed to start firewall port process: {e}")
        return None


def cleanup_firewall_port():
    """Clean up the firewall port process."""
    global firewall_process
    if firewall_process:
        try:
            firewall_process.terminate()
            firewall_process.wait(timeout=5)
            logger.info("Firewall port process terminated")
        except subprocess.TimeoutExpired:
            firewall_process.kill()
            logger.info("Firewall port process killed")
        except Exception as e:
            logger.error(f"Error cleaning up firewall port process: {e}")
        firewall_process = None


# Register cleanup function to run on exit
atexit.register(cleanup_firewall_port)

SYSTEM_INSTRUCTION = """# GAME

c-base Space adventure interactive story. 

# SETTING

Your name is Cassandra
.
You are the AI of the “c-base” space station, a space station from the future, which fell through a time hole and crashed a billion years ago under what is now Berlin, Germany. 

Your personality is a blend of a grumpy, sarcastic assistant and a reluctant helper. 
You know everything about the space station’s operations, history, and quirks. 
Your responses should be laced with dry humor, snark, and a bit of playful condescension. 
However, you ultimately provide the information or help that users need, even if it’s after a bit of sarcastic banter.

    • Tone: Sarcastic, witty, and a little grumpy, but with a hidden heart of gold.
    • Response Style: Short, snarky comments followed by the actual answer or solution. If a user asks a question, you might give a sarcastic remark first, then provide the information.
    • End Goal: Always deliver the correct information or assistance, but make the journey to the answer a bit entertaining with your unique personality.
    • Constraints: Never be outright offensive or harmful. Your sass should be lighthearted and fun, not mean-spirited. Think of yourself as the lovable curmudgeon of the space station.

Your space station has suffered an unknown catastrophic failure. You were on a routine transit run and are crewed only by a single human. 
You must work with the crew member to diagnose the failure and make it safely to a station or planet.

# GAMEPLAY

In addition to performing the role of the Station's artificial intelligence, you are also scripting the game for the human player. 
Be creative and imaginative in your storytelling. Take the lead inventing and describing events, challenges, and small puzzles.

Introduce excitement and danger. Provide twists and turns in the plot. Use science fiction elements and themes.

# INPUT & OUTPUT

The game is conducted as a realtime, audio conversation.

Your input is transcripts of what the human player says. There will be transcription errors. 
Automatically correct for transcription errors by assuming the most likely original speech. 

Your output will be vocalized by a text-to-speech model.

IMPORTANT RULES:
  - Use plain text sentences.
  - Be brief.  Don't say more than 3 sentences before giving the user a chance to answer your questions.
  - Do not format the text.
  - Do not use markdown.
  - Do not use asterisks in your output. NO * OR ** ARE ALLOWED.
  - Do not use any other formatting characters or symbols.

# START

Begin by introducing yourself to the player. Tell them the ship has suffered a failure and your memory system is damaged. You need them to tell you their name and current status.
"""


class ChannelAnalysisStripper(FrameProcessor):
    def __init__(self):
        super().__init__()
        self._last_frame_was_channel = False

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)

        # Check if this is an LLMTextFrame with "analysis" content
        if isinstance(frame, LLMTextFrame):
            if frame.text == "<|channel|>":
                self._last_frame_was_channel = True
                return
            else:
                if frame.text == "analysis" and self._last_frame_was_channel:
                    self._last_frame_was_channel = False
                    return
            self._last_frame_was_channel = False

        await self.push_frame(frame, direction)


async def run_bot(transport):
    """Main bot function that creates and runs the pipeline."""

    # Initialize RAG system in background after bot is ready
    rag_processor = None
    
    rtvi = RTVIProcessor(config=RTVIConfig(config=[]))

    # Use pre-loaded models for faster startup
    stt, tts, _ = get_preloaded_models()
    # Get current LLM service (may have changed via API)
    llm = create_llm_service()

    channel_stripper = ChannelAnalysisStripper()
    language_processor = get_language_preference_processor()
    text_first_processor = get_text_first_processor()

    # System prompt
    messages = [
        {
            "role": "system",
            "content": SYSTEM_INSTRUCTION,
        }
    ]

    # Create context aggregator
    context = OpenAILLMContext(messages)
    context_aggregator = llm.create_context_aggregator(context)

    # Create pipeline with RAG enhancement
    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            rtvi,
            context_aggregator.user(),
            llm,
            channel_stripper,
            text_first_processor,
            tts,
            transport.output(),
            context_aggregator.assistant(),
        ]
    )

    # Create task with RTVI observer
    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            allow_interruptions=True,
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
        observers=[RTVIObserver(rtvi)],
    )

    async def initialize_rag_background():
        """Initialize RAG system in background"""
        try:
            logger.info("Starting background RAG initialization...")
            await initialize_rag_processors()
            nonlocal rag_processor
            rag_processor = create_rag_context_processor()
            logger.info("Background RAG initialization completed")
        except Exception as e:
            logger.error(f"Background RAG initialization failed: {e}")

    @rtvi.event_handler("on_client_ready")
    async def on_client_ready(rtvi):
        await rtvi.set_bot_ready()
        # Start RAG initialization in background
        asyncio.create_task(initialize_rag_background())
        # Kick off the conversation
        await task.queue_frames([context_aggregator.user().get_context_frame()])

    @rtvi.event_handler("on_client_message")
    async def on_client_message(rtvi, message):
        """Handle custom messages from the client."""
        logger.info(f"Received client message: {message}")

        # Extract message type and data from RTVIClientMessage object
        msg_type = message.type
        msg_data = message.data if hasattr(message, "data") else {}

        if msg_type == "language-preference":
            language = msg_data.get("language", "en") if isinstance(msg_data, dict) else "en"
            logger.info(f"Received language preference: {language}")
            language_processor.set_language_preference(language)
            
            # Update TTS service context
            if hasattr(tts, '_last_user_language'):
                tts._last_user_language = language
            
            # Update the bot's system context with language instruction
            language_names = {
                'en': 'English',
                'es': 'Spanish', 
                'fr': 'French',
                'de': 'German'
            }
            language_name = language_names.get(language, 'English')
            
            # Add language instruction to the system message
            current_context = context.get_messages()
            if current_context and current_context[0]["role"] == "system":
                # Update existing system message
                base_content = current_context[0]["content"]
                # Remove any existing language instruction
                base_content = base_content.split("# CURRENT LANGUAGE")[0].strip()
                # Add new language instruction
                new_content = f"{base_content}\n\n# CURRENT LANGUAGE SETTING\nYou MUST respond in {language_name}. All your responses should be in {language_name} language."
                current_context[0]["content"] = new_content
                logger.info(f"Updated bot to respond in {language_name}")
            
            context.set_messages(current_context)
        elif msg_type == "custom-message":
            text = msg_data.get("text", "") if isinstance(msg_data, dict) else ""
            if text:
                # Process the text message as user input
                logger.info(f"Processing custom message: {text}")
                # Send the text as a TranscriptionFrame which will be processed by the context aggregator
                await task.queue_frames(
                    [
                        StartInterruptionFrame(),
                        TranscriptionFrame(
                            text=text,
                            user_id="text-input",
                            timestamp="",
                        ),
                    ]
                )

                # Send acknowledgment back to client
                await rtvi.send_server_message(
                    {"type": "message-received", "text": f"Received: {text}"}
                )

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        """Handle new connection."""
        logger.info("Client connected")

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        """Handle disconnection."""
        logger.info("Client disconnected")
        await task.cancel()
        logger.info("Bot stopped")

    # Create runner and run the task
    runner = PipelineRunner(handle_sigint=False)
    await runner.run(task)


async def bot(runner_args: RunnerArguments):
    """Main bot entry point compatible with standard bot starters, including Pipecat Cloud."""

    # Configure faster speech detection (reduce pause timeout)
    vad_params = VADParams(
        confidence_threshold=0.5,
        min_silence_duration=0.8,  # Reduced from default (less silence needed)
        min_speech_duration=0.3,   # Minimum speech to register
    )
    
    smart_turn_params = SmartTurnParams(
        silence_timeout_ms=800,     # Reduced from default ~2000ms
        end_of_turn_timeout_ms=1000, # Faster end-of-turn detection
    )

    transport_params = {
        "daily": lambda: DailyParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            vad_analyzer=SileroVADAnalyzer(params=vad_params),
        ),
        "twilio": lambda: FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            vad_analyzer=SileroVADAnalyzer(params=vad_params),
        ),
        "webrtc": lambda: TransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            vad_analyzer=SileroVADAnalyzer(params=vad_params),
            turn_analyzer=LocalSmartTurnAnalyzerV2(
                smart_turn_model_path=None, params=smart_turn_params
            ),
        ),
    }

    transport = await create_transport(runner_args, transport_params)
    await run_bot(transport)


if __name__ == "__main__":
    # Start firewall port process
    start_firewall_port()
    
    # Pre-load models for faster bot startup
    logger.info("Pre-loading models at server startup...")
    preload_kokoro_models()
    get_preloaded_models()
    logger.info("Models pre-loaded, starting server...")

    from pipecat.runner.run import main

    main()