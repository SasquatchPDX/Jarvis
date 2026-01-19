"""
Monkey patch for WhisperSTTServiceMLX to handle broken pipe errors robustly.
This patches the _transcribe_audio method to retry on broken pipe errors.
"""

import asyncio
import time
from typing import AsyncGenerator, Any
import numpy as np
from loguru import logger

from pipecat.frames.frames import TranscriptionFrame, ErrorFrame
from pipecat.services.ai_services import TTSService 
from pipecat.services.whisper.stt import WhisperSTTServiceMLX
from pipecat.utils.time import time_now_iso8601


def patch_whisper_stt():
    """Apply the broken pipe fix patch to WhisperSTTServiceMLX."""
    
    # Store the original method
    original_run_stt = WhisperSTTServiceMLX.run_stt
    
    async def robust_run_stt(self, audio: bytes) -> AsyncGenerator[Any, None]:
        """
        Robust version of run_stt that handles broken pipe errors.
        """
        max_retries = 3
        retry_delay = 1.0
        
        for attempt in range(max_retries):
            try:
                # Try the original transcription
                async for frame in original_run_stt(self, audio):
                    yield frame
                return  # Success, exit the retry loop
                
            except Exception as e:
                error_str = str(e).lower()
                is_broken_pipe = any(pattern in error_str for pattern in [
                    "broken pipe", "errno 32", "bad file descriptor", 
                    "connection reset", "process terminated", "subprocess ended"
                ])
                
                if is_broken_pipe and attempt < max_retries - 1:
                    logger.warning(f"MLX Whisper broken pipe error (attempt {attempt + 1}/{max_retries}): {e}")
                    logger.info(f"Retrying after {retry_delay} seconds...")
                    await asyncio.sleep(retry_delay)
                    retry_delay *= 2  # Exponential backoff
                    continue
                else:
                    # Not a broken pipe error or max retries exceeded
                    logger.exception(f"MLX Whisper transcription error: {e}")
                    yield ErrorFrame(f"MLX Whisper transcription error: {str(e)}")
                    return
    
    # Replace the method
    WhisperSTTServiceMLX.run_stt = robust_run_stt
    logger.info("✅ WhisperSTT broken pipe patch applied successfully")


# Alternative approach: patch the mlx_whisper.transcribe call directly
def patch_mlx_whisper():
    """Patch mlx_whisper.transcribe to handle broken pipes."""
    try:
        import mlx_whisper
        
        # Store original function
        original_transcribe = mlx_whisper.transcribe
        
        def robust_transcribe(*args, **kwargs):
            """Robust wrapper around mlx_whisper.transcribe with retry logic."""
            max_retries = 3
            retry_delay = 1.0
            
            for attempt in range(max_retries):
                try:
                    return original_transcribe(*args, **kwargs)
                except Exception as e:
                    error_str = str(e).lower()
                    is_broken_pipe = any(pattern in error_str for pattern in [
                        "broken pipe", "errno 32", "bad file descriptor",
                        "connection reset", "process terminated", "subprocess ended"
                    ])
                    
                    if is_broken_pipe and attempt < max_retries - 1:
                        logger.warning(f"MLX Whisper subprocess error (attempt {attempt + 1}/{max_retries}): {e}")
                        logger.info(f"Retrying after {retry_delay} seconds...")
                        time.sleep(retry_delay)
                        retry_delay *= 2
                        continue
                    else:
                        # Re-raise the original error
                        raise e
            
            # This should never be reached
            raise RuntimeError("MLX Whisper failed after all retry attempts")
        
        # Replace the function
        mlx_whisper.transcribe = robust_transcribe
        logger.info("✅ mlx_whisper.transcribe broken pipe patch applied successfully")
        
    except ImportError:
        logger.warning("mlx_whisper not available, skipping patch")


def apply_whisper_patches():
    """Apply all WhisperSTT patches to handle broken pipe errors."""
    logger.info("Applying WhisperSTT broken pipe patches...")
    patch_whisper_stt()
    patch_mlx_whisper()
    logger.info("All WhisperSTT patches applied")