"""
Robust WhisperSTT wrapper that handles broken pipe errors and provides automatic recovery.
"""

import asyncio
import time
from typing import Optional
from loguru import logger

from pipecat.frames.frames import Frame, AudioRawFrame, ErrorFrame
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.services.whisper.stt import WhisperSTTServiceMLX, MLXModel


class RobustWhisperSTTService(FrameProcessor):
    """
    A robust wrapper around WhisperSTTServiceMLX that handles broken pipe errors
    and provides automatic recovery with backoff.
    """
    
    def __init__(
        self,
        model: MLXModel = MLXModel.LARGE_V3_TURBO_Q4,
        language: Optional[str] = None,
        task: str = 'transcribe',
        no_speech_prob: float = 0.4,
        max_retries: int = 3,
        retry_delay: float = 2.0,
        max_retry_delay: float = 10.0
    ):
        super().__init__()
        self._model = model
        self._language = language
        self._task = task
        self._no_speech_prob = no_speech_prob
        self._max_retries = max_retries
        self._retry_delay = retry_delay
        self._max_retry_delay = max_retry_delay
        
        self._stt_service: Optional[WhisperSTTServiceMLX] = None
        self._current_retries = 0
        self._last_error_time = 0
        self._error_count = 0
        self._initialization_failed = False
        
        # Initialize the service
        self._initialize_service()
    
    def _initialize_service(self) -> bool:
        """Initialize the WhisperSTT service with retry logic."""
        for attempt in range(self._max_retries):
            try:
                logger.info(f"Initializing WhisperSTT service (attempt {attempt + 1}/{self._max_retries})")
                
                # Clean up old service if it exists
                if self._stt_service:
                    try:
                        # Try to cleanup any existing subprocess
                        if hasattr(self._stt_service, '_whisper_runner'):
                            self._stt_service._whisper_runner = None
                    except:
                        pass
                    self._stt_service = None
                
                # Create new service
                self._stt_service = WhisperSTTServiceMLX(
                    model=self._model,
                    language=self._language,
                    task=self._task,
                    no_speech_prob=self._no_speech_prob
                )
                
                # Set up the output callback to capture transcriptions
                original_push_frame = self._stt_service.push_frame
                async def wrapped_push_frame(frame, direction):
                    await self.push_frame(frame, direction)
                
                self._stt_service.push_frame = wrapped_push_frame
                
                logger.info("WhisperSTT service initialized successfully")
                self._current_retries = 0
                self._initialization_failed = False
                return True
                
            except Exception as e:
                logger.error(f"WhisperSTT initialization failed (attempt {attempt + 1}): {e}")
                if attempt < self._max_retries - 1:
                    delay = min(self._retry_delay * (2 ** attempt), self._max_retry_delay)
                    logger.info(f"Retrying in {delay} seconds...")
                    time.sleep(delay)
                else:
                    logger.error("All WhisperSTT initialization attempts failed")
                    self._stt_service = None
                    self._initialization_failed = True
                    return False
        return False
    
    def _should_retry_error(self, error: Exception) -> bool:
        """Check if an error should trigger a retry."""
        error_str = str(error).lower()
        retry_patterns = [
            "broken pipe",
            "connection reset",
            "connection aborted", 
            "process terminated",
            "subprocess ended",
            "errno 32",
            "bad file descriptor",
            "no such process"
        ]
        return any(pattern in error_str for pattern in retry_patterns)
    
    async def _handle_error_with_recovery(self, error: Exception) -> bool:
        """Handle error and attempt recovery if appropriate."""
        current_time = time.time()
        
        # Rate limit error recovery attempts  
        if current_time - self._last_error_time < 1.0:
            self._error_count += 1
            if self._error_count > 5:
                logger.error("Too many errors in short timeframe, backing off")
                await asyncio.sleep(5)
                self._error_count = 0
        else:
            self._error_count = 1
        
        self._last_error_time = current_time
        
        if self._should_retry_error(error) and self._current_retries < self._max_retries:
            self._current_retries += 1
            logger.warning(f"Attempting to recover from WhisperSTT error (attempt {self._current_retries}/{self._max_retries}): {error}")
            
            # Re-initialize the service
            await asyncio.sleep(0.5)  # Brief pause before retry
            if self._initialize_service():
                logger.info("WhisperSTT service recovered successfully")
                return True
            else:
                logger.error("Failed to recover WhisperSTT service")
                return False
        else:
            logger.error(f"WhisperSTT error not recoverable or max retries exceeded: {error}")
            return False
    
    async def process_frame(self, frame: Frame, direction: str) -> None:
        """Process frames with error handling and recovery."""
        # Pass through non-audio frames
        if not isinstance(frame, AudioRawFrame):
            await self.push_frame(frame, direction)
            return
        
        # Skip if service is not available
        if not self._stt_service or self._initialization_failed:
            logger.debug("WhisperSTT service not available, skipping audio frame")
            return
        
        try:
            # Process the audio frame through the STT service
            await self._stt_service.process_frame(frame, direction)
                
        except Exception as e:
            logger.error(f"WhisperSTT processing error: {e}")
            
            # Try to recover from the error
            recovery_success = await self._handle_error_with_recovery(e)
            
            if recovery_success:
                # Retry processing the frame
                try:
                    logger.debug("Retrying frame processing after recovery")
                    await self._stt_service.process_frame(frame, direction)
                except Exception as retry_error:
                    logger.error(f"WhisperSTT retry failed: {retry_error}")
                    # Don't send error frames as they can disrupt the pipeline
                    # Just log and continue
            else:
                # Recovery failed, log but continue
                logger.warning(f"WhisperSTT processing failed and could not recover: {e}")
                # Don't send error frames to avoid disrupting the pipeline