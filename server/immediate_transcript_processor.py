"""
Immediate Transcript Display Processor

This processor ensures that user transcripts are immediately displayed in the UI
before being sent to the response pipeline (RAG, txt2sql, LLM).

This provides instant feedback to users while the backend systems process the query.
"""

import asyncio
from typing import Any
from loguru import logger

from pipecat.frames.frames import (
    TranscriptionFrame, 
    TextFrame, 
    Frame,
    UserImageRawFrame,
    BotSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameProcessor, FrameDirection


class ImmediateTranscriptProcessor(FrameProcessor):
    """
    Processor that immediately forwards user transcripts to the UI 
    before sending them through the processing pipeline.
    """
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._last_transcript_text = ""
        self._transcript_count = 0
    
    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process frames, ensuring immediate transcript display."""
        
        # Handle transcription frames (user speech)
        if isinstance(frame, TranscriptionFrame) and direction == FrameDirection.UPSTREAM:
            self._transcript_count += 1
            transcript_text = frame.text
            
            # Log the transcript for debugging
            logger.debug(f"📝 ImmediateTranscript: #{self._transcript_count} - '{transcript_text[:50]}...'")
            
            # Check if this is a new or different transcript
            if transcript_text != self._last_transcript_text:
                logger.info(f"👤 User transcript: {transcript_text}")
                self._last_transcript_text = transcript_text
                
                # Forward the transcription frame immediately to upstream (UI)
                # This ensures the UI gets the transcript before any processing happens
                await self.push_frame(frame, FrameDirection.UPSTREAM)
                
                # Also create a simple text frame for immediate UI feedback
                # This can help ensure the UI updates even if transcript processing differs
                feedback_frame = TextFrame(f"Processing: {transcript_text[:30]}...")
                
                # Small delay to ensure UI processes the transcript first
                await asyncio.sleep(0.01)
                
                # Continue with normal processing downstream
                await self.push_frame(frame, direction)
            else:
                # Same transcript - just pass through normally
                await self.push_frame(frame, direction)
                
        # Handle other frame types normally
        else:
            await self.push_frame(frame, direction)


class TextPreviewProcessor(FrameProcessor):
    """
    Shows a preview of what the user is saying in real-time,
    even before the transcript is finalized.
    """
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._active_preview = None
    
    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process frames to show text previews."""
        
        if isinstance(frame, TranscriptionFrame) and direction == FrameDirection.UPSTREAM:
            # Show immediate preview of what user is saying
            if frame.text and len(frame.text.strip()) > 3:  # Only for meaningful text
                preview_text = frame.text.strip()
                
                # Create preview frame for UI
                preview_frame = TextFrame(f">>> {preview_text}")
                
                # Send preview upstream immediately
                await self.push_frame(preview_frame, FrameDirection.UPSTREAM)
                
                logger.debug(f"🔍 TextPreview: '{preview_text[:30]}...'")
        
        # Always pass the original frame through
        await self.push_frame(frame, direction)


__all__ = [
    "ImmediateTranscriptProcessor",
    "TextPreviewProcessor"
]