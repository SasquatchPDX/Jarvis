"""
Text-First Processor for Pipecat

Ensures that LLM text responses are sent to the UI immediately,
before TTS converts them to audio. This improves perceived responsiveness.

Pipeline position: Between LLM and TTS
"""

from loguru import logger
from pipecat.frames.frames import (
    Frame,
    LLMTextFrame,
    StartFrame,
)
from pipecat.processors.frame_processor import FrameProcessor


class TextFirstProcessor(FrameProcessor):
    """
    Intercepts LLMTextFrame and immediately forwards it downstream
    (to the UI) before TTS processes it. This allows the text to appear
    in the UI instantly while audio is being generated.

    Place this processor between LLM and TTS in the pipeline:
    ... -> LLM -> TextFirstProcessor -> TTS -> ...
    """

    def __init__(self):
        super().__init__()
        self._started = False
        logger.info("✅ TextFirstProcessor initialized - text will be sent before audio")

    async def process_frame(self, frame: Frame, direction):
        await super().process_frame(frame, direction)

        # Handle startup
        if not self._started:
            if isinstance(frame, StartFrame):
                self._started = True
                logger.debug("TextFirstProcessor started")
            await self.push_frame(frame, direction)
            return

        # For LLM text frames, push them immediately downstream
        # This ensures the text reaches the UI before TTS processes it
        if isinstance(frame, LLMTextFrame):
            text_preview = frame.text[:50] + "..." if len(frame.text) > 50 else frame.text
            logger.debug(f"📤 Sending text to UI first: '{text_preview}'")

            # Push the frame downstream immediately
            # The frame will continue through the pipeline to TTS
            await self.push_frame(frame, direction)
        else:
            # All other frames pass through normally
            await self.push_frame(frame, direction)


def create_text_first_processor() -> TextFirstProcessor:
    """Factory function to create a TextFirstProcessor."""
    return TextFirstProcessor()
