"""
Response Filter Processor for Pipecat Pipeline
Filters LLM responses to remove internal system instructions.
"""

from typing import AsyncGenerator
from pipecat.frames.frames import Frame, TextFrame
from pipecat.processors.frame_processor import FrameProcessor
from loguru import logger
from response_filter import ResponseFilter


class ResponseFilterProcessor(FrameProcessor):
    """Pipecat processor that filters LLM responses to remove internal instructions."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.filter = ResponseFilter()
        logger.info("ResponseFilterProcessor initialized")

    async def process_frame(self, frame: Frame) -> AsyncGenerator[Frame, None]:
        """Process frames and filter TextFrame content."""

        if isinstance(frame, TextFrame):
            original_text = frame.text

            # Check if this might be an LLM response with internal content
            if self.filter.is_internal_content(original_text):
                logger.info(f"Filtering potential internal content: {original_text[:100]}...")

                # Clean the response
                cleaned_text = self.filter.clean_response(original_text)

                if cleaned_text != original_text:
                    logger.info(f"Response filtered: '{original_text}' -> '{cleaned_text}'")
                    # Create new TextFrame with cleaned content
                    filtered_frame = TextFrame(text=cleaned_text)
                    yield filtered_frame
                else:
                    # No changes needed
                    yield frame
            else:
                # Pass through unchanged
                yield frame
        else:
            # Pass through non-text frames unchanged
            yield frame