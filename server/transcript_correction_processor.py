"""
Transcript Correction Processor

Fixes common STT (speech-to-text) errors and misinterpretations,
particularly for domain-specific terms like "c-base".
"""

import re
from typing import Any
from loguru import logger

from pipecat.frames.frames import TranscriptionFrame, Frame
from pipecat.processors.frame_processor import FrameProcessor, FrameDirection


class TranscriptCorrectionProcessor(FrameProcessor):
    """
    Processor that corrects common STT errors in transcripts.

    Primary use case: Fixing "sea bass" / "sea base" → "c-base"
    unless the user is actually talking about fish or naval topics.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._correction_count = 0
        self._started = False

        # Words that indicate the user is actually talking about fish/naval topics
        self.fish_naval_keywords = {
            'fish', 'fishing', 'catch', 'ocean', 'marine', 'seafood',
            'cook', 'recipe', 'eat', 'fillet', 'grill', 'bake',
            'navy', 'naval', 'military', 'submarine', 'ship', 'fleet',
            'tactical', 'warfare', 'defense', 'attack', 'mission'
        }

    def _should_skip_correction(self, text: str) -> bool:
        """
        Check if we should skip c-base correction because the user
        is actually talking about fish or naval topics.
        """
        text_lower = text.lower()

        # Check for fish/naval keywords in the context
        for keyword in self.fish_naval_keywords:
            if keyword in text_lower:
                return True

        return False

    def _apply_corrections(self, text: str) -> tuple[str, bool]:
        """
        Apply text corrections to the transcript.

        Returns:
            (corrected_text, was_corrected)
        """
        original_text = text
        was_corrected = False

        # Skip correction if context suggests fish/naval topics
        if self._should_skip_correction(text):
            logger.debug("🐟 Skipping c-base correction - fish/naval context detected")
            return text, False

        # Fix "sea bass" -> "c-base" (case-insensitive)
        # Match word boundaries to avoid correcting mid-word
        pattern_seabass = re.compile(r'\b(sea\s*bass)\b', re.IGNORECASE)
        if pattern_seabass.search(text):
            text = pattern_seabass.sub('c-base', text)
            was_corrected = True

        # Fix "sea base" -> "c-base" (case-insensitive)
        pattern_seabase = re.compile(r'\b(sea\s*base)\b', re.IGNORECASE)
        if pattern_seabase.search(text):
            text = pattern_seabase.sub('c-base', text)
            was_corrected = True

        # Fix "seabase" (no space) -> "c-base"
        pattern_seabase_nospace = re.compile(r'\b(seabase)\b', re.IGNORECASE)
        if pattern_seabase_nospace.search(text):
            text = pattern_seabase_nospace.sub('c-base', text)
            was_corrected = True

        # Fix "C base" -> "c-base" (only if capital C followed by "base")
        pattern_cbase = re.compile(r'\b(C\s+base)\b')
        if pattern_cbase.search(text):
            text = pattern_cbase.sub('c-base', text)
            was_corrected = True

        if was_corrected:
            self._correction_count += 1
            logger.info(f"✏️  Transcript correction #{self._correction_count}: '{original_text}' → '{text}'")

        return text, was_corrected

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process frames and apply transcript corrections."""
        # Call parent's process_frame first (required for Pipecat 0.0.80+)
        await super().process_frame(frame, direction)

        # Handle startup - must receive StartFrame before processing
        if not self._started:
            from pipecat.frames.frames import StartFrame
            if isinstance(frame, StartFrame):
                self._started = True
                logger.debug("TranscriptCorrectionProcessor started")
            await self.push_frame(frame, direction)
            return

        # Process transcription frames in both directions (STT produces DOWNSTREAM frames)
        if isinstance(frame, TranscriptionFrame):
            original_text = frame.text

            # Apply corrections
            corrected_text, was_corrected = self._apply_corrections(original_text)

            # If text was corrected, create a new frame with corrected text
            if was_corrected:
                corrected_frame = TranscriptionFrame(
                    text=corrected_text,
                    user_id=frame.user_id,
                    timestamp=frame.timestamp,
                )
                await self.push_frame(corrected_frame, direction)
            else:
                # No correction needed, pass through original
                await self.push_frame(frame, direction)
        else:
            # Pass through all other frames unchanged
            await self.push_frame(frame, direction)


__all__ = ["TranscriptCorrectionProcessor"]
