"""
Language Preference Processor - Handles manual language selection from client
"""

from pipecat.frames.frames import Frame, TranscriptionFrame
from pipecat.processors.frame_processor import FrameProcessor
from loguru import logger


class LanguagePreferenceProcessor(FrameProcessor):
    """Processor that handles manual language preference and overrides automatic detection."""
    
    def __init__(self):
        super().__init__()
        self._user_language_preference = 'en'  # Default to English
        logger.info("LanguagePreferenceProcessor initialized")
    
    def set_language_preference(self, language: str):
        """Set the user's language preference."""
        self._user_language_preference = language
        logger.info(f"Language preference set to: {language}")
    
    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        
        # Handle transcription frames - add manual language tag ALWAYS
        if isinstance(frame, TranscriptionFrame):
            user_query = frame.text.strip()
            
            # Just pass through the original text (no language tags)
            enhanced_text = user_query
            enhanced_frame = TranscriptionFrame(
                text=enhanced_text,
                user_id=frame.user_id,
                timestamp=frame.timestamp
            )
            
            logger.info(f"Manual language set to: {self._user_language_preference} for text: {user_query[:50]}...")
            await self.push_frame(enhanced_frame)
        else:
            await self.push_frame(frame)


# Global instance
_language_processor = None

def get_language_preference_processor() -> LanguagePreferenceProcessor:
    """Get the global language preference processor instance."""
    global _language_processor
    if _language_processor is None:
        _language_processor = LanguagePreferenceProcessor()
    return _language_processor