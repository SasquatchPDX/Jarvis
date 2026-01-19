"""
Multilingual RAG Processor for Pipecat Pipeline
Integrates translation and multilingual TTS with the RAG system.
"""

import asyncio
from typing import Optional
from loguru import logger

from pipecat.frames.frames import (
    Frame, 
    TranscriptionFrame,
    LLMTextFrame,
    StartFrame
)
from pipecat.processors.frame_processor import FrameProcessor
from simple_rag_system import get_simple_rag, SimpleSpaceStationRAG
from translation_service import get_translation_service
from multilingual_tts import get_multilingual_tts


class MultilingualRAGProcessor(FrameProcessor):
    """
    Frame processor that provides multilingual RAG responses with appropriate TTS.
    Detects user language, queries RAG in English, and responds in user's language.
    """
    
    def __init__(
        self,
        rag_system: Optional[SimpleSpaceStationRAG] = None,
        enable_translation: bool = True,
        enable_multilingual_tts: bool = True,
        direct_rag_mode: bool = True  # Use RAG directly instead of context injection
    ):
        super().__init__()
        self.rag_system = rag_system or get_simple_rag()
        self.enable_translation = enable_translation
        self.enable_multilingual_tts = enable_multilingual_tts
        self.direct_rag_mode = direct_rag_mode
        self._started = False
        
        # Services
        self.translation_service = get_translation_service() if enable_translation else None
        self.tts_service = get_multilingual_tts() if enable_multilingual_tts else None
        
        logger.info(f"Initialized MultilingualRAGProcessor (translation={enable_translation}, multilingual_tts={enable_multilingual_tts})")
    
    async def process_frame(self, frame, direction):
        """Process frames with multilingual RAG capabilities."""
        await super().process_frame(frame, direction)
        
        # Wait for pipeline to start
        if not self._started:
            if isinstance(frame, StartFrame):
                self._started = True
                logger.debug("MultilingualRAGProcessor started")
            await self.push_frame(frame, direction)
            return
        
        # Handle user transcriptions 
        if isinstance(frame, TranscriptionFrame):
            if self.direct_rag_mode:
                await self._handle_multilingual_rag_query(frame)
                return
            else:
                # Context injection mode - enhance frame with context
                enhanced_frame = await self._enhance_with_multilingual_context(frame)
                await self.push_frame(enhanced_frame, direction)
                return
        
        # Pass through all other frames
        await self.push_frame(frame, direction)
    
    async def _handle_multilingual_rag_query(self, frame: TranscriptionFrame):
        """Handle user query with full multilingual RAG pipeline."""
        try:
            user_query = frame.text.strip()
            logger.info(f"Processing multilingual RAG query: {user_query}")
            
            # Skip very short queries
            if len(user_query) < 5:
                await self.push_frame(frame)
                return
            
            # Detect user's language
            user_language = 'en'
            if self.enable_translation and self.translation_service:
                user_language = self.translation_service.detect_query_language(user_query)
                logger.debug(f"Detected user language: {user_language}")
            
            # Get RAG response without auto-translation (bot will handle language)
            # RAG system can translate query internally for search, but returns English context
            rag_response = self.rag_system.query_with_context(
                user_query, 
                translate_response=False  # Let the bot handle language response
            )
            
            if not rag_response:
                rag_response = "I'm having trouble accessing information right now."
            
            # Create LLM response frame
            response_frame = LLMTextFrame(text=rag_response)
            await self.push_frame(response_frame)
            
            # Generate multilingual audio if enabled
            if self.enable_multilingual_tts and self.tts_service:
                await self._generate_multilingual_audio(rag_response, user_language)
            
        except Exception as e:
            logger.error(f"Multilingual RAG query processing failed: {e}")
            # Fall back to original frame
            await self.push_frame(frame)
    
    async def _generate_multilingual_audio(self, text: str, language: str):
        """Generate audio in the appropriate language."""
        try:
            if not self.tts_service.is_language_supported(language):
                logger.warning(f"Language {language} not supported for TTS, using English")
                language = 'en'
            
            # Generate speech file
            audio_path = self.tts_service.synthesize_speech(text, language)
            
            if audio_path:
                logger.debug(f"Generated {language} audio: {audio_path}")
                # Note: Audio frame creation would depend on your specific audio pipeline setup
                # This would typically involve reading the audio file and creating AudioFrame
                # For now, we log the success - integration with audio pipeline depends on your setup
            else:
                logger.error(f"Failed to generate {language} audio")
                
        except Exception as e:
            logger.error(f"Multilingual audio generation failed: {e}")
    
    async def _enhance_with_multilingual_context(self, frame: TranscriptionFrame) -> TranscriptionFrame:
        """Enhance transcription frame with multilingual context."""
        try:
            user_query = frame.text.strip()
            
            # Skip enhancement for very short queries
            if len(user_query) < 10:
                return frame
            
            # Detect user language for potential translation needs
            user_language = 'en'
            if self.enable_translation and self.translation_service:
                user_language = self.translation_service.detect_query_language(user_query)
                logger.debug(f"Detected user language: {user_language}")
            
            # Get relevant context (RAG system handles translation internally)
            context = self.rag_system.get_relevant_context(user_query, max_length=800)
            
            if context and len(context.strip()) > 0:
                # Create enhanced frame with context only
                enhanced_text = f"[RAG Context: {context}]\n\nUser: {user_query}"
                enhanced_frame = TranscriptionFrame(
                    text=enhanced_text,
                    user_id=frame.user_id,
                    timestamp=frame.timestamp
                )
                logger.debug(f"Enhanced query with multilingual context ({len(context)} chars)")
                return enhanced_frame
            else:
                # No context found, return original frame
                logger.debug("No multilingual context found, using original query")
                return frame
                
        except Exception as e:
            logger.error(f"Multilingual context enhancement failed: {e}")
            return frame


class TranslationAwareRAGProcessor(FrameProcessor):
    """
    Enhanced RAG processor that provides translation-aware context injection.
    """
    
    def __init__(
        self,
        rag_system: Optional[SimpleSpaceStationRAG] = None,
        enable_translation: bool = True,
        max_context_length: int = 800
    ):
        super().__init__()
        self.rag_system = rag_system or get_simple_rag()
        self.enable_translation = enable_translation
        self.max_context_length = max_context_length
        self._started = False
        
        self.translation_service = get_translation_service() if enable_translation else None
        
        logger.info(f"Initialized TranslationAwareRAGProcessor (translation={enable_translation})")
    
    async def process_frame(self, frame, direction):
        """Process frames with translation-aware context enhancement."""
        await super().process_frame(frame, direction)
        
        # Wait for pipeline to start
        if not self._started:
            if isinstance(frame, StartFrame):
                self._started = True
            await self.push_frame(frame, direction)
            return
        
        # Enhance transcription frames with translated context
        if isinstance(frame, TranscriptionFrame):
            enhanced_frame = await self._enhance_with_translated_context(frame)
            await self.push_frame(enhanced_frame, direction)
        else:
            await self.push_frame(frame, direction)
    
    async def _enhance_with_translated_context(self, frame: TranscriptionFrame) -> TranscriptionFrame:
        """Enhance query with context, handling translation as needed."""
        try:
            user_query = frame.text.strip()
            
            # Skip enhancement for very short queries
            if len(user_query) < 10:
                return frame
            
            # Get context using the RAG system's built-in translation
            context = self.rag_system.get_relevant_context(
                user_query, 
                max_length=self.max_context_length
            )
            
            if context and len(context.strip()) > 0:
                # Create enhanced frame with context
                enhanced_text = f"[Knowledge Context: {context}]\n\nUser Query: {user_query}"
                enhanced_frame = TranscriptionFrame(
                    text=enhanced_text,
                    user_id=frame.user_id,
                    timestamp=frame.timestamp
                )
                logger.debug(f"Enhanced query with translated context ({len(context)} chars)")
                return enhanced_frame
            else:
                return frame
                
        except Exception as e:
            logger.error(f"Translation-aware context enhancement failed: {e}")
            return frame


# Factory functions for easy integration
def create_multilingual_rag_processor(
    enable_translation: bool = True,
    enable_multilingual_tts: bool = True,
    direct_mode: bool = True
) -> MultilingualRAGProcessor:
    """Create a multilingual RAG processor with specified settings."""
    return MultilingualRAGProcessor(
        enable_translation=enable_translation,
        enable_multilingual_tts=enable_multilingual_tts,
        direct_rag_mode=direct_mode
    )

def create_translation_aware_context_processor(
    enable_translation: bool = True,
    max_context: int = 800
) -> TranslationAwareRAGProcessor:
    """Create a translation-aware context processor."""
    return TranslationAwareRAGProcessor(
        enable_translation=enable_translation,
        max_context_length=max_context
    )