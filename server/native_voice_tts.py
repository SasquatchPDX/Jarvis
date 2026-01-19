"""
Native Voice TTS Service - Uses only macOS system voices for proper pronunciation
"""

import asyncio
import concurrent.futures
import os
import subprocess
import tempfile
from typing import AsyncGenerator, Optional
import numpy as np
import wave

from loguru import logger

from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.services.tts_service import TTSService
from pipecat.utils.tracing.service_decorators import traced_tts


class NativeVoiceTTSService(TTSService):
    """Simple TTS service using only native macOS voices for proper pronunciation."""
    
    def __init__(self, sample_rate: int = 24000, **kwargs):
        super().__init__(sample_rate=sample_rate, **kwargs)
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self._last_user_language = 'en'
        
        # Native voice mappings
        self.voice_map = {
            'en': 'Samantha',
            'es': 'Flo (Spanish (Spain))',
            'fr': 'Flo (French (France))', 
            'de': 'Anna'
        }
        
        logger.info("NativeVoiceTTSService initialized - using only system voices")
    
    def can_generate_metrics(self) -> bool:
        return True
    
    def _get_current_language(self) -> str:
        """Get the current manual language setting (no text parsing)."""
        logger.info(f"Native TTS: Using manual language setting: {self._last_user_language}")
        return self._last_user_language
    
    def _generate_audio_sync(self, text: str) -> bytes:
        """Generate audio using native system voices."""
        try:
            # Use current manual language setting
            language = self._get_current_language()
            
            # Use text as-is (no language tag cleaning needed)
            clean_text = text.strip()
            
            if not clean_text:
                raise ValueError("No text to synthesize")
            
            # Get voice
            voice = self.voice_map.get(language, self.voice_map['en'])
            logger.info(f"Native TTS: Using voice '{voice}' for language '{language}'")
            
            # Create temp file
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_file:
                output_path = tmp_file.name
            
            try:
                # Generate speech with native voice
                cmd = ['say', '-v', voice, '-o', output_path, '--data-format=LEI16@24000', clean_text]
                logger.info(f"Native TTS: Running command: {cmd}")
                
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
                
                if result.returncode != 0:
                    logger.error(f"Native TTS failed: {result.stderr}")
                    raise RuntimeError(f"say command failed: {result.stderr}")
                
                # Read the wav file
                with wave.open(output_path, 'rb') as wav_file:
                    frames = wav_file.readframes(wav_file.getnframes())
                    sample_width = wav_file.getsampwidth()
                    
                    if sample_width == 2:  # 16-bit
                        audio_np = np.frombuffer(frames, dtype=np.int16)
                        logger.info(f"Native TTS: Generated {len(audio_np)} samples for '{language}' using '{voice}'")
                        return audio_np.tobytes()
                    else:
                        raise ValueError(f"Unsupported sample width: {sample_width}")
                        
            finally:
                # Clean up temp file
                try:
                    os.unlink(output_path)
                except:
                    pass
                    
        except Exception as e:
            logger.error(f"Native TTS error: {e}")
            raise
    
    @traced_tts
    async def run_tts(self, text: str) -> AsyncGenerator[Frame, None]:
        """Generate speech using native voices."""
        logger.debug(f"Native TTS: Processing '{text[:50]}...'")
        
        try:
            await self.start_ttfb_metrics()
            await self.start_tts_usage_metrics(text)
            
            yield TTSStartedFrame()
            
            # Generate audio in thread pool
            loop = asyncio.get_event_loop()
            audio_bytes = await loop.run_in_executor(
                self._executor, self._generate_audio_sync, text
            )
            
            await self.stop_ttfb_metrics()
            
            # Stream audio
            CHUNK_SIZE = self.chunk_size
            for i in range(0, len(audio_bytes), CHUNK_SIZE):
                chunk = audio_bytes[i : i + CHUNK_SIZE]
                if len(chunk) > 0:
                    yield TTSAudioRawFrame(chunk, self.sample_rate, 1)
                    await asyncio.sleep(0.001)
                    
        except Exception as e:
            logger.error(f"Native TTS run_tts error: {e}")
            yield ErrorFrame(error=str(e))
        finally:
            await self.stop_ttfb_metrics()
            yield TTSStoppedFrame()
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Cleanup."""
        self._executor.shutdown(wait=True)
        await super().__aexit__(exc_type, exc_val, exc_tb)