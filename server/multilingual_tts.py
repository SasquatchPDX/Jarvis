"""
Multilingual TTS Service for c-base Space Station
Provides text-to-speech in multiple languages with voice consistency.
"""

import os
import tempfile
from pathlib import Path
from typing import Optional, Dict
from loguru import logger


class MultilingualTTSService:
    """
    Multilingual TTS service supporting German, French, Spanish, and English.
    Falls back to system TTS if MeloTTS is not available.
    """
    
    def __init__(self):
        self.supported_languages = {
            'en': {'name': 'English', 'voice': 'EN-US', 'system_voice': 'Samantha'},
            'de': {'name': 'German', 'voice': 'DE', 'system_voice': 'Anna'},
            'fr': {'name': 'French', 'voice': 'FR', 'system_voice': 'Flo (French (France))', 'kokoro_voice': 'ff_siwis'},
            'es': {'name': 'Spanish', 'voice': 'ES', 'system_voice': 'Flo (Spanish (Spain))'},
        }
        
        self.melotts_available = self._check_melotts_availability()
        self.kokoro_available = self._check_kokoro_availability()
        
        if self.kokoro_available:
            logger.info("KokoroTTS available - using for French synthesis")
        if self.melotts_available:
            logger.info("MeloTTS available - using high-quality multilingual synthesis")
        else:
            logger.info("MeloTTS not available - using system voices as fallback")
    
    def _check_melotts_availability(self) -> bool:
        """Check if MeloTTS is available."""
        try:
            import melo
            return True
        except ImportError:
            return False
    
    def _check_kokoro_availability(self) -> bool:
        """Check if KokoroTTS is available."""
        try:
            import mlx.core as mx
            from mlx_audio.tts.utils import load_model
            return True
        except ImportError:
            return False
    
    def _get_melotts_model(self, language: str):
        """Get MeloTTS model for the specified language."""
        try:
            from melo.api import TTS
            
            # MeloTTS language mapping
            melo_models = {
                'en': 'EN',
                'de': 'DE', 
                'fr': 'FR',
                'es': 'ES'
            }
            
            if language in melo_models:
                device = 'auto'  # Let MeloTTS choose
                model = TTS(language=melo_models[language], device=device)
                return model
            else:
                logger.warning(f"Language {language} not supported by MeloTTS")
                return None
                
        except Exception as e:
            logger.error(f"Failed to initialize MeloTTS for {language}: {e}")
            return None
    
    def _synthesize_with_melotts(self, text: str, language: str, output_path: str) -> bool:
        """Synthesize speech using MeloTTS."""
        try:
            model = self._get_melotts_model(language)
            if not model:
                return False
            
            # Get speaker for consistency (use first available speaker)
            speaker_ids = model.hps.data.spk2id
            speaker_id = list(speaker_ids.keys())[0] if speaker_ids else None
            
            if not speaker_id:
                logger.error(f"No speakers available for language {language}")
                return False
            
            # Generate speech
            model.tts_to_file(
                text=text,
                speaker_id=speaker_id,
                output_path=output_path,
                speed=1.0
            )
            
            logger.debug(f"Generated {language} speech with MeloTTS: {output_path}")
            return True
            
        except Exception as e:
            logger.error(f"MeloTTS synthesis failed for {language}: {e}")
            return False
    
    def _synthesize_with_kokoro(self, text: str, language: str, output_path: str) -> bool:
        """Synthesize speech using KokoroTTS."""
        try:
            import mlx.core as mx
            import numpy as np
            from mlx_audio.tts.utils import load_model
            
            voice_config = self.supported_languages.get(language)
            if not voice_config or 'kokoro_voice' not in voice_config:
                return False
            
            voice = voice_config['kokoro_voice']
            
            # Load the model
            model = load_model("prince-canuma/Kokoro-82M")
            
            # Generate audio
            audio_segments = []
            for result in model.generate(
                text=text,
                voice=voice,
                speed=1.0,
            ):
                audio_segments.append(result.audio)
            
            if len(audio_segments) == 0:
                return False
            elif len(audio_segments) == 1:
                audio_array = audio_segments[0]
            else:
                audio_array = mx.concatenate(audio_segments, axis=0)
            
            # Convert MLX array to NumPy array
            audio_np = np.array(audio_array, copy=False)
            
            # Convert to raw PCM and save as WAV
            import wave
            import struct
            
            # Normalize and convert to int16
            audio_int16 = (audio_np * 32767).astype(np.int16)
            
            # Write WAV file
            with wave.open(output_path, 'wb') as wav_file:
                wav_file.setnchannels(1)  # mono
                wav_file.setsampwidth(2)  # 16-bit
                wav_file.setframerate(24000)  # 24kHz
                wav_file.writeframes(audio_int16.tobytes())
            
            logger.debug(f"Generated {language} speech with KokoroTTS: {output_path}")
            return True
            
        except Exception as e:
            logger.error(f"KokoroTTS synthesis failed for {language}: {e}")
            return False
    
    def _synthesize_with_system(self, text: str, language: str, output_path: str) -> bool:
        """Synthesize speech using system TTS as fallback."""
        try:
            voice_config = self.supported_languages.get(language, self.supported_languages['en'])
            voice_name = voice_config['system_voice']
            
            # Use macOS say command with specified voice
            import subprocess
            
            cmd = ['say', '-v', voice_name, '-o', output_path, '--data-format=LEI16@24000', text]
            logger.info(f"Running system TTS command: {cmd}")
            
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            
            if result.returncode == 0:
                logger.info(f"Generated {language} speech with system voice {voice_name}: {output_path}")
                return True
            else:
                logger.error(f"System TTS failed with code {result.returncode}: {result.stderr}")
                logger.error(f"System TTS stdout: {result.stdout}")
                return False
                
        except Exception as e:
            logger.error(f"System TTS synthesis failed for {language}: {e}")
            return False
    
    def synthesize_speech(
        self, 
        text: str, 
        language: str = 'en', 
        output_path: Optional[str] = None
    ) -> Optional[str]:
        """
        Synthesize speech in the specified language.
        
        Args:
            text: Text to synthesize
            language: Language code ('en', 'de', 'fr', 'es')
            output_path: Optional output file path (creates temp file if not provided)
            
        Returns:
            Path to the generated audio file, or None if failed
        """
        try:
            # Validate language
            if language not in self.supported_languages:
                logger.warning(f"Language {language} not supported, using English")
                language = 'en'
            
            # Create output path if not provided
            if not output_path:
                temp_dir = tempfile.gettempdir()
                output_path = os.path.join(temp_dir, f"tts_output_{language}.wav")
            
            # Try best available TTS for each language
            success = False
            
            # For French, prefer KokoroTTS if available
            if language == 'fr' and self.kokoro_available:
                logger.info(f"Using KokoroTTS for French synthesis")
                success = self._synthesize_with_kokoro(text, language, output_path)
            
            # Fall back to MeloTTS if KokoroTTS failed or not available
            if not success and self.melotts_available:
                logger.info(f"Using MeloTTS for {language} synthesis")
                success = self._synthesize_with_melotts(text, language, output_path)
            
            # Final fallback to system TTS
            if not success:
                logger.info(f"Using system TTS for {language} synthesis")
                success = self._synthesize_with_system(text, language, output_path)
            
            if success and os.path.exists(output_path):
                logger.info(f"Successfully synthesized {language} speech: {output_path}")
                return output_path
            else:
                logger.error(f"Failed to synthesize {language} speech")
                return None
                
        except Exception as e:
            logger.error(f"Speech synthesis failed: {e}")
            return None
    
    def get_supported_languages(self) -> Dict[str, str]:
        """Get supported language codes and names."""
        return {code: info['name'] for code, info in self.supported_languages.items()}
    
    def is_language_supported(self, language: str) -> bool:
        """Check if a language is supported."""
        return language in self.supported_languages


# Pipecat integration
import asyncio
import concurrent.futures
from typing import AsyncGenerator
import numpy as np

from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.services.tts_service import TTSService
from pipecat.utils.tracing.service_decorators import traced_tts


class MultilingualTTSPipecatService(TTSService):
    """Pipecat-compatible wrapper for MultilingualTTSService."""
    
    def __init__(self, sample_rate: int = 24000, **kwargs):
        super().__init__(sample_rate=sample_rate, **kwargs)
        self._multilingual_tts = MultilingualTTSService()
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self._last_user_language = 'en'  # Track last detected user language
        
    def can_generate_metrics(self) -> bool:
        return True
    
    def _detect_language_from_text(self, text: str) -> str:
        """Extract language from text with language tags or use conversation context."""
        # Check for language tags from user input processing
        import re
        language_match = re.search(r'\[User Language: (\w+)\]', text)
        if language_match:
            # Update the remembered language from user input
            self._last_user_language = language_match.group(1)
            logger.info(f"Found language tag: {language_match.group(1)}, updated context")
            return language_match.group(1)
        
        # For bot responses without language tags, use the last user language
        logger.info(f"No language tag found, using conversation context: {self._last_user_language}")
        return self._last_user_language
    
    def _generate_audio_sync(self, text: str) -> bytes:
        """Synchronously generate audio from text."""
        try:
            # Detect language from text
            language = self._detect_language_from_text(text)
            logger.info(f"Detected language for TTS: {language}")
            
            # Clean text of language tags
            import re
            clean_text = re.sub(r'\[User Language: \w+\]\s*', '', text)
            clean_text = re.sub(r'User: ', '', clean_text).strip()
            logger.info(f"Clean text for TTS: {clean_text}")
            
            # Generate speech using multilingual service
            audio_path = self._multilingual_tts.synthesize_speech(clean_text, language)
            
            if not audio_path or not os.path.exists(audio_path):
                raise ValueError(f"Failed to generate audio for language {language}")
            
            # Read the audio file and convert to raw PCM
            import wave
            with wave.open(audio_path, 'rb') as wav_file:
                frames = wav_file.readframes(wav_file.getnframes())
                sample_width = wav_file.getsampwidth()
                framerate = wav_file.getframerate()
                
                # Convert to numpy array
                if sample_width == 2:  # 16-bit
                    audio_np = np.frombuffer(frames, dtype=np.int16)
                else:
                    raise ValueError(f"Unsupported sample width: {sample_width}")
                
                # Convert to bytes
                return audio_np.tobytes()
                
        except Exception as e:
            logger.error(f"Error generating multilingual audio: {e}")
            raise
    
    @traced_tts
    async def run_tts(self, text: str) -> AsyncGenerator[Frame, None]:
        """Generate speech from text using multilingual TTS."""
        logger.debug(f"{self}: Generating multilingual TTS [{text}]")
        
        try:
            await self.start_ttfb_metrics()
            await self.start_tts_usage_metrics(text)
            
            yield TTSStartedFrame()
            
            # Run audio generation in executor to avoid blocking
            loop = asyncio.get_event_loop()
            audio_bytes = await loop.run_in_executor(
                self._executor, self._generate_audio_sync, text
            )
            
            await self.stop_ttfb_metrics()
            
            # Stream the audio in chunks
            CHUNK_SIZE = self.chunk_size
            for i in range(0, len(audio_bytes), CHUNK_SIZE):
                chunk = audio_bytes[i : i + CHUNK_SIZE]
                if len(chunk) > 0:
                    yield TTSAudioRawFrame(chunk, self.sample_rate, 1)
                    await asyncio.sleep(0.001)
                    
        except Exception as e:
            logger.error(f"Error in multilingual run_tts: {e}")
            yield ErrorFrame(error=str(e))
        finally:
            logger.debug(f"{self}: Finished multilingual TTS [{text}]")
            await self.stop_ttfb_metrics()
            yield TTSStoppedFrame()
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        self._executor.shutdown(wait=True)
        await super().__aexit__(exc_type, exc_val, exc_tb)


# Global instance
_multilingual_tts = None

def get_multilingual_tts() -> MultilingualTTSService:
    """Get the global multilingual TTS service instance."""
    global _multilingual_tts
    if _multilingual_tts is None:
        _multilingual_tts = MultilingualTTSService()
    return _multilingual_tts