"""
Kokoro TTS service for Linux using ONNX runtime.
This is a Linux-compatible version using kokoro-onnx package.
"""

import asyncio
import concurrent.futures
import os
import re
from typing import AsyncGenerator, Optional

import numpy as np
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


def normalize_text_for_tts(text: str) -> str:
    """Normalize text for better TTS pronunciation.

    Converts numeric patterns and symbols that TTS might mispronounce.
    """
    # Fix c-base pronunciation - spell it out phonetically to avoid TTS issues
    # Handle various capitalizations and formats
    text = re.sub(r'\bc-base\b', 'sea base', text, flags=re.IGNORECASE)
    text = re.sub(r'\bcbase\b', 'sea base', text, flags=re.IGNORECASE)
    text = re.sub(r'\bc base\b', 'sea base', text, flags=re.IGNORECASE)

    def number_to_words(n: int) -> str:
        ones = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
        teens = ["ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen",
                 "sixteen", "seventeen", "eighteen", "nineteen"]
        tens = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]

        if n < 10:
            return ones[n]
        elif n < 20:
            return teens[n - 10]
        elif n < 100:
            tens_digit = n // 10
            ones_digit = n % 10
            if ones_digit == 0:
                return tens[tens_digit]
            else:
                return f"{tens[tens_digit]}-{ones[ones_digit]}"
        else:
            return " ".join(ones[int(d)] for d in str(n))

    def decimal_to_words(match) -> str:
        integer_part = match.group(1)
        decimal_part = match.group(2)
        is_negative = integer_part.startswith('-')
        if is_negative:
            integer_part = integer_part[1:]
        integer_words = number_to_words(int(integer_part))
        decimal_words = " ".join(number_to_words(int(d)) for d in decimal_part)
        result = f"{integer_words} point {decimal_words}"
        if is_negative:
            result = f"minus {result}"
        return result

    # Temperature patterns
    text = re.sub(r'(-?\d+)\.(\d+)\s*°C\b', lambda m: f"{decimal_to_words(m)} degrees Celsius", text)
    text = re.sub(r'(-?\d+)\.(\d+)\s*°F\b', lambda m: f"{decimal_to_words(m)} degrees Fahrenheit", text)
    text = re.sub(r'(-?\d+)\s*°C\b', lambda m: f"{'minus ' if m.group(1).startswith('-') else ''}{number_to_words(abs(int(m.group(1))))} degrees Celsius", text)
    text = re.sub(r'(-?\d+)\s*°F\b', lambda m: f"{'minus ' if m.group(1).startswith('-') else ''}{number_to_words(abs(int(m.group(1))))} degrees Fahrenheit", text)
    text = re.sub(r'(\d+)\.(\d+)%', lambda m: f"{decimal_to_words(m)} percent", text)
    text = re.sub(r'(\d+)\.(\d+)\s*km/h\b', lambda m: f"{decimal_to_words(m)} kilometers per hour", text)
    text = re.sub(r'(\d+)\s*km/h\b', lambda m: f"{number_to_words(int(m.group(1)))} kilometers per hour", text)
    text = re.sub(r'(\d+)\.(\d+)\s*mm\b', lambda m: f"{decimal_to_words(m)} millimeters", text)
    text = re.sub(r'(\d+)\s*mm\b', lambda m: f"{number_to_words(int(m.group(1)))} millimeters", text)
    text = re.sub(r'(?<![a-zA-Z0-9/])(\d+)\.(\d+)(?![a-zA-Z0-9/])', decimal_to_words, text)

    return text


# Default paths for Kokoro ONNX model files
DEFAULT_MODEL_DIR = "/app/server/kokoro_models"
DEFAULT_MODEL_PATH = os.path.join(DEFAULT_MODEL_DIR, "kokoro-v1.0.onnx")
DEFAULT_VOICES_PATH = os.path.join(DEFAULT_MODEL_DIR, "voices-v1.0.bin")


class KokoroTTSService(TTSService):
    """Kokoro TTS service using ONNX runtime for Linux compatibility."""

    def __init__(
        self,
        *,
        model: str = None,  # Path to ONNX model file (or HuggingFace model name for compatibility)
        voices: str = None,  # Path to voices.bin file
        voice: str = "af_heart",
        lang: str = "en-us",
        device: Optional[str] = None,
        sample_rate: int = 24000,
        max_workers: int = 1,
        **kwargs,
    ):
        super().__init__(sample_rate=sample_rate, **kwargs)

        # Handle model parameter - could be a file path or HuggingFace model name
        # If it looks like a HuggingFace model (contains "/") or doesn't exist as a path,
        # use the default ONNX model path
        if model is None or "/" in str(model) or not os.path.exists(str(model)):
            self._model_path = DEFAULT_MODEL_PATH
        else:
            self._model_path = model
        self._voices_path = voices or DEFAULT_VOICES_PATH
        self._voice = voice
        self._lang = lang
        self._device = device
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers)
        self._kokoro = None
        self._backend = None
        self._init_future = self._executor.submit(self._initialize_model)

        self._settings = {
            "model": self._model_path,
            "voice": voice,
            "lang": lang,
            "sample_rate": sample_rate,
        }

    def _initialize_model(self):
        """Initialize the Kokoro model using ONNX runtime."""
        try:
            logger.info(f"Loading Kokoro ONNX model from: {self._model_path}")

            # Check if model files exist
            if not os.path.exists(self._model_path):
                raise FileNotFoundError(f"Kokoro model not found: {self._model_path}")
            if not os.path.exists(self._voices_path):
                raise FileNotFoundError(f"Kokoro voices not found: {self._voices_path}")

            # Try kokoro-onnx
            try:
                from kokoro_onnx import Kokoro
                self._backend = "onnx"
                self._kokoro = Kokoro(self._model_path, self._voices_path)
                logger.info(f"Kokoro ONNX backend loaded successfully with voice: {self._voice}")
                return
            except ImportError as e:
                logger.warning(f"kokoro-onnx import failed: {e}")
            except Exception as e:
                logger.warning(f"Kokoro ONNX initialization failed: {e}")

            # Fallback to espeak
            self._backend = "espeak"
            self._kokoro = None
            logger.warning("Using espeak fallback for TTS (Kokoro ONNX not available)")

        except FileNotFoundError as e:
            logger.warning(f"Model files not found: {e}")
            self._backend = "espeak"
            self._kokoro = None
            logger.warning("Using espeak fallback for TTS")
        except Exception as e:
            logger.error(f"Failed to initialize Kokoro model: {e}")
            self._backend = "espeak"
            self._kokoro = None

    def can_generate_metrics(self) -> bool:
        return True

    def _generate_audio_sync(self, text: str) -> bytes:
        """Generate audio from text."""
        try:
            if self._init_future:
                self._init_future.result()
                self._init_future = None

            logger.debug(f"Generating audio with {self._backend} backend: {text[:50]}...")

            if self._backend == "onnx" and self._kokoro:
                # Kokoro ONNX - correct API usage
                samples, sample_rate = self._kokoro.create(
                    text,
                    voice=self._voice,
                    speed=1.0,
                    lang=self._lang
                )
                # samples is already a numpy array of floats
                audio_int16 = (samples * 32767).astype(np.int16)
                return audio_int16.tobytes()

            else:
                # Espeak fallback
                return self._generate_espeak(text)

        except Exception as e:
            logger.error(f"Error generating audio: {e}")
            return self._generate_espeak(text)

    def _generate_espeak(self, text: str) -> bytes:
        """Generate audio using espeak-ng as fallback."""
        import subprocess
        import tempfile

        try:
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
                output_path = f.name

            subprocess.run(
                ['espeak-ng', '-v', 'en-us', '-s', '150', '-w', output_path, text],
                capture_output=True,
                timeout=30
            )

            # Convert to target sample rate
            with tempfile.NamedTemporaryFile(suffix='.raw', delete=False) as f:
                raw_path = f.name

            subprocess.run([
                'ffmpeg', '-y', '-i', output_path,
                '-f', 's16le', '-acodec', 'pcm_s16le',
                '-ar', str(self.sample_rate), '-ac', '1',
                '-loglevel', 'quiet', raw_path
            ], timeout=30)

            with open(raw_path, 'rb') as f:
                audio_data = f.read()

            os.unlink(output_path)
            os.unlink(raw_path)
            return audio_data

        except Exception as e:
            logger.error(f"Espeak fallback failed: {e}")
            # Return silence
            return b'\x00\x00' * self.sample_rate

    @traced_tts
    async def run_tts(self, text: str) -> AsyncGenerator[Frame, None]:
        """Generate speech from text."""
        logger.debug(f"{self}: Generating TTS [{text}]")

        try:
            await self.start_ttfb_metrics()
            await self.start_tts_usage_metrics(text)

            yield TTSStartedFrame()

            normalized_text = normalize_text_for_tts(text)
            if normalized_text != text:
                logger.debug(f"Text normalized: '{text}' → '{normalized_text}'")

            loop = asyncio.get_event_loop()
            audio_bytes = await loop.run_in_executor(
                self._executor, self._generate_audio_sync, normalized_text
            )

            CHUNK_SIZE = self.chunk_size
            await self.stop_ttfb_metrics()

            for i in range(0, len(audio_bytes), CHUNK_SIZE):
                chunk = audio_bytes[i:i + CHUNK_SIZE]
                if len(chunk) > 0:
                    yield TTSAudioRawFrame(chunk, self.sample_rate, 1)
                    await asyncio.sleep(0.001)

        except Exception as e:
            logger.error(f"Error in run_tts: {e}")
            yield ErrorFrame(error=str(e))
        finally:
            logger.debug(f"{self}: Finished TTS [{text}]")
            await self.stop_ttfb_metrics()
            yield TTSStoppedFrame()

    async def __aenter__(self):
        await super().__aenter__()
        if self._kokoro is None and self._init_future:
            await asyncio.get_event_loop().run_in_executor(None, self._init_future.result)
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        self._executor.shutdown(wait=True)
        await super().__aexit__(exc_type, exc_val, exc_tb)
