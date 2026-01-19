#
# Kokoro TTS service for Pipecat using MLX Audio
#

import asyncio
import concurrent.futures
import re
from typing import AsyncGenerator, Optional

import numpy as np
from loguru import logger

import mlx.core as mx
from mlx_audio.tts.utils import load_model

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

    Converts numeric patterns and symbols that TTS might mispronounce:
    - Decimal numbers: "5.2" → "five point two"
    - Temperatures: "5.2°C" → "five point two degrees Celsius"
    - Temperatures: "5.2°F" → "five point two degrees Fahrenheit"
    - Percentages: "85.5%" → "eighty-five point five percent"
    - Other numeric patterns as needed

    Args:
        text: The original text

    Returns:
        Normalized text suitable for TTS
    """

    # Number to word conversion for single digits and teens
    def number_to_words(n: int) -> str:
        """Convert a number 0-99 to words."""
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
            # For numbers >= 100, just say the digits
            return " ".join(ones[int(d)] for d in str(n))

    def decimal_to_words(match) -> str:
        """Convert a decimal number to words."""
        integer_part = match.group(1)
        decimal_part = match.group(2)

        # Handle negative numbers
        is_negative = integer_part.startswith('-')
        if is_negative:
            integer_part = integer_part[1:]

        # Convert integer part
        integer_num = int(integer_part)
        integer_words = number_to_words(integer_num)

        # Convert decimal part (say each digit)
        decimal_words = " ".join(number_to_words(int(d)) for d in decimal_part)

        result = f"{integer_words} point {decimal_words}"
        if is_negative:
            result = f"minus {result}"

        return result

    # Temperature patterns with decimals: "5.2°C" or "5.2 °C" or "-5.2°C"
    text = re.sub(
        r'(-?\d+)\.(\d+)\s*°C\b',
        lambda m: f"{decimal_to_words(m)} degrees Celsius",
        text
    )

    text = re.sub(
        r'(-?\d+)\.(\d+)\s*°F\b',
        lambda m: f"{decimal_to_words(m)} degrees Fahrenheit",
        text
    )

    # Integer temperatures: "15°C" (process after decimal temps to avoid conflicts)
    text = re.sub(
        r'(-?\d+)\s*°C\b',
        lambda m: f"{'minus ' if m.group(1).startswith('-') else ''}{number_to_words(abs(int(m.group(1))))} degrees Celsius",
        text
    )

    text = re.sub(
        r'(-?\d+)\s*°F\b',
        lambda m: f"{'minus ' if m.group(1).startswith('-') else ''}{number_to_words(abs(int(m.group(1))))} degrees Fahrenheit",
        text
    )

    # Percentages: "85.5%" → "eighty-five point five percent"
    text = re.sub(
        r'(\d+)\.(\d+)%',
        lambda m: f"{decimal_to_words(m)} percent",
        text
    )

    # Wind speed with decimals: "15.5 km/h" → "fifteen point five kilometers per hour"
    # Process BEFORE general decimals to avoid conflicts
    text = re.sub(
        r'(\d+)\.(\d+)\s*km/h\b',
        lambda m: f"{decimal_to_words(m)} kilometers per hour",
        text
    )

    # Wind speed integers: "15 km/h" → "fifteen kilometers per hour"
    text = re.sub(
        r'(\d+)\s*km/h\b',
        lambda m: f"{number_to_words(int(m.group(1)))} kilometers per hour",
        text
    )

    # Precipitation with decimals: "5.2mm" or "5.2 mm"
    # Process BEFORE general decimals to avoid conflicts
    text = re.sub(
        r'(\d+)\.(\d+)\s*mm\b',
        lambda m: f"{decimal_to_words(m)} millimeters",
        text
    )

    # Precipitation integers: "5mm" or "5 mm"
    text = re.sub(
        r'(\d+)\s*mm\b',
        lambda m: f"{number_to_words(int(m.group(1)))} millimeters",
        text
    )

    # Other decimal numbers (not followed by units we've already handled)
    # Only match decimals that aren't part of URLs or version numbers
    # Process LAST as a catch-all for remaining decimal numbers
    text = re.sub(
        r'(?<![a-zA-Z0-9/])(\d+)\.(\d+)(?![a-zA-Z0-9/])',
        decimal_to_words,
        text
    )

    return text


class KokoroTTSService(TTSService):
    """Kokoro TTS service implementation using MLX Audio.

    Provides text-to-speech synthesis using Kokoro models running locally
    on Apple Silicon through the mlx-audio library. Uses a separate thread
    for audio generation to avoid blocking the pipeline.
    """

    def __init__(
        self,
        *,
        model: str = "prince-canuma/Kokoro-82M",
        voice: str = "af_heart",
        device: Optional[str] = None,
        sample_rate: int = 24000,
        max_workers: int = 1,
        **kwargs,
    ):
        """Initialize the Kokoro TTS service.

        Args:
            model: The Kokoro model to use (default: "prince-canuma/Kokoro-82M").
            voice: The voice to use for synthesis (default: "af_heart").
            device: The device to run on (None for default MLX device).
            sample_rate: Output sample rate (default: 24000).
            max_workers: Number of threads for audio generation (default: 1).
            **kwargs: Additional arguments passed to the parent TTSService.
        """
        super().__init__(sample_rate=sample_rate, **kwargs)

        self._model_name = model
        self._voice = voice
        self._device = device
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers)

        # Initialize model in a separate thread to avoid blocking
        self._model = None
        self._init_future = self._executor.submit(self._initialize_model)

        self._settings = {
            "model": model,
            "voice": voice,
            "sample_rate": sample_rate,
        }

    def _initialize_model(self):
        """Initialize the Kokoro model. This runs in a separate thread."""
        try:
            logger.debug(f"Loading Kokoro model: {self._model_name}")
            self._model = load_model(self._model_name)
            logger.debug("Kokoro model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to initialize Kokoro model: {e}")
            raise

    def can_generate_metrics(self) -> bool:
        return True

    def _generate_audio_sync(self, text: str) -> bytes:
        """Synchronously generate audio from text. This runs in a separate thread."""
        try:
            if self._init_future:
                self._init_future.result()  # Wait for initialization
                self._init_future = None

            logger.debug(f"Generating audio for: {text}")

            # Enhanced crash protection for MLX operations
            import signal
            import threading

            def timeout_handler(signum, frame):
                raise TimeoutError("MLX audio generation timed out")

            # Set up timeout protection (10 seconds max)
            if threading.current_thread() is threading.main_thread():
                old_handler = signal.signal(signal.SIGALRM, timeout_handler)
                signal.alarm(10)

            audio_segments = []
            try:
                # Clear MLX cache and set safer memory limits
                try:
                    mx.clear_cache()
                except Exception as cache_err:
                    logger.warning(f"MLX cache clear failed (non-fatal): {cache_err}")

                # Limit text length to prevent memory issues
                max_text_length = 500
                if len(text) > max_text_length:
                    text = text[:max_text_length] + "..."
                    logger.warning(f"Text truncated to {max_text_length} characters for stability")

                generation_count = 0
                try:
                    for result in self._model.generate(
                        text=text,
                        voice=self._voice,
                        speed=1.0,
                    ):
                        audio_segments.append(result.audio)
                        generation_count += 1

                        # Prevent infinite generation loops
                        if generation_count > 10:
                            logger.warning("Generation count exceeded safety limit")
                            break
                except RuntimeError as metal_err:
                    # Catch Metal GPU crashes specifically
                    if "Metal" in str(metal_err) or "MTL" in str(metal_err):
                        logger.error(f"Metal GPU error during generation: {metal_err}")
                        raise RuntimeError("Metal GPU error - consider using CPU-only mode") from metal_err
                    raise

            except Exception as mlx_error:
                logger.warning(f"MLX generation error (retrying once): {mlx_error}")
                # Clear cache and retry once with even more conservative settings
                mx.clear_cache()

                # Shorter text for retry
                retry_text = text[:200] if len(text) > 200 else text

                for result in self._model.generate(
                    text=retry_text,
                    voice=self._voice,
                    speed=0.8,  # Slower speed for stability
                ):
                    audio_segments.append(result.audio)
                    break  # Only take first result on retry

            finally:
                # Cancel timeout if we set it
                if threading.current_thread() is threading.main_thread():
                    signal.alarm(0)
                    signal.signal(signal.SIGALRM, old_handler)

            if len(audio_segments) == 0:
                raise ValueError("No audio generated")
            elif len(audio_segments) == 1:
                audio_array = audio_segments[0]
            else:
                audio_array = mx.concatenate(audio_segments, axis=0)

            # Convert MLX array to NumPy array with error handling
            try:
                audio_np = np.array(audio_array, copy=False)
            except Exception as convert_error:
                logger.warning(f"MLX to NumPy conversion failed, using copy=True: {convert_error}")
                # Force copy to avoid memory mapping issues
                audio_np = np.array(audio_array, copy=True)

            # Convert to raw PCM bytes (16-bit signed integer)
            # MLX audio returns float32 normalized audio
            audio_int16 = (audio_np * 32767).astype(np.int16)
            audio_bytes = audio_int16.tobytes()

            # Clear cache after successful generation
            mx.clear_cache()
            
            return audio_bytes

        except Exception as e:
            logger.error(f"Error generating audio: {e}")
            # Clear cache on error to prevent state corruption
            try:
                mx.clear_cache()
            except:
                pass
            raise

    @traced_tts
    async def run_tts(self, text: str) -> AsyncGenerator[Frame, None]:
        """Generate speech from text using Kokoro.

        Args:
            text: The text to convert to speech.

        Yields:
            Frame: Audio frames containing the synthesized speech and status frames.
        """
        logger.debug(f"{self}: Generating TTS [{text}]")

        try:
            await self.start_ttfb_metrics()
            await self.start_tts_usage_metrics(text)

            yield TTSStartedFrame()

            # Normalize text for better TTS pronunciation
            # This converts decimals, temperatures, etc. to speech-friendly format
            normalized_text = normalize_text_for_tts(text)
            if normalized_text != text:
                logger.debug(f"Text normalized for TTS: '{text}' → '{normalized_text}'")

            # Run audio generation in executor (separate thread) to avoid blocking
            loop = asyncio.get_event_loop()
            audio_bytes = await loop.run_in_executor(
                self._executor, self._generate_audio_sync, normalized_text
            )

            # Chunk the audio data for streaming
            CHUNK_SIZE = self.chunk_size

            await self.stop_ttfb_metrics()

            # Stream the audio in chunks
            for i in range(0, len(audio_bytes), CHUNK_SIZE):
                chunk = audio_bytes[i : i + CHUNK_SIZE]
                if len(chunk) > 0:
                    yield TTSAudioRawFrame(chunk, self.sample_rate, 1)
                    # Small delay to prevent overwhelming the pipeline
                    await asyncio.sleep(0.001)

        except Exception as e:
            logger.error(f"Error in run_tts: {e}")
            yield ErrorFrame(error=str(e))
        finally:
            logger.debug(f"{self}: Finished TTS [{text}]")
            await self.stop_ttfb_metrics()
            yield TTSStoppedFrame()

    async def __aenter__(self):
        """Async context manager entry."""
        await super().__aenter__()
        # Ensure model is initialized
        if self._model is None and self._init_future:
            await asyncio.get_event_loop().run_in_executor(None, self._init_future.result)
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        self._executor.shutdown(wait=True)
        await super().__aexit__(exc_type, exc_val, exc_tb)
