"""
PyTorch-based Whisper STT service for AMD ROCm GPU support.
Uses openai-whisper which runs on PyTorch (supports ROCm via HIP).
"""

import asyncio
import numpy as np
from typing import Optional
from loguru import logger

from pipecat.frames.frames import (
    Frame,
    AudioRawFrame,
    TranscriptionFrame,
    ErrorFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameProcessor, FrameDirection

# Known Whisper hallucinations to filter out
HALLUCINATION_PATTERNS = [
    "mbc", "뉴스", "김수근", "입니다",  # Korean news hallucination
    "thank you for watching",
    "thanks for watching",
    "please subscribe",
    "like and subscribe",
    "see you next time",
    "bye bye",
    "subtitles by",
    "translated by",
    "captioned by",
    "amara.org",
]


class PyTorchWhisperSTTService(FrameProcessor):
    """
    Whisper STT service using PyTorch backend.
    Supports AMD ROCm GPUs via PyTorch's HIP support.
    """

    def __init__(
        self,
        *,
        model: str = "base",
        language: Optional[str] = "en",  # Default to English to reduce hallucinations
        task: str = "transcribe",
        device: Optional[str] = None,
        sample_rate: int = 16000,
        no_speech_threshold: float = 0.6,  # Filter out low-confidence transcriptions
        min_audio_energy: float = 0.01,  # Minimum RMS energy to consider as speech
        **kwargs,
    ):
        super().__init__(**kwargs)

        self._model_name = model
        self._language = language
        self._task = task
        self._sample_rate = sample_rate
        self._model = None
        self._device = device
        self._no_speech_threshold = no_speech_threshold
        self._min_audio_energy = min_audio_energy

        # Audio buffer for accumulating samples
        self._audio_buffer = []
        self._is_speaking = False
        self._min_audio_length = 0.5  # Minimum seconds before transcription

        # Initialize model
        self._initialize_model()

    def _initialize_model(self):
        """Initialize the Whisper model."""
        try:
            import torch
            import whisper

            # Determine device
            if self._device is None:
                if torch.cuda.is_available():
                    self._device = "cuda"
                    gpu_name = torch.cuda.get_device_name(0)
                    logger.info(f"🎮 Using GPU for Whisper: {gpu_name}")
                else:
                    self._device = "cpu"
                    logger.info("💻 Using CPU for Whisper")

            logger.info(f"Loading Whisper model '{self._model_name}' on {self._device}...")
            self._model = whisper.load_model(self._model_name, device=self._device)
            logger.info(f"✅ Whisper model loaded successfully on {self._device}")

        except Exception as e:
            logger.error(f"Failed to initialize Whisper model: {e}")
            raise

    def _audio_buffer_duration(self) -> float:
        """Calculate current buffer duration in seconds."""
        if not self._audio_buffer:
            return 0.0
        total_samples = sum(len(chunk) for chunk in self._audio_buffer)
        return total_samples / self._sample_rate

    def _get_audio_array(self) -> np.ndarray:
        """Convert buffer to numpy array and clear buffer."""
        if not self._audio_buffer:
            return np.array([], dtype=np.float32)

        # Concatenate all chunks
        audio_data = b''.join(self._audio_buffer)
        self._audio_buffer.clear()

        # Convert to numpy array (assuming 16-bit PCM)
        audio_int16 = np.frombuffer(audio_data, dtype=np.int16)
        audio_float32 = audio_int16.astype(np.float32) / 32768.0

        return audio_float32

    def _calculate_audio_energy(self, audio: np.ndarray) -> float:
        """Calculate RMS energy of audio to detect silence."""
        if len(audio) == 0:
            return 0.0
        return float(np.sqrt(np.mean(audio ** 2)))

    def _is_hallucination(self, text: str) -> bool:
        """Check if transcription is a known hallucination pattern."""
        text_lower = text.lower().strip()

        # Filter very short transcriptions
        if len(text_lower) <= 2:
            return True

        # Filter single punctuation or repeated punctuation
        if text_lower in [".", "..", "...", ",", "!", "?", "-"]:
            return True

        # Filter known hallucination patterns
        for pattern in HALLUCINATION_PATTERNS:
            if pattern in text_lower:
                return True

        return False

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process incoming frames."""
        await super().process_frame(frame, direction)

        if isinstance(frame, UserStartedSpeakingFrame):
            # User started speaking - clear buffer and start collecting
            self._audio_buffer.clear()
            self._is_speaking = True
            await self.push_frame(frame, direction)

        elif isinstance(frame, UserStoppedSpeakingFrame):
            # User stopped speaking - transcribe what we have
            self._is_speaking = False
            if self._audio_buffer_duration() >= self._min_audio_length:
                await self._transcribe()
            else:
                self._audio_buffer.clear()
            await self.push_frame(frame, direction)

        elif isinstance(frame, AudioRawFrame):
            # Accumulate audio while user is speaking
            if self._is_speaking:
                self._audio_buffer.append(frame.audio)
            # Always pass audio through
            await self.push_frame(frame, direction)

        else:
            # Pass through all other frames
            await self.push_frame(frame, direction)

    async def _transcribe(self):
        """Transcribe accumulated audio."""
        if not self._model:
            await self.push_frame(ErrorFrame(error="Whisper model not loaded"))
            return

        audio = self._get_audio_array()
        if len(audio) == 0:
            return

        # Check audio energy - skip if too quiet (likely silence)
        energy = self._calculate_audio_energy(audio)
        if energy < self._min_audio_energy:
            logger.debug(f"🔇 Skipping transcription - audio too quiet (energy: {energy:.4f})")
            return

        try:
            # Run transcription in executor to avoid blocking
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                None,
                self._transcribe_sync,
                audio
            )

            if result:
                text = result.get("text", "").strip()
                no_speech_prob = result.get("no_speech_prob", 0.0)

                # Filter based on no_speech probability
                if no_speech_prob > self._no_speech_threshold:
                    logger.debug(f"🔇 Skipping - high no_speech_prob: {no_speech_prob:.2f}")
                    return

                # Filter hallucinations
                if self._is_hallucination(text):
                    logger.debug(f"🔇 Skipping hallucination: '{text}'")
                    return

                if text:
                    logger.info(f"🎤 Transcribed: {text}")
                    await self.push_frame(
                        TranscriptionFrame(text=text, user_id="user", timestamp="")
                    )

        except Exception as e:
            logger.error(f"Transcription error: {e}")
            await self.push_frame(ErrorFrame(error=str(e)))

    def _transcribe_sync(self, audio: np.ndarray) -> dict:
        """Synchronous transcription (runs in executor)."""
        import whisper

        try:
            # Use transcribe() instead of decode() to get no_speech_prob
            result = self._model.transcribe(
                audio,
                language=self._language,
                task=self._task,
                fp16=(self._device == "cuda"),
                verbose=False,
            )

            # Get no_speech_prob from segments if available
            no_speech_prob = 0.0
            if result.get("segments"):
                # Average no_speech_prob across segments
                probs = [s.get("no_speech_prob", 0.0) for s in result["segments"]]
                if probs:
                    no_speech_prob = sum(probs) / len(probs)

            return {
                "text": result.get("text", ""),
                "no_speech_prob": no_speech_prob
            }

        except Exception as e:
            logger.error(f"Whisper transcribe error: {e}")
            return {"text": "", "no_speech_prob": 1.0}
