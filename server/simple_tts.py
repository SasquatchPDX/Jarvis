"""
Simple TTS service fallback for when Kokoro TTS has dependency issues.
This uses system TTS or a simple alternative.
"""

import asyncio
import subprocess
import tempfile
import os
from typing import AsyncGenerator

from loguru import logger
from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.services.tts_service import TTSService


class SimpleTTSService(TTSService):
    """Simple TTS service using macOS built-in 'say' command as fallback."""

    def __init__(
        self,
        *,
        voice: str = "Samantha",  # Female voice for the space station AI
        rate: int = 200,  # Speaking rate (words per minute)
        sample_rate: int = 24000,
        add_reverb: bool = True,  # Add reverb for synthesizer effect
        reverb_style: str = "space_station",  # Options: "space_station", "subtle", "heavy"
        **kwargs,
    ):
        super().__init__(sample_rate=sample_rate, **kwargs)
        self._voice = voice
        self._rate = rate
        self._add_reverb = add_reverb
        self._reverb_style = reverb_style
        
        logger.info(f"Initialized SimpleTTSService with voice: {voice}, rate: {rate}, reverb: {add_reverb} ({reverb_style})")

    def can_generate_metrics(self) -> bool:
        return True

    async def run_tts(self, text: str) -> AsyncGenerator[Frame, None]:
        """Generate speech from text using macOS 'say' command."""
        logger.debug(f"{self}: Generating TTS [{text}]")

        try:
            await self.start_ttfb_metrics()
            await self.start_tts_usage_metrics(text)

            yield TTSStartedFrame()

            # Create temporary file for audio output
            with tempfile.NamedTemporaryFile(suffix=".aiff", delete=False) as temp_file:
                temp_path = temp_file.name

            try:
                # Use macOS 'say' command to generate speech as AIFF
                cmd = [
                    "say",
                    "-v", self._voice,
                    "-r", str(self._rate),
                    "-o", temp_path,
                    "--file-format=AIFF",
                    text
                ]
                
                logger.debug(f"Running TTS command: {' '.join(cmd)}")
                
                # Run the command
                process = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE
                )
                
                stdout, stderr = await process.communicate()
                
                if process.returncode != 0:
                    error_msg = stderr.decode() if stderr else "Unknown error"
                    raise RuntimeError(f"TTS command failed: {error_msg}")

                await self.stop_ttfb_metrics()

                # Read the generated audio file and convert to raw PCM
                audio_data = await self._convert_audio_to_raw_pcm(temp_path)
                
                if len(audio_data) == 0:
                    logger.warning("Generated audio data is empty, creating silence")
                    # Generate 1 second of silence as fallback
                    silence_samples = self.sample_rate * 1  # 1 second
                    audio_data = b'\x00\x00' * silence_samples
                
                # Stream the audio in chunks
                CHUNK_SIZE = self.chunk_size if self.chunk_size > 0 else 8192  # Default chunk size
                logger.debug(f"Streaming {len(audio_data)} bytes of audio data in chunks of {CHUNK_SIZE}")
                
                for i in range(0, len(audio_data), CHUNK_SIZE):
                    chunk = audio_data[i : i + CHUNK_SIZE]
                    if len(chunk) > 0:
                        yield TTSAudioRawFrame(chunk, self.sample_rate, 1)
                        # Small delay to prevent overwhelming the pipeline
                        await asyncio.sleep(0.001)

            finally:
                # Clean up temporary file
                try:
                    os.unlink(temp_path)
                except:
                    pass

        except Exception as e:
            logger.error(f"Error in run_tts: {e}")
            yield ErrorFrame(error=str(e))
        finally:
            logger.debug(f"{self}: Finished TTS [{text}]")
            await self.stop_ttfb_metrics()
            yield TTSStoppedFrame()

    def _get_reverb_filter(self) -> str:
        """Get the ffmpeg filter string for the selected reverb style."""
        reverb_presets = {
            "subtle": "aecho=0.8:0.88:60:0.2",  # Light echo
            "space_station": "aecho=0.8:0.9:1000:0.3,highpass=f=300,lowpass=f=8000",  # AI/synthetic feel
            "heavy": "aecho=0.6:0.7:1000:0.4,aecho=0.5:0.6:1800:0.2,highpass=f=200"  # Deep space reverb
        }
        return reverb_presets.get(self._reverb_style, reverb_presets["space_station"])

    async def _convert_audio_to_raw_pcm(self, audio_path: str) -> bytes:
        """Convert audio file to raw PCM data suitable for streaming."""
        try:
            # Build ffmpeg command with optional reverb effect
            cmd = [
                "ffmpeg",
                "-i", audio_path,
                "-f", "s16le",  # 16-bit signed little endian
                "-acodec", "pcm_s16le",
                "-ar", str(self.sample_rate),  # Sample rate
                "-ac", "1",  # Mono
                "-loglevel", "quiet",  # Suppress ffmpeg output
            ]
            
            # Add reverb effect if requested
            if self._add_reverb:
                reverb_filters = self._get_reverb_filter()
                cmd.extend(["-af", reverb_filters])
            
            cmd.append("-")  # Output to stdout
            
            process = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            
            stdout, stderr = await process.communicate()
            
            if process.returncode != 0:
                error_msg = stderr.decode() if stderr else "Unknown error"
                logger.warning(f"ffmpeg conversion failed: {error_msg}, trying basic audio reading")
                return await self._read_audio_basic(audio_path)
            
            return stdout
            
        except FileNotFoundError:
            # ffmpeg not available, try reading audio file directly (basic implementation)
            logger.warning("ffmpeg not found, using basic audio parsing")
            return await self._read_audio_basic(audio_path)

    async def _read_audio_basic(self, audio_path: str) -> bytes:
        """Basic audio file reading (simplified approach)."""
        try:
            with open(audio_path, 'rb') as f:
                data = f.read()
                # For AIFF files, try to find the SSND chunk and skip headers
                if data.startswith(b'FORM') and b'AIFF' in data[:12]:
                    # Look for SSND chunk (where audio data is stored in AIFF)
                    ssnd_pos = data.find(b'SSND')
                    if ssnd_pos > 0:
                        # Skip SSND chunk header (8 bytes) and offset/blocksize fields (8 bytes)
                        audio_start = ssnd_pos + 16
                        return data[audio_start:]
                
                # If can't parse, return the whole file (less the first part which is likely header)
                # This is a very basic fallback
                return data[1024:] if len(data) > 1024 else data
                
        except Exception as e:
            logger.error(f"Failed to read audio file: {e}")
            # Return silence as fallback
            silence_duration = 1.0  # 1 second
            samples = int(self.sample_rate * silence_duration)
            return b'\x00\x00' * samples  # 16-bit silence