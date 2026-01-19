"""
Response Filter for c-base Cassandra Bot
Prevents internal instructions and system prompts from leaking into user-visible responses.
"""

import re
from loguru import logger


class ResponseFilter:
    """Filters bot responses to remove internal system instructions."""

    def __init__(self):
        # Patterns to identify and remove internal system content
        self.internal_patterns = [
            # Grounding policy references
            r'Grounding policy:.*?(?=\n\n|\.|$)',
            r'We need to obey the grounding policy.*?(?=\n\n|\.|$)',
            r'According to policy:.*?(?=\n\n|\.|$)',

            # DB Context references
            r'We see DB Context.*?(?=\n\n|\.|$)',
            r'The DB context.*?(?=\n\n|\.|$)',
            r'DB Context includes.*?(?=\n\n|\.|$)',
            r'The user is asking.*?(?=\n\n|\.|$)',
            r'The system must answer.*?(?=\n\n|\.|$)',

            # Internal reasoning markers
            r'We have DB context but.*?(?=\n\n|\.|$)',
            r'There\'s no explicit mention.*?(?=\n\n|\.|$)',
            r'The user presumably expecting.*?(?=\n\n|\.|$)',
            r'We mustn\'t hallucinate.*?(?=\n\n|\.|$)',
            r'Thus respond:.*?(?=\n\n|\.|$)',

            # System instruction prefixes
            r'^We see.*?(?=\n\n|\.|$)',
            r'^According to.*?(?=\n\n|\.|$)',
            r'^The policy.*?(?=\n\n|\.|$)',
            r'^If DB Context.*?(?=\n\n|\.|$)',

            # Cut-off markers that indicate incomplete responses
            r'We have DB context but it only includes.*$',
            r'According to policy.*$',
            r'Thus respond.*$',
        ]

        # Compile patterns for efficiency
        self.compiled_patterns = [re.compile(pattern, re.IGNORECASE | re.MULTILINE) for pattern in self.internal_patterns]

    def clean_response(self, response: str) -> str:
        """
        Clean a bot response by removing internal system instructions.

        Args:
            response: Raw bot response that may contain internal instructions

        Returns:
            Cleaned response with internal instructions removed
        """
        if not response or not response.strip():
            return response

        original_response = response
        cleaned = response.strip()

        # Strategy: Look for the first meaningful user-facing response before internal instructions kick in
        # Split at common internal instruction markers
        internal_markers = [
            'We need to obey', 'According to policy', 'We see DB Context',
            'The user is asking', 'We have DB context', 'Thus respond',
            'The system must answer', 'We mustn\'t hallucinate', 'grounding policy'
        ]

        # Find the first occurrence of any internal marker
        first_marker_pos = len(cleaned)
        for marker in internal_markers:
            pos = cleaned.find(marker)
            if pos != -1 and pos < first_marker_pos:
                first_marker_pos = pos

        # Extract the part before internal instructions
        if first_marker_pos < len(cleaned):
            cleaned = cleaned[:first_marker_pos].strip()
            logger.debug(f"Truncated response at internal marker at position {first_marker_pos}")

        # Clean up any incomplete sentences at the end
        if cleaned and not cleaned.endswith(('.', '!', '?')):
            # Find the last complete sentence
            sentences = re.split(r'[.!?]', cleaned)
            if len(sentences) > 1:
                # Keep all but the last incomplete sentence
                complete_sentences = sentences[:-1]
                cleaned = '.'.join(complete_sentences)
                if not cleaned.endswith('.'):
                    cleaned += '.'

        # If nothing meaningful remains, provide a clean fallback
        if not cleaned or len(cleaned.strip()) < 10:
            logger.warning(f"Response too short after filtering, using fallback. Original: {original_response[:100]}...")
            cleaned = "I don't have that information available right now."

        # Log if significant filtering occurred
        if len(cleaned) < len(original_response) * 0.7:
            logger.info(f"Response filtering applied: {len(original_response)} -> {len(cleaned)} chars")

        return cleaned

    def is_internal_content(self, text: str) -> bool:
        """
        Check if text contains internal system instructions.

        Args:
            text: Text to check

        Returns:
            True if text contains internal instructions
        """
        if not text:
            return False

        text_lower = text.lower()

        # Quick checks for common internal content
        internal_indicators = [
            'grounding policy',
            'db context',
            'we see db',
            'according to policy',
            'we need to obey',
            'the system must answer',
            'thus respond'
        ]

        return any(indicator in text_lower for indicator in internal_indicators)