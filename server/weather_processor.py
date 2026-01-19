"""
Weather Processor for Pipecat Pipeline
Integrates with MCP weather server to provide weather forecasts in conversations.
"""

import asyncio
import re
from typing import Optional
from loguru import logger

from pipecat.frames.frames import (
    TranscriptionFrame,
    StartFrame,
)
from pipecat.processors.frame_processor import FrameProcessor

# Import the weather function from MCP server
try:
    import sys
    import os
    # Add current directory to path if needed
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from mcp_weather_server import get_forecast
    WEATHER_AVAILABLE = True
    logger.info("✅ Weather MCP server imported successfully")
except Exception as e:
    logger.warning(f"⚠️ Weather MCP server not available: {e}")
    WEATHER_AVAILABLE = False
    async def get_forecast(city: str, date_str: str):
        return None


class WeatherEnricher(FrameProcessor):
    """
    Detects weather-related queries and enriches the context with weather data.

    Place in pipeline BEFORE context_aggregator.user() and AFTER RAG processor.

    Usage:
        weather_enricher = WeatherEnricher(context=openai_llm_context)
    """

    def __init__(
        self,
        context=None,
        default_city: str = "Berlin",
        enable_weather: bool = True,
        timeout_sec: float = 5.0
    ):
        super().__init__()
        self.context = context
        self.default_city = default_city
        self.enable_weather = enable_weather and WEATHER_AVAILABLE
        self.timeout_sec = timeout_sec
        self._started = False

        # Weather query patterns
        self.weather_patterns = [
            r'\bweather\b',
            r'\bforecast\b',
            r'\btemperature\b',
            r'\brain\b.*\b(today|tomorrow)\b',
            r'\b(sunny|cloudy|cold|hot|warm)\b.*\b(today|tomorrow)\b',
            r'\bhow.*\boutside\b',
            r'\bgoing to rain\b',
            r'\bwhat.*like outside\b',
        ]

        # Date extraction patterns
        self.date_patterns = {
            'today': r'\btoday\b',
            'tomorrow': r'\btomorrow\b',
            'yesterday': r'\byesterday\b',
        }

        logger.info(
            f"Initialized WeatherEnricher(city={default_city}, "
            f"enabled={self.enable_weather})"
        )

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)

        if not self._started:
            if isinstance(frame, StartFrame):
                self._started = True
                logger.debug("WeatherEnricher started")
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, TranscriptionFrame) and self.enable_weather:
            await self._enrich_weather(frame)

        await self.push_frame(frame, direction)

    def _is_weather_query(self, text: str) -> bool:
        """Check if the query is weather-related."""
        text_lower = text.lower()
        return any(re.search(pattern, text_lower) for pattern in self.weather_patterns)

    def _extract_date(self, text: str) -> str:
        """Extract date from query text, defaults to 'today'."""
        text_lower = text.lower()
        for date_str, pattern in self.date_patterns.items():
            if re.search(pattern, text_lower):
                return date_str
        return "today"  # Default to today

    def _extract_city(self, text: str) -> str:
        """Extract city from query text, defaults to Berlin."""
        # Simple city extraction - could be enhanced with NER
        # For now, check for common city names
        common_cities = [
            # German cities
            'berlin', 'hamburg', 'munich', 'münchen', 'cologne', 'köln',
            'frankfurt', 'stuttgart', 'düsseldorf', 'dortmund', 'essen',
            'leipzig', 'bremen', 'dresden',
            # International cities
            'london', 'paris', 'tokyo', 'new york', 'los angeles',
            'chicago', 'rome', 'madrid', 'moscow'
        ]

        text_lower = text.lower()
        for city in common_cities:
            if city in text_lower:
                # Handle German city name variations
                if city == 'münchen':
                    return 'Munich'
                elif city == 'köln':
                    return 'Cologne'
                return city.title()

        return self.default_city

    async def _enrich_weather(self, frame: TranscriptionFrame):
        """Enrich context with weather data if query is weather-related."""
        user_query = (frame.text or "").strip()

        if not user_query or len(user_query) < 5:
            return

        if not self._is_weather_query(user_query):
            return

        try:
            # Extract parameters
            city = self._extract_city(user_query)
            date_str = self._extract_date(user_query)

            logger.info(f"🌤️ Weather query detected: {user_query[:50]}...")
            logger.info(f"🌤️ Fetching weather for {city}, {date_str}")

            # Send immediate personality response
            if self.context:
                immediate_response = self._get_canned_response(city, date_str)
                if immediate_response:
                    logger.info(f"🗣️ Immediate response: {immediate_response}")

            # Fetch weather data with timeout
            weather_data = await asyncio.wait_for(
                get_forecast(city, date_str),
                timeout=self.timeout_sec
            )

            if weather_data:
                # Format weather info for LLM context
                weather_context = self._format_weather_context(weather_data)

                # Inject into LLM context as system message
                if self.context:
                    system_message = {
                        "role": "system",
                        "content": f"[Weather Data: {weather_context}]"
                    }
                    self.context.messages.append(system_message)
                    logger.info(f"✅ Weather context injected: {weather_context[:100]}...")
                else:
                    logger.warning("⚠️ No context available to inject weather data")
            else:
                logger.warning("⚠️ No weather data returned")

        except asyncio.TimeoutError:
            logger.warning(f"⏱️ Weather fetch timed out after {self.timeout_sec}s")
        except Exception as e:
            logger.error(f"❌ Weather enrichment failed: {e}")

    def _get_canned_response(self, city: str, date_str: str) -> Optional[str]:
        """Generate an immediate Cassandra-style response while fetching weather."""
        responses = [
            f"*sighs* Fine, let me check the weather for {city}...",
            f"Weather for {date_str}? Hold on, I'm not a meteorologist you know...",
            f"Checking {city}'s weather, because apparently I'm a weather station now...",
            f"Oh sure, let me just consult my crystal ball... or the weather API...",
        ]
        import random
        return random.choice(responses)

    def _format_weather_context(self, data: dict) -> str:
        """Format weather data for LLM context injection."""
        loc = data.get("location", {})
        forecast = data.get("forecast", {})
        date = data.get("date", "")

        city_name = loc.get("name", "Unknown")
        country = loc.get("country", "")

        summary = forecast.get("summary", "Unknown")
        temp_max = forecast.get("temp_max_c", "N/A")
        temp_min = forecast.get("temp_min_c", "N/A")
        precip = forecast.get("precip_mm", 0)
        wind = forecast.get("wind_max_kmh", "N/A")

        # Create concise weather summary
        weather_text = (
            f"{city_name}, {country} on {date}: "
            f"{summary}. "
            f"High {temp_max}°C, Low {temp_min}°C. "
        )

        if precip and float(precip) > 0:
            weather_text += f"Precipitation: {precip}mm. "

        if wind != "N/A":
            weather_text += f"Max wind: {wind} km/h."

        return weather_text


def create_weather_enricher(context, default_city: str = "Berlin") -> WeatherEnricher:
    """
    Factory function to create weather enricher.

    Args:
        context: OpenAILLMContext instance
        default_city: Default city for weather queries (default: "Berlin")

    Returns:
        WeatherEnricher instance
    """
    return WeatherEnricher(
        context=context,
        default_city=default_city,
        enable_weather=True
    )
