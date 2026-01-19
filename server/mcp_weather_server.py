# mcp_weather_server.py
# An MCP server that returns a daily weather forecast for a given city and date.
# Uses Open-Meteo Geocoding + Forecast APIs (no key needed).
# Tested with: mcp>=1.2, httpx>=0.27, python-dateutil>=2.9

from __future__ import annotations

import asyncio
from typing import Any, Dict, Optional

import httpx
from dateutil.parser import isoparse
from datetime import datetime, date
from mcp.server.fastmcp import FastMCP

APP_NAME = "weather-mcp"
USER_AGENT = f"{APP_NAME}/1.0 (+https://open-meteo.com)"
GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

mcp = FastMCP(APP_NAME)


async def _geocode_city(client: httpx.AsyncClient, city: str) -> Optional[Dict[str, Any]]:
    """Resolve city -> {name, country, latitude, longitude, timezone} via Open-Meteo geocoder."""
    resp = await client.get(
        GEOCODE_URL,
        params={"name": city, "count": 1, "language": "en", "format": "json"},
        timeout=15.0,
    )
    resp.raise_for_status()
    data = resp.json()
    results = data.get("results") or []
    return results[0] if results else None


async def _fetch_daily_forecast(
    client: httpx.AsyncClient,
    lat: float,
    lon: float,
    day: date,
    tz: Optional[str] = "auto",
) -> Dict[str, Any]:
    """Fetch daily forecast for a specific day (start=end=day) from Open-Meteo."""
    params = {
        "latitude": lat,
        "longitude": lon,
        "daily": ",".join(
            [
                "weathercode",
                "temperature_2m_max",
                "temperature_2m_min",
                "precipitation_sum",
                "windspeed_10m_max",
            ]
        ),
        "timezone": tz or "auto",
        "start_date": day.isoformat(),
        "end_date": day.isoformat(),
    }
    resp = await client.get(FORECAST_URL, params=params, timeout=15.0)
    resp.raise_for_status()
    return resp.json()


def _normalize_date(d: str) -> date:
    """
    Accepts:
      - 'YYYY-MM-DD'
      - natural-ish like 'today', 'tomorrow'
      - full ISO timestamps (we'll take the date part)
    """
    ds = d.strip().lower()
    today = date.today()
    if ds in ("today", "now"):
        return today
    if ds == "tomorrow":
        return today.fromordinal(today.toordinal() + 1)

    # Fallback: parse ISO-ish strings
    parsed = isoparse(d)
    return parsed.date()


def _decode_weathercode(code: int) -> str:
    # Short mapping for common WMO weather codes
    # (Open-Meteo uses WMO standard codes)
    mapping = {
        0: "Clear sky",
        1: "Mainly clear",
        2: "Partly cloudy",
        3: "Overcast",
        45: "Fog",
        48: "Depositing rime fog",
        51: "Drizzle: light",
        53: "Drizzle: moderate",
        55: "Drizzle: dense",
        61: "Rain: slight",
        63: "Rain: moderate",
        65: "Rain: heavy",
        71: "Snow fall: slight",
        73: "Snow fall: moderate",
        75: "Snow fall: heavy",
        80: "Rain showers: slight",
        81: "Rain showers: moderate",
        82: "Rain showers: violent",
        95: "Thunderstorm",
        96: "Thunderstorm w/ slight hail",
        99: "Thunderstorm w/ heavy hail",
    }
    return mapping.get(code, f"Code {code}")


@mcp.tool()
async def get_forecast(city: str, date_str: str) -> Dict[str, Any]:
    """
    Get the daily weather forecast for a specific city and date.

    Args:
        city: City name (e.g. "Berlin", "New York", "Kyoto").
        date_str: Target date. Accepts "YYYY-MM-DD", "today", "tomorrow", or ISO datetime.

    Returns:
        A JSON object with normalized location info and the day's forecast.
    """
    day = _normalize_date(date_str)

    async with httpx.AsyncClient(
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"}
    ) as client:
        loc = await _geocode_city(client, city)
        if not loc:
            raise ValueError(f"Could not geocode city '{city}'. Try a more specific name.")

        lat = loc["latitude"]
        lon = loc["longitude"]
        tz = loc.get("timezone") or "auto"

        forecast = await _fetch_daily_forecast(client, lat, lon, day, tz)

    # Extract the single-day row from daily arrays
    daily = forecast.get("daily") or {}
    dates = daily.get("time") or []
    if not dates:
        raise RuntimeError("No daily forecast returned by provider.")

    # Since we asked for start=end, the day we want should be index 0
    idx = 0
    out = {
        "location": {
            "query": city,
            "name": loc.get("name"),
            "country": loc.get("country"),
            "latitude": lat,
            "longitude": lon,
            "timezone": forecast.get("timezone") or tz,
        },
        "date": dates[idx],
        "forecast": {
            "summary": _decode_weathercode(int((daily.get("weathercode") or [None])[idx] or -1)),
            "weathercode": (daily.get("weathercode") or [None])[idx],
            "temp_max_c": (daily.get("temperature_2m_max") or [None])[idx],
            "temp_min_c": (daily.get("temperature_2m_min") or [None])[idx],
            "precip_mm": (daily.get("precipitation_sum") or [None])[idx],
            "wind_max_kmh": (daily.get("windspeed_10m_max") or [None])[idx],
            "provider": "open-meteo.com",
        },
        "raw_provider_payload": {
            "geocoding_source": "Open-Meteo Geocoding API",
            "forecast_source": "Open-Meteo Forecast API",
        },
    }
    return out


@mcp.resource("weather://{city}/{date_str}")
async def forecast_resource(
    city: str, date_str: str
) -> str:
    """
    Resource form of the forecast so clients can fetch it as a 'document'.

    Example resource URI:
      weather://Berlin/2025-10-20
      weather://Kyoto/tomorrow
    """
    data = await get_forecast(city, date_str)
    loc = data["location"]
    f = data["forecast"]
    lines = [
        f"# Forecast for {loc['name']}, {loc.get('country')}",
        f"Date: {data['date']} ({loc['timezone']})",
        "",
        f"Summary: {f['summary']} (code {f['weathercode']})",
        f"High / Low: {f['temp_max_c']}°C / {f['temp_min_c']}°C",
        f"Precipitation: {f['precip_mm']} mm",
        f"Max wind: {f['wind_max_kmh']} km/h",
        "",
        f"Source: {f['provider']}",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    # Run the MCP server over stdio (default). Your client (Claude Desktop, Cursor,
    # OpenAI Apps SDK, etc.) will spawn this script and speak MCP.
    asyncio.run(mcp.run_stdio())
