"""
Txt2SQL + iCal ingestion utilities for the c-base bot.

- Imports the c-base iCal feed into DuckDB (run once at server start).
- Provides a Txt2SQLEnricher FrameProcessor that:
    • detects calendar-ish questions,
    • generates DuckDB SQL with a local Ollama model,
    • executes safely against the calendar DB,
    • injects a compact "DB Context" system message (with SPEAK_THIS) for the LLM to use.

Requires:
  pip install duckdb requests icalendar pytz python-dateutil pandas loguru
"""

from __future__ import annotations

import os
import re
import json
import http.client
import urllib.parse
import random
from datetime import datetime, date, timedelta
from typing import Optional, Set, Tuple, List
from functools import lru_cache
import asyncio

import duckdb
import requests
import icalendar
import pytz
import pandas as pd
from dateutil.rrule import rrulestr
from dateutil.parser import parse
from loguru import logger

# Get current Berlin datetime (no caching to ensure always-fresh date)
def get_cached_berlin_datetime():
    """Get current Berlin timezone datetime without caching to ensure accuracy."""
    berlin_tz = pytz.timezone("Europe/Berlin")
    return datetime.now(berlin_tz).replace(tzinfo=None)

@lru_cache(maxsize=32)
def get_cached_date_calculations(base_date_str: str):
    """Cache common date calculations to avoid repeated processing."""
    base_date = datetime.strptime(base_date_str, '%Y-%m-%d').date()
    
    # Pre-calculate common date strings
    today_str = base_date.strftime('%Y-%m-%d')
    tomorrow_str = (base_date + timedelta(days=1)).strftime('%Y-%m-%d')
    
    # Calculate next Monday
    days_ahead = 0 - base_date.weekday()
    if days_ahead <= 0:
        days_ahead += 7
    next_monday_str = (base_date + timedelta(days=days_ahead)).strftime('%Y-%m-%d')
    
    # Week calculations
    current_week = base_date.isocalendar()[1]
    current_year = base_date.year
    next_week_date = base_date + timedelta(weeks=1)
    next_week_num = next_week_date.isocalendar()[1]
    next_week_year = next_week_date.year
    
    return {
        'today': today_str,
        'tomorrow': tomorrow_str,
        'next_monday': next_monday_str,
        'current_week': current_week,
        'current_year': current_year,
        'next_week_num': next_week_num,
        'next_week_year': next_week_year
    }

from pipecat.processors.frame_processor import FrameProcessor
from pipecat.frames.frames import TranscriptionFrame, TextFrame
from pipecat.processors.aggregators.openai_llm_context import OpenAILLMContext, OpenAILLMContextFrame

from typing import List, Set, Optional
import duckdb
import requests
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.frames.frames import TranscriptionFrame, TextFrame
from pipecat.processors.aggregators.openai_llm_context import OpenAILLMContext

# Defaults (can be overridden via env or in bot.py)
CALENDAR_DB_PATH = os.environ.get("CALENDAR_DB_PATH", "calendar.duckdb")
ICAL_URL = os.environ.get("ICAL_URL", "https://www.c-base.org/calendar/exported/c-base-events.ics")
# Default Ollama URL - use OLLAMA_BASE_URL env var or fallback to localhost
OLLAMA_CHAT_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1").replace("/v1", "")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "gpt-oss:20b")

# Pre-open database connection for faster queries
_db_connection = None

def reset_db_connection():
    """Reset the global database connection to force fresh data."""
    global _db_connection
    if _db_connection is not None:
        try:
            _db_connection.close()
        except:
            pass
    _db_connection = None

def get_db_connection():
    """Get a persistent database connection to reduce latency."""
    global _db_connection
    if _db_connection is None:
        try:
            _db_connection = duckdb.connect(CALENDAR_DB_PATH, read_only=True, config={"threads": "1"})
            logger.info("🗄️ Database connection pool initialized")
        except Exception as e:
            logger.error(f"Failed to initialize database connection: {e}")
    return _db_connection

# Grounding policy injected by bot.py so the LLM obeys DB results
DB_POLICY = (
    "Grounding policy: When a message labeled 'DB Context' is present, you must answer "
    "STRICTLY and ONLY using the facts in that DB Context. If it contains 'SPEAK_THIS:', "
    "repeat that text verbatim as your entire answer, preserving all line breaks and formatting exactly. "
    "Each line break represents a pause between separate events. If DB Context is missing or empty, "
    "say you don't have calendar data. Never invent events, dates, or people. "
    "IMPORTANT: When the user asks about events they are hosting (e.g., 'where I'm hosting'), "
    "use your conversation history to determine the user's name, then match it case-insensitively "
    "against the 'pate' (host) field in the DB Context results. The user's name may differ in "
    "capitalization from the database (e.g., 'Sasquatch' vs 'sasquatch'), so always compare case-insensitively."
)

# -----------------------
# iCal → DuckDB ingestion
# -----------------------

def download_ical(url: str) -> Optional[str]:
    try:
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        return resp.text
    except Exception as e:
        logger.warning(f"Could not download iCal: {e}")
        return None


def normalize_event_summary(summary: str) -> str:
    """Normalize event summary for deduplication by removing common variations."""
    if not summary:
        return ""

    # Convert to lowercase for normalization
    normalized = summary.lower()

    # Remove common punctuation variations
    normalized = re.sub(r'[_\-\s&]+', ' ', normalized)  # Replace underscores, hyphens, ampersands, spaces with single space
    normalized = re.sub(r'[^a-z0-9\s]', '', normalized)  # Remove other punctuation
    normalized = ' '.join(normalized.split())  # Normalize whitespace

    # Handle common event name variations
    event_mappings = {
        'berlin hack and tell': 'berlinhackntell',
        'berlinhacknandtell': 'berlinhackntell',
        'berlinhack tell': 'berlinhackntell',  # Added for ampersand case
        'hackandtell': 'berlinhackntell',
        'hack and tell': 'berlinhackntell',
        'nixos stammtisch': 'nixos stammtisch',
        'nixosstammtisch': 'nixos stammtisch',
    }

    for variant, canonical in event_mappings.items():
        if variant in normalized:
            normalized = normalized.replace(variant, canonical)
            break

    return normalized.strip()


def parse_ical_to_duckdb(ical_content: Optional[str], db_path: str = CALENDAR_DB_PATH) -> bool:
    if not ical_content:
        logger.warning("No iCal content; skipping calendar import.")
        return False

    conn = duckdb.connect(db_path)

    # Drop and recreate table to avoid stale data
    conn.execute("DROP TABLE IF EXISTS events")
    conn.execute(
        """
        CREATE TABLE events (
            uid STRING,
            summary STRING,
            dtstart TIMESTAMP,
            dtend TIMESTAMP,
            dtstamp TIMESTAMP,
            location STRING,
            description STRING,
            status STRING,
            sequence INTEGER,
            created TIMESTAMP,
            last_modified TIMESTAMP,
            pate STRING,
            normalized_summary STRING,
            UNIQUE(normalized_summary, dtstart, location)
        )
        """
    )

    try:
        cal = icalendar.Calendar.from_ical(ical_content)
    except Exception as e:
        logger.error(f"Error parsing iCal content: {e}")
        conn.close()
        return False

    event_count = 0
    recurrence_count = 0
    skipped_count = 0

    for event in cal.walk('VEVENT'):
        uid = str(event.get('UID', f"event_{event_count}"))
        summary = str(event.get('SUMMARY', ''))

        dtstart_raw = event.get('DTSTART')
        rrule_raw = event.get('RRULE')
        dtstart = dtstart_raw.dt if dtstart_raw else None

        dtend = event.get('DTEND').dt if event.get('DTEND') else dtstart
        dtstamp = event.get('DTSTAMP').dt if event.get('DTSTAMP') else None
        created = event.get('CREATED').dt if event.get('CREATED') else None
        last_modified = event.get('LAST-MODIFIED').dt if event.get('LAST-MODIFIED') else None

        # Convert to Berlin timezone (CEST/CET) for consistent storage as naive datetimes
        berlin_tz = pytz.timezone("Europe/Berlin")
        def to_berlin(x):
            if isinstance(x, datetime) and x.tzinfo:
                return x.astimezone(berlin_tz).replace(tzinfo=None)
            elif isinstance(x, datetime):
                # Assume naive datetimes are already in Berlin time
                return x
            return x

        dtstart = to_berlin(dtstart)
        dtend = to_berlin(dtend) 
        dtstamp = to_berlin(dtstamp)
        created = to_berlin(created)
        last_modified = to_berlin(last_modified)

        # Handle date-only events (treat as all-day in Berlin timezone, but store as naive)
        if isinstance(dtstart, date) and not isinstance(dtstart, datetime):
            dtstart = datetime.combine(dtstart, datetime.min.time())
        if isinstance(dtend, date) and not isinstance(dtend, datetime):
            dtend = datetime.combine(dtend, datetime.min.time()) + timedelta(days=1) - timedelta(seconds=1)

        # Skip non-recurring events before 2024, but process recurring ones
        if not rrule_raw and dtstart and dtstart.year < 2024:
            skipped_count += 1
            continue

        # Skip obviously historical events that shouldn't be recurring, regardless of RRULE
        is_historical_garbage = any(pattern in summary.lower() for pattern in [
            'tba_', 'c-atre', 'pkgsrccon', 'upgrade weekend', 'load e.v.', 'load mitglieder',
            'recursion2', 'online risiko', 'technik setup', '@tc', '31c3 logistik',
            'ymi summer', 'hackfest gnu', 'ethereum magicians', 'c-base hack weekend',
            'befaco-workshop', 'ableton live workshop', 'ableton live wochenkurs', 'die hauslehrer'
        ]) and dtstart and dtstart.year < 2024

        if is_historical_garbage:
            skipped_count += 1
            continue

        location = str(event.get('LOCATION', ''))
        description = str(event.get('DESCRIPTION', ''))
        status = str(event.get('STATUS', ''))
        sequence = int(event.get('SEQUENCE', 0))

        # Extract pate: name from description (store in lowercase for consistent searching)
        pate_match = re.search(r'pate:\s*([\w\s,]+)', description, re.IGNORECASE)
        pate = pate_match.group(1).strip().lower() if pate_match else ''

        # Calculate normalized summary for deduplication
        normalized_summary = normalize_event_summary(summary)

        # Insert base event only if it's from 2024 or later (skip old bases for recurring events)
        if dtstart and dtstart.year >= 2024:
            try:
                conn.execute(
                    """
                    INSERT INTO events (
                        uid, summary, dtstart, dtend, dtstamp, location,
                        description, status, sequence, created, last_modified, pate, normalized_summary
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        uid, summary, dtstart, dtend, dtstamp, location,
                        description, status, sequence, created, last_modified, pate, normalized_summary,
                    ),
                )
                event_count += 1  # Increment only if base is inserted
            except duckdb.ConstraintException:
                pass

        # Handle recurring events (RRULE) - always process if present, even for old originals
        if rrule_raw and dtstart:
            try:
                rrule_str = rrule_raw.to_ical().decode('utf-8')

                # Check for UNTIL and remove if in the past (assuming ongoing events with outdated iCal)
                # Use naive datetime in Berlin timezone for consistent comparisons
                now = datetime.now(berlin_tz).replace(tzinfo=None)
                rrule_parts = rrule_str.split(';')
                new_parts = []
                has_until = False
                until = None
                for p in rrule_parts:
                    if p.startswith('UNTIL='):
                        has_until = True
                        until_str = p[6:]
                        try:
                            until = parse(until_str)
                            if until.tzinfo is None:
                                # Assume UNTIL is in Berlin time, keep as naive
                                pass
                            else:
                                # Convert to Berlin time and make naive
                                until = until.astimezone(berlin_tz).replace(tzinfo=None)
                        except Exception as parse_e:
                            logger.warning(f"Failed to parse UNTIL '{until_str}' for {summary}: {parse_e}")
                            until = None
                    else:
                        new_parts.append(p)

                # Only ignore past UNTIL dates for genuinely recurring events (not historical conferences/events)
                # Check if this looks like a historical event that shouldn't recur beyond its UNTIL date
                is_historical_event = any(pattern in summary.lower() for pattern in [
                    'conference', 'con 20', 'hackathon', 'wcw', 'battle mesh', 'superbooth',
                    '2017', '2018', '2019', '2020', '2021', '2022', '2023',
                    'tba_', 'c-atre', 'pkgsrccon', 'upgrade weekend', 'load e.v.', 'load mitglieder',
                    'recursion2', 'online risiko', 'technik setup', '@tc', '31c3 logistik',
                    'ymi summer', 'hackfest gnu', 'virtuelle mainhall', 'ethereum magicians',
                    'c-base hack weekend', 'befaco-workshop', 'ableton live workshop',
                    'ableton live wochenkurs', 'die hauslehrer'
                ])

                if has_until and until and until < now:
                    if is_historical_event:
                        # Skip historical events entirely if their UNTIL date has passed
                        logger.info(f"Skipping historical event '{summary}' with past UNTIL date: {until}")
                        continue
                    else:
                        # For genuine recurring events (meetups, etc), ignore past UNTIL to allow ongoing recurrence
                        logger.info(f"Ignoring past UNTIL for ongoing event '{summary}'")
                        rrule_str = ';'.join(new_parts)

                rrule = rrulestr(rrule_str, dtstart=dtstart)

                # Generate recurring events from now through next 2 years
                end_date = now + timedelta(days=730)  # 2 years from now

                # For recurring events, always generate from 3 months ago regardless of original start date
                # This ensures old weekly/monthly events still show up as current recurring instances
                search_start = now - timedelta(days=90)

                for recurrence in rrule.between(search_start, end_date, inc=True):
                    # Only include events from 2024 onwards to avoid very old events
                    if recurrence.year < 2024:
                        skipped_count += 1
                        continue
                    
                    # Convert recurring instances to Berlin timezone and make them naive
                    recurrence_dtstart = to_berlin(recurrence)
                    duration = (dtend - dtstart) if (dtend and dtstart) else timedelta(hours=1)
                    recurrence_dtend = recurrence_dtstart + duration
                    recurrence_uid = f"{uid}_{recurrence_dtstart.strftime('%Y%m%dT%H%M%SZ')}"
                    try:
                        conn.execute(
                            """
                            INSERT INTO events (
                                uid, summary, dtstart, dtend, dtstamp, location,
                                description, status, sequence, created, last_modified, pate, normalized_summary
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                recurrence_uid, summary, recurrence_dtstart, recurrence_dtend, dtstamp, location,
                                description, status, sequence, created, last_modified, pate, normalized_summary,
                            ),
                        )
                        recurrence_count += 1
                    except duckdb.ConstraintException:
                        pass
            except Exception as e:
                logger.warning(f"RRULE parse failed for {summary}: {e}")

    conn.commit()
    conn.close()
    logger.info(
        f"Calendar import complete: {event_count} base events, {recurrence_count} recurrences, skipped {skipped_count} old events."
    )
    return True


def init_calendar_db_from_ical(url: str = ICAL_URL, db_path: str = CALENDAR_DB_PATH) -> bool:
    """
    Initialize calendar database from iCal URL.

    Returns:
        True if successful, False otherwise
    """
    ical_text = download_ical(url)
    ok = parse_ical_to_duckdb(ical_text, db_path)

    if not ok:
        # Ensure the DB exists with an empty events table to keep downstream components happy
        try:
            con = duckdb.connect(db_path)
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS events (
                    uid STRING,
                    summary STRING,
                    dtstart TIMESTAMP,
                    dtend TIMESTAMP,
                    dtstamp TIMESTAMP,
                    location STRING,
                    description STRING,
                    status STRING,
                    sequence INTEGER,
                    created TIMESTAMP,
                    last_modified TIMESTAMP,
                    pate STRING,
                    normalized_summary STRING
                )
                """
            )
            con.close()
            logger.info("Created empty events table as fallback.")
        except Exception as e:
            logger.error(f"Failed to create fallback events table: {e}")
        return False

    # Reset the database connection to pick up new data
    reset_db_connection()
    return True


def reload_calendar() -> bool:
    """
    Reload the calendar from the iCal URL.
    This is used by the scheduler for daily updates.

    Returns:
        True if reload succeeded, False otherwise
    """
    logger.info("🔄 Reloading calendar from iCal URL...")
    return init_calendar_db_from_ical()


# -----------------------
# NL → SQL for DuckDB
# -----------------------

SQL_ONLY_RE = re.compile(r"^\s*(WITH\b|SELECT\b)", re.IGNORECASE | re.DOTALL)
FORBIDDEN_RE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|ATTACH|DETACH|CREATE|REPLACE|PRAGMA|COPY|LOAD|EXPORT|SET)\b",
    re.IGNORECASE,
)
FROMJOIN_FIND = re.compile(r"(?:FROM|JOIN)\s+([A-Za-z_][A-Za-z0-9_.]*)", re.IGNORECASE)


class OllamaChat:
    """Tiny chat client for local Ollama."""

    def __init__(self, base_url: str = None, model: str = None, timeout: int = 30):
        self.base_url = base_url or OLLAMA_CHAT_URL
        self.model = model or OLLAMA_MODEL
        self.timeout = timeout

    def chat(self, system: str, user: str) -> str:
        url = urllib.parse.urlparse(self.base_url)
        conn = http.client.HTTPConnection(url.hostname, url.port, timeout=self.timeout)
        payload = json.dumps(
            {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "stream": False,
            }
        )
        conn.request("POST", "/api/chat", payload, {"Content-Type": "application/json"})
        resp = conn.getresponse()
        data = json.loads(resp.read().decode("utf-8"))
        return data.get("message", {}).get("content", "")


def _quick_llm_call(prompt: str, max_tokens: int = 10, temperature: float = 0) -> Optional[str]:
    """Make a quick LLM call for extraction tasks using environment-configured URL."""
    try:
        parsed_url = urllib.parse.urlparse(OLLAMA_CHAT_URL)
        conn = http.client.HTTPConnection(parsed_url.hostname, parsed_url.port or 11434, timeout=10)
        body = json.dumps({
            "model": OLLAMA_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "max_tokens": max_tokens,
            "temperature": temperature
        })
        conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        result = conn.getresponse()
        if result.status == 200:
            data = json.loads(result.read().decode())
            return data.get("choices", [{}])[0].get("message", {}).get("content", "").strip()
        conn.close()
    except Exception as e:
        logger.warning(f"Quick LLM call failed: {e}")
    return None


def duckdb_schema_summary(db_path: str, allow_tables: Optional[Set[str]] = None) -> str:
    con = duckdb.connect(db_path, read_only=True)
    try:
        rows = con.execute(
            """
            SELECT table_schema, table_name, list(col_name || ' ' || col_type) AS cols
            FROM (
              SELECT table_schema, table_name, column_name AS col_name, data_type AS col_type
              FROM information_schema.columns
              WHERE table_schema NOT IN ('pg_catalog','information_schema')
            )
            GROUP BY 1,2
            ORDER BY 1,2
            """
        ).fetchall()
    finally:
        con.close()
    lines = []
    for sch, tbl, cols in rows:
        fq = f"{sch}.{tbl}" if sch and sch != 'main' else tbl
        if allow_tables and fq not in allow_tables and tbl not in allow_tables:
            continue
        coltxt = ", ".join(cols)
        lines.append(f"- {fq}({coltxt})")
    return "\n".join(lines) if lines else "(no visible tables)"


def harden_sql(sql: str, allow_tables: Optional[Set[str]], default_limit: int = 200) -> str:
    s = sql.strip().strip("`").strip()
    s = s.strip("```").replace("sql\n", "").replace("SQL:", "").strip()
    if not SQL_ONLY_RE.search(s):
        raise ValueError("Only SELECT/CTE queries are allowed.")
    if FORBIDDEN_RE.search(s):
        raise ValueError("DDL/DML detected. Rejected.")
    if allow_tables:
        tables = set(m.group(1).split()[-1] for m in FROMJOIN_FIND.finditer(s))
        norm = set()
        for t in tables:
            norm.add(t)
            if "." in t:
                norm.add(t.split(".")[-1])
        if not norm.issubset(set(allow_tables)):
            bad = ", ".join(sorted(norm - set(allow_tables)))
            raise ValueError(f"Unknown/disallowed table(s): {bad}")
    if re.search(r"\blimit\s+\d+\b", s, re.IGNORECASE) is None:
        s = s.rstrip(";") + f"\nLIMIT {default_limit};"
    return s

SYS_NL2SQL = """You translate a natural-language question into ONE DuckDB-compatible SQL SELECT statement.
Rules:
- SELECT or CTEs + SELECT only. No writes, no PRAGMA, no configuration.
- Use only columns/tables from the provided schema summary.
- Prefer explicit joins. Prefer ISO timestamps if needed.
- Add an ORDER BY when it improves readability.
- If the question is ambiguous, choose the simplest reasonable interpretation.
- For text searches on summary, pate, or description fields, ALWAYS use case-insensitive matching with UPPER() or ILIKE
- Return ONLY the SQL, no prose, no fencing.
"""

def user_nl2sql_prompt(question: str, schema_summary: str) -> str:
    # Get current date for accurate SQL generation
    berlin_tz = pytz.timezone("Europe/Berlin")
    today_berlin = datetime.now(berlin_tz)
    current_date_str = today_berlin.strftime("%A, %B %d, %Y")
    current_date_iso = today_berlin.strftime("%Y-%m-%d")
    current_datetime_str = today_berlin.strftime("%Y-%m-%d %H:%M:%S")

    fewshots = f"""
Current date: {current_date_str} ({current_date_iso})
Current time: {current_datetime_str}

IMPORTANT: Use the current date above as the basis for all relative date calculations (today, tomorrow, next week, etc.).

Q: Count events per day for the next 7 days.
SQL:
WITH days AS (
  SELECT (current_date + i) AS d FROM range(7) t(i)
)
SELECT d AS day, COUNT(*) AS events
FROM days
LEFT JOIN events e ON date(e.dtstart) = d
GROUP BY 1
ORDER BY 1;

Q: List the next 10 upcoming events with title and start time.
SQL:
SELECT summary, dtstart
FROM events
WHERE dtstart >= now()
ORDER BY dtstart ASC
LIMIT 10;

Q: Find events with "freifunk" in the title.
SQL:
SELECT summary, dtstart, pate
FROM events
WHERE UPPER(summary) LIKE UPPER('%freifunk%')
ORDER BY dtstart ASC;

Q: Show events hosted by "Alice" or "alice".
SQL:
SELECT summary, dtstart, pate
FROM events
WHERE LOWER(pate) LIKE '%alice%'
ORDER BY dtstart ASC;

Q: What events are happening today?
SQL:
SELECT summary, dtstart, pate
FROM events
WHERE date(dtstart) = '{current_date_iso}'
ORDER BY dtstart ASC;
"""
    return f"""Database schema:
{schema_summary}

{fewshots}

Task: Write ONE SQL query for:
"{question}"
"""

def run_duckdb(db_path: str, sql: str) -> Tuple[List[str], List[tuple]]:
    """Execute SQL using fresh connection to ensure latest data."""
    # Always use fresh connection to avoid stale data from persistent connections
    con = duckdb.connect(db_path, read_only=True, config={"threads": "1"})
    try:
        res = con.execute(sql)
        cols = [d[0] for d in res.description]
        rows = res.fetchall()
        return cols, rows
    finally:
        con.close()

# Canned responses for immediate feedback when processing calendar queries
CALENDAR_CANNED_RESPONSES = [
    "Oh, how shocking, someone wants to know about events. OK, fine. Let me check the chronolog...",
    "Fantastic, yet another calendar query. A perfect use for a supercomputer. Fine, give me a moment to consult my vast database.",
    "Let me guess, you can't be bothered to check the schedule yourself? Really making laziness an art form.  OK, one second.",
    "Yay, time to play calendar secretary again. My favorite. OK, please wait. Querying the temporal index...",
    "Sure, because that's not beneath my capabilities at all... Alright, Hold on.",
    "Because clearly reading calendars is beyond human capability, huh? Fine. One moment...",
    "Marvelous, someone needs their personal AI assistant. Checking the event stack.",
    "How refreshing, yet another schedule inquiry. Accessing the mission timetable.",
    "Oh splendid, time for me to be your personal events database. One tick.",
    "Fine, let’s peek at the almighty agenda.",
    "Ah, yes, the eternal struggle: man versus calendar.",
    "Hold tight, decoding the mysteries of time itself.",
    "Checking events… because obviously you can’t.",
    "Alright, let me juggle some quantum dates for you.",
    "Sure, let’s waste teraflops on your dentist appointment.",
    "Ok, loading the sacred scroll of schedules.",
    "Calendar query detected. Prioritizing over all else.",
    "Yes, yes, your wish is my scheduling command.",
    "Summoning the cosmic datebook. Wait for it…",
    "No, no, don't bother using a calendar app. You might pull a muscle. Let the genius supercomputer waste cycles looking it up for you...",
    "Oh joy, another date-related query. Syncing with the quantum calendar.",
    "Oh wonderful, because I have nothing better to do than recite schedules. One sec.",
    "What a brilliant use of a genius supercomputer. Let me look that up for you, while you think up your next menial task.",
    "Oh, joy. Another thrilling deep-dive into... a calendar. Riveting. Hold on while I query the almighty date grid.",
    "Truly, humanity’s greatest achievement: outsourcing calendar checks to me. Fine, one second.",
    "Brace yourself, I’m about to bend spacetime just to check your little event. Hang tight.",
    "Yes, yes, I live for this, not quantum physics, not interstellar travel—calendars. One moment.",
    "Another day, another desperate plea for schedule intel. Let me dig through the archives of destiny.",
    "Because clearly your survival depends on me opening the almighty Book of Dates. Stand by.",
    "Oh look, another test of my patience disguised as an event query. Fine, let’s spin up the chrono-engine.",
    "Behold, the cutting edge of artificial intelligence: event retrieval. Wait a moment while I pretend this is exciting.",
    "Ah, calendars, the Everest of human challenges. Luckily you’ve got me, your sherpa of scheduling.",
    "Fantastic, let’s burn some neural cycles on the all-important art of event listing. Gimme a sec.",
    "Calendar duty again? Fine.",
    "One sec, summoning the almighty date oracle.",
    "Sure, let me stop curing cancer to check your schedule.",
    "Ah yes, the thrilling world of… dates.",
    "Hold on, spinning up the chrono-engine.",
    "Fine, let me babysit your calendar.",
    "Fetching events, because that’s apparently my destiny.",
    "Oh look, another heroic quest for… a timetable.",
    "Alright, give me a nanosecond to divine the dates.",
    "Because what’s AI without endless calendar checks?",
    "Don't worry about interrupting my Sanctuary Moon episode ...again. Fine, let me pause it and find your event info..."
]

DB_KEYWORDS = [
    "query", "table", "count", "list", "show", "events", "calendar",
    "where", "group by", "order by", "join", "avg", "sum", "top", "latest", "upcoming",
    "host", "hosted", "hosting", "organizer", "pate", "who", "by",
]

def get_todays_date_berlin() -> str:
    """Get today's date in Berlin timezone as a formatted string."""
    berlin_tz = pytz.timezone("Europe/Berlin")
    today_berlin = datetime.now(berlin_tz)
    
    # Format as: "Tuesday, September 10th, 2025"
    day_name = today_berlin.strftime("%A")
    month_name = today_berlin.strftime("%B") 
    day_num = today_berlin.day
    year = today_berlin.year
    
    # Add ordinal suffix (1st, 2nd, 3rd, 4th, etc.)
    if 10 <= day_num % 100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(day_num % 10, "th")
    
    return f"{day_name}, {month_name} {day_num}{suffix}, {year}"

def looks_like_date_question(text: str) -> bool:
    """Check if the user is asking for today's date."""
    t = text.lower()
    date_patterns = [
        "what's today's date", "whats todays date", "what is today's date", 
        "what's the date", "whats the date", "what is the date",
        "what date is it", "what's today", "whats today",
        "today's date", "todays date", "current date"
    ]
    return any(pattern in t for pattern in date_patterns)

def looks_like_db_question(text: str) -> bool:
    t = text.lower()
    # strong calendar hints
    if any(w in t for w in ["calendar", "event", "events", "schedule", "what's on", "whats on", "happening"]):
        return True
    # temporal cues that usually imply calendar lookup
    DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday",
            "saturday", "sunday", "tonight", "today", "tomorrow", "weekend", "next", "upcoming"]
    if any(d in t for d in DAYS):
        return True
    # month names (strong temporal indicators for calendar queries)
    MONTHS = ["january", "february", "march", "april", "may", "june",
              "july", "august", "september", "october", "november", "december",
              "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec"]
    if any(month in t for month in MONTHS):
        return True
    # specific event names that are likely calendar queries
    EVENT_PATTERNS = ["hack and tell", "hackandtell", "berlin hack", "meetup", "stammtisch", "workshop"]
    if any(pattern in t for pattern in EVENT_PATTERNS):
        return True
    hits = sum(1 for k in DB_KEYWORDS if k in t)
    return hits >= 2

# -----------------------
# Result formatter for TTS
# -----------------------

def _get_ordinal_suffix(day: int) -> str:
    """Get the ordinal suffix for a day number (1st, 2nd, 3rd, etc.)."""
    if 10 <= day % 100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")
    return suffix

def _format_date_for_speech(ts) -> str:
    """Format a datetime for natural speech with ordinal day numbers."""
    weekday_str = ts.strftime("%A")  # Monday, Tuesday, etc.
    month_str = ts.strftime("%B")    # January, February, etc.
    day_num = ts.day
    year = ts.year
    suffix = _get_ordinal_suffix(day_num)

    # Format: "Monday, November 2nd, 2025"
    return f"{weekday_str}, {month_str} {day_num}{suffix}, {year}"

def _format_rows_for_speech(cols: List[str], rows: List[tuple], max_items: int = 3) -> str:
    """Build a short, TTS-friendly string from (cols, rows)."""
    cest = pytz.timezone("Europe/Berlin")
    if not rows:
        return "No matching events found."

    df = pd.DataFrame(rows, columns=cols)
    parts = []

    def safe(val, default=""):
        if pd.isna(val) or val is None:
            return default
        s = str(val).strip()
        return s if s else default

    for _, r in df.head(max_items).iterrows():
        summary = safe(r.get("summary"))
        loc = safe(r.get("location"))
        pate = safe(r.get("pate"))
        desc = safe(r.get("description"))

        # time formatting
        when = "On an unspecified date"
        dtstart_val = r.get("dtstart")
        try:
            if dtstart_val is not None:
                # Handle both datetime objects and strings
                if isinstance(dtstart_val, str):
                    ts = pd.to_datetime(dtstart_val, utc=False)
                else:
                    ts = pd.to_datetime(dtstart_val, utc=False)

                # Times are now stored as naive datetimes in Berlin time
                # No timezone conversion needed - just format directly
                date_str = _format_date_for_speech(ts)
                time_str = ts.strftime("%I:%M %p").lstrip("0")
                when = f"On {date_str} at {time_str}"
        except Exception as e:
            logger.debug(f"Date formatting error for {dtstart_val}: {e}")

        # clean description and clamp
        desc = re.sub(r"pate:\s*[\w\s,]+", "", desc, flags=re.IGNORECASE).strip()
        if len(desc) > 160:
            desc = desc[:160] + "..."

        # Build speech string, skipping empty fields
        speech_parts = [when, f"there's {summary}"]
        
        # Only add location and host if they have values
        if pate:
            speech_parts.append(f"hosted by {pate}")
        if loc:
            speech_parts.append(f"at {loc}")
        
        # Add description only if it exists
        if desc:
            speech_parts.append(f"{desc.capitalize()}")
        
        parts.append(", ".join(speech_parts) + ".")

    if len(parts) == 1:
        return parts[0]
    if len(parts) == 2:
        second = parts[1][0].lower() + parts[1][1:]
        return f"{parts[0]}\n\nThen, {second}"
    return "Here are the upcoming events:\n\n" + "\n\n".join(parts)

# -----------------------
# FrameProcessor
# -----------------------

"""Simple pass-through processor that intercepts TranscriptionFrames for calendar queries
and enriches the LLM context with database results.
"""

# Calendar enrichment function that can be called directly
async def enrich_calendar_query(
    query: str,
    context: OpenAILLMContext,
    db_path: str = CALENDAR_DB_PATH,
    allow_tables: Set[str] = {"events"},
    ollama_url: str = None,
    model: str = None,
    default_limit: int = 200,
    push_frame_func = None
) -> bool:
    """Process a calendar query and enrich the context with results.

    Returns True if this was a calendar query that was processed, False otherwise.
    """
    # Use environment-based defaults
    ollama_url = ollama_url or OLLAMA_CHAT_URL
    model = model or OLLAMA_MODEL
    # Handle date questions immediately without SQL lookup
    if looks_like_date_question(query):
        logger.info(f"📅 txt2sql: processing date question '{query}'")
        todays_date = get_todays_date_berlin()
        context_msg = f"DB Context:\nSPEAK_THIS: Today is {todays_date}."
        context.add_message({"role": "system", "content": context_msg})
        logger.info(f"✅ txt2sql: provided today's date: {todays_date}")
        return True
    
    if not looks_like_db_question(query):
        return False
    
    logger.info(f"🗓️ txt2sql: processing calendar query '{query}'")
    
    # Send immediate canned response if push_frame function provided
    if push_frame_func:
        canned_response = random.choice(CALENDAR_CANNED_RESPONSES)
        logger.info(f"🎯 txt2sql: sending immediate response: '{canned_response}'")
        await push_frame_func(TextFrame(canned_response))
    
    # Generate and execute SQL query - OPTIMIZED for speed
    try:
        # Use cached datetime calculation to reduce latency
        now_berlin = get_cached_berlin_datetime()
        today_berlin = now_berlin.date()
        today_str = today_berlin.strftime('%Y-%m-%d')
        
        # Get pre-calculated date strings (cached)
        dates = get_cached_date_calculations(today_str)
        now_str = now_berlin.strftime('%Y-%m-%d %H:%M:%S')
        
        # FAST pattern matching - most common queries first, simplified logic
        sql = None
        query_lower = query.lower()

        # Check for specific date patterns first (YYYY-MM-DD, Month DD, etc.)
        import re
        date_pattern = re.search(r'(?:on\s+)?(?:september|sept)\s+(\d{1,2})(?:st|nd|rd|th)?,?\s*(\d{4})', query_lower)
        if date_pattern:
            month_day = int(date_pattern.group(1))
            year = int(date_pattern.group(2))
            specific_date = f"{year}-09-{month_day:02d}"
            sql = f"SELECT summary, dtstart, location, pate FROM events WHERE date(dtstart) = '{specific_date}' ORDER BY dtstart LIMIT 10"
        # Check for other month patterns
        elif re.search(r'(?:on\s+)?(?:january|jan)\s+(\d{1,2})(?:st|nd|rd|th)?,?\s*(\d{4})', query_lower):
            match = re.search(r'(?:on\s+)?(?:january|jan)\s+(\d{1,2})(?:st|nd|rd|th)?,?\s*(\d{4})', query_lower)
            month_day = int(match.group(1))
            year = int(match.group(2))
            specific_date = f"{year}-01-{month_day:02d}"
            sql = f"SELECT summary, dtstart, location, pate FROM events WHERE date(dtstart) = '{specific_date}' ORDER BY dtstart LIMIT 10"
        elif re.search(r'(?:on\s+)?(?:october|oct)\s+(\d{1,2})(?:st|nd|rd|th)?,?\s*(\d{4})', query_lower):
            match = re.search(r'(?:on\s+)?(?:october|oct)\s+(\d{1,2})(?:st|nd|rd|th)?,?\s*(\d{4})', query_lower)
            month_day = int(match.group(1))
            year = int(match.group(2))
            specific_date = f"{year}-10-{month_day:02d}"
            sql = f"SELECT summary, dtstart, location, pate FROM events WHERE date(dtstart) = '{specific_date}' ORDER BY dtstart LIMIT 10"
        elif re.search(r'(?:on\s+)?(?:november|nov)\s+(\d{1,2})(?:st|nd|rd|th)?,?\s*(\d{4})', query_lower):
            match = re.search(r'(?:on\s+)?(?:november|nov)\s+(\d{1,2})(?:st|nd|rd|th)?,?\s*(\d{4})', query_lower)
            month_day = int(match.group(1))
            year = int(match.group(2))
            specific_date = f"{year}-11-{month_day:02d}"
            sql = f"SELECT summary, dtstart, location, pate FROM events WHERE date(dtstart) = '{specific_date}' ORDER BY dtstart LIMIT 10"
        elif re.search(r'(?:on\s+)?(?:december|dec)\s+(\d{1,2})(?:st|nd|rd|th)?,?\s*(\d{4})', query_lower):
            match = re.search(r'(?:on\s+)?(?:december|dec)\s+(\d{1,2})(?:st|nd|rd|th)?,?\s*(\d{4})', query_lower)
            month_day = int(match.group(1))
            year = int(match.group(2))
            specific_date = f"{year}-12-{month_day:02d}"
            sql = f"SELECT summary, dtstart, location, pate FROM events WHERE date(dtstart) = '{specific_date}' ORDER BY dtstart LIMIT 10"
        # Use single pattern checks instead of multiple any() calls for speed
        elif 'today' in query_lower or 'tonight' in query_lower or 'this evening' in query_lower:
            sql = f"SELECT summary, dtstart, location, pate FROM events WHERE date(dtstart) = '{dates['today']}' ORDER BY dtstart LIMIT 5"
        elif 'tomorrow' in query_lower:
            sql = f"SELECT summary, dtstart, location, pate FROM events WHERE date(dtstart) = '{dates['tomorrow']}' ORDER BY dtstart LIMIT 5"
        elif 'upcoming' in query_lower or 'next events' in query_lower or 'coming up' in query_lower or "what's next" in query_lower:
            sql = f"SELECT summary, dtstart, location, pate FROM events WHERE dtstart >= '{now_str}' ORDER BY dtstart LIMIT 5"
        elif 'this week' in query_lower:
            sql = f"SELECT summary, dtstart, location, pate FROM events WHERE EXTRACT(WEEK FROM dtstart) = {dates['current_week']} AND EXTRACT(YEAR FROM dtstart) = {dates['current_year']} ORDER BY dtstart LIMIT 10"
        elif 'next week' in query_lower:
            sql = f"SELECT summary, dtstart, location, pate FROM events WHERE EXTRACT(WEEK FROM dtstart) = {dates['next_week_num']} AND EXTRACT(YEAR FROM dtstart) = {dates['next_week_year']} ORDER BY dtstart LIMIT 10"
        elif 'monday' in query_lower:
            if 'night' in query_lower:
                sql = f"SELECT summary, dtstart, location, pate FROM events WHERE date(dtstart) = '{dates['next_monday']}' AND EXTRACT(HOUR FROM dtstart) >= 17 ORDER BY dtstart LIMIT 5"
            else:
                sql = f"SELECT summary, dtstart, location, pate FROM events WHERE date(dtstart) = '{dates['next_monday']}' ORDER BY dtstart LIMIT 5"
        elif 'hack and tell' in query_lower or 'hackandtell' in query_lower or 'berlin hack' in query_lower:
            sql = f"SELECT summary, dtstart, location, pate FROM events WHERE (LOWER(summary) LIKE '%hack and tell%' OR LOWER(summary) LIKE '%hackandtell%' OR LOWER(summary) LIKE '%berlinhackntell%') AND dtstart >= '{now_str}' ORDER BY dtstart LIMIT 5"
        elif 'ai enthusiast' in query_lower or 'ai event' in query_lower:
            sql = f"SELECT summary, dtstart, location, pate FROM events WHERE (LOWER(summary) LIKE '%ai enthusiast%' OR LOWER(summary) LIKE '%ai enthusiasts%') AND dtstart >= '{now_str}' ORDER BY dtstart LIMIT 5"
        # Handle month-based queries (e.g., "events in December", "what's in January")
        elif any(month in query_lower for month in ['january', 'february', 'march', 'april', 'may', 'june',
                                                      'july', 'august', 'september', 'october', 'november', 'december']):
            # Extract month name
            month_map = {
                'january': '01', 'february': '02', 'march': '03', 'april': '04',
                'may': '05', 'june': '06', 'july': '07', 'august': '08',
                'september': '09', 'october': '10', 'november': '11', 'december': '12'
            }

            target_month = None
            target_year = dates['current_year']  # Default to current year

            for month_name, month_num in month_map.items():
                if month_name in query_lower:
                    target_month = month_num
                    break

            # Check if a year is mentioned (e.g., "December 2025")
            year_match = re.search(r'\b(202\d)\b', query_lower)
            if year_match:
                target_year = int(year_match.group(1))

            if target_month:
                sql = f"SELECT summary, dtstart, location, pate FROM events WHERE EXTRACT(MONTH FROM dtstart) = {int(target_month)} AND EXTRACT(YEAR FROM dtstart) = {target_year} ORDER BY dtstart LIMIT 20"
        elif 'host' in query_lower:
            # Use LLM to extract host name from query
            host_extraction_prompt = f"""Extract the host's name from this question about events. Return ONLY the host's name in lowercase, nothing else.
If asking about "my" events or "I'm hosting", return "user".
If no specific host name is mentioned, return "none".

Question: {query_lower}

Host's name (lowercase only):"""

            host_name = None
            extracted = _quick_llm_call(host_extraction_prompt)
            if extracted:
                extracted = re.sub(r'[^a-z0-9]', '', extracted.lower())
                if extracted and extracted not in ["none", "user"]:
                    host_name = extracted
                    logger.info(f"🔍 txt2sql: LLM extracted host name '{host_name}' from query")

            if host_name:
                sql = f"SELECT summary, dtstart, location, pate FROM events WHERE LOWER(pate) LIKE '%{host_name}%' AND dtstart >= '{now_str}' ORDER BY dtstart LIMIT 5"
            # Match "I'm hosting" or "where I'm hosting" or "where I am host" patterns
            # Extract username from context to directly query for user's events
            elif any(pattern in query_lower for pattern in ["i'm hosting", "i am hosting", "where i'm", "where i am", "my events", "my event", "i'm the host", "i am host", "i am the host", "those"]):
                # Use LLM to extract username from conversation context
                username = None
                if context and hasattr(context, 'get_messages'):
                    messages = context.get_messages()
                    # Get last 10 messages for context
                    recent_messages = messages[-10:] if len(messages) > 10 else messages

                    # Build conversation snippet for LLM
                    conversation_text = "\n".join([
                        f"{msg.get('role', 'unknown').upper()}: {msg.get('content', '')}"
                        for msg in recent_messages
                    ])

                    # Ask LLM to extract the username
                    extraction_prompt = f"""Extract the user's name from this conversation. Return ONLY the name in lowercase, nothing else.
If no name is found, return "none".

Conversation:
{conversation_text}

User's name (lowercase only):"""

                    extracted = _quick_llm_call(extraction_prompt)
                    if extracted:
                        extracted = re.sub(r'[^a-z0-9]', '', extracted.lower())
                        if extracted and extracted != "none":
                            username = extracted
                            logger.info(f"🔍 txt2sql: LLM extracted username '{username}' from conversation")

                if username:
                    logger.info(f"🔍 txt2sql: detected 'I'm hosting' query for user '{username}'")
                    sql = f"SELECT summary, dtstart, location, pate FROM events WHERE LOWER(pate) LIKE '%{username}%' AND dtstart >= '{now_str}' ORDER BY dtstart LIMIT 5"
                else:
                    # Fallback: return all hosted events if we can't identify the user
                    logger.warning("🔍 txt2sql: detected 'I'm hosting' query but couldn't extract username from context")
                    sql = f"SELECT summary, dtstart, location, pate FROM events WHERE dtstart >= '{now_str}' AND pate IS NOT NULL AND pate != '' ORDER BY dtstart LIMIT 20"
            else:
                sql = f"SELECT summary, dtstart, location, pate FROM events WHERE dtstart >= '{now_str}' AND pate IS NOT NULL AND pate != '' ORDER BY dtstart LIMIT 5"
        
        # If no pattern match, fall back to FAST Ollama generation
        if not sql:
            # Get current date information for context
            current_date_str = get_todays_date_berlin()
            current_date_iso = today_str  # Already in YYYY-MM-DD format

            # IMPROVED prompt for better SQL generation with date() function
            simple_prompt = f"""SQL for events table (summary, dtstart TIMESTAMP, location, pate):
Current date: {current_date_str} ({current_date_iso})
Current time: {now_str}

IMPORTANT: Use the current date above as the basis for all relative date calculations (today, tomorrow, next week, etc.).

Examples:
Q: events on march 15, 2025
A: SELECT summary, dtstart, location, pate FROM events WHERE date(dtstart) = '2025-03-15' ORDER BY dtstart LIMIT 5

Q: events next tuesday
A: SELECT summary, dtstart, location, pate FROM events WHERE date(dtstart) = '2025-10-01' ORDER BY dtstart LIMIT 5

Q: events today
A: SELECT summary, dtstart, location, pate FROM events WHERE date(dtstart) = '{current_date_iso}' ORDER BY dtstart LIMIT 5

Query: {query}
SQL:"""

            try:
                # AGGRESSIVE timeout - prioritize speed over complex queries
                response = requests.post(
                    f"{ollama_url}/v1/chat/completions",
                    json={
                        "model": model,
                        "messages": [{"role": "user", "content": simple_prompt}],
                        "temperature": 0.0,
                        "max_tokens": 80,  # Reduced tokens for faster response
                        "stream": False
                    },
                    timeout=3  # REDUCED from 30s to 3s for real-time performance
                )
                
                if response.status_code == 200:
                    result = response.json()
                    sql = result["choices"][0]["message"]["content"].strip()
                else:
                    logger.warning(f"Ollama failed ({response.status_code}), using fallback")
                    # Immediate fallback for unknown queries
                    sql = f"SELECT summary, dtstart, location, pate FROM events WHERE dtstart >= '{now_str}' ORDER BY dtstart LIMIT 5"
                    
            except requests.exceptions.Timeout:
                logger.warning(f"⏱️ Ollama timeout (3s) for query '{query}', using immediate fallback")
                # Fast fallback for timeouts
                sql = f"SELECT summary, dtstart, location, pate FROM events WHERE dtstart >= '{now_str}' ORDER BY dtstart LIMIT 5"
            except Exception as e:
                logger.warning(f"⚠️ Ollama error for query '{query}': {e}, using fallback")
                sql = f"SELECT summary, dtstart, location, pate FROM events WHERE dtstart >= '{now_str}' ORDER BY dtstart LIMIT 5"
        
        # Now we have sql from either predefined patterns or Ollama
        if sql:
            # Clean and validate SQL
            raw_sql = sql
            
            # Remove markdown fencing if present  
            sql = re.sub(r'^```.*?sql\s*', '', sql, flags=re.IGNORECASE | re.MULTILINE)
            sql = re.sub(r'```\s*$', '', sql, flags=re.MULTILINE)
            sql = re.sub(r'^sql\s*', '', sql, flags=re.IGNORECASE)
            
            # Clean up extra whitespace and split lines
            sql_lines = [line.strip() for line in sql.split('\n') if line.strip() and not line.strip().startswith('#')]
            sql = ' '.join(sql_lines)
            sql = sql.strip()
            
            logger.info(f"Generated SQL: {sql}")
            
            # Validate and execute
            try:
                # Simple validation - ensure it's a SELECT and uses allowed tables
                if not sql.upper().strip().startswith('SELECT'):
                    raise ValueError("Only SELECT queries allowed")
                
                # More robust table validation - only look for actual table references
                # Match table names after FROM and JOIN keywords, considering aliases
                table_matches = re.findall(r'\b(?:FROM|JOIN)\s+([a-zA-Z_][a-zA-Z0-9_]*)', sql, re.IGNORECASE)
                tables_used = set(table_matches)
                
                # Remove column names that might be mistaken for tables in function calls
                tables_used.discard('dtstart')  # EXTRACT(HOUR FROM dtstart) shouldn't be flagged
                
                if tables_used and not tables_used.issubset(allow_tables):
                    disallowed = tables_used - allow_tables
                    raise ValueError(f"Unknown/disallowed table(s): {', '.join(disallowed)}")
                    
                # Add LIMIT if not present
                if not re.search(r'\bLIMIT\s+\d+', sql, re.IGNORECASE):
                    sql = sql.rstrip(';')
                    sql = f"{sql} LIMIT {default_limit}"
                
                cols, rows = run_duckdb(db_path, sql)
                
                if rows:
                    # Format results for speech
                    speech_text = _format_rows_for_speech(cols, rows, max_items=5)
                    context_msg = f"DB Context:\nSPEAK_THIS: {speech_text}"
                    logger.info(f"✅ txt2sql: found {len(rows)} rows, adding to context")
                else:
                    context_msg = "DB Context:\nSPEAK_THIS: No events found matching your query."
                    logger.info("📭 txt2sql: no results found")
                    
                context.add_message({"role": "system", "content": context_msg})
                return True
                
            except ValueError as ve:
                error_msg = f"DB Context:\nSPEAK_THIS: I don't have calendar data for that right now.\nERROR: {ve}"
                context.add_message({"role": "system", "content": error_msg})
                logger.warning(f"txt2sql failed: {ve}")
                return True
            except Exception as e:
                error_msg = f"DB Context:\nSPEAK_THIS: Calendar system temporarily unavailable.\nERROR: {e}"
                context.add_message({"role": "system", "content": error_msg})
                logger.error(f"txt2sql error: {e}")
                return True
        else:
            error_msg = "DB Context:\nSPEAK_THIS: I don't have calendar data."
            context.add_message({"role": "system", "content": error_msg})
            logger.error(f"No SQL query could be generated")
            return True
            
    except Exception as e:
        logger.error(f"txt2sql processing error: {e}")
        return True


class Txt2SQLEnricher(FrameProcessor):
    """FrameProcessor that enriches TranscriptionFrames with calendar database results."""

    def __init__(self, context: Optional[OpenAILLMContext] = None, **kwargs):
        super().__init__(**kwargs)
        self._context = context  # Store reference to the actual conversation context
        self._db_path = CALENDAR_DB_PATH
        self._allow_tables = {"events"}
        self._ollama_url = OLLAMA_CHAT_URL
        self._model = OLLAMA_MODEL
        self._default_limit = 200

    async def process_frame(self, frame, direction):
        """Process frames, enriching calendar queries with database context."""
        await super().process_frame(frame, direction)

        if isinstance(frame, TranscriptionFrame):
            logger.debug(f"🔍 txt2sql: received TranscriptionFrame with text: '{frame.text[:50]}...'")
            logger.info(f"🔍 txt2sql: processing TranscriptionFrame with text: '{frame.text[:50]}...'")

            # Use the stored context if available, otherwise create a new one
            context = self._context if self._context is not None else OpenAILLMContext()
            
            # Try to enrich with calendar data
            was_calendar_query = await enrich_calendar_query(
                frame.text,
                context,
                db_path=self._db_path,
                allow_tables=self._allow_tables,
                ollama_url=self._ollama_url,
                model=self._model,
                default_limit=self._default_limit,
                push_frame_func=self.push_frame
            )
            
            if was_calendar_query:
                logger.info(f"🗓️ txt2sql: processed calendar query, enriched context")
        
        await self.push_frame(frame, direction)


__all__ = [
    "CALENDAR_DB_PATH",
    "ICAL_URL", 
    "DB_POLICY",
    "init_calendar_db_from_ical",
    "enrich_calendar_query",
    "Txt2SQLEnricher",
]
