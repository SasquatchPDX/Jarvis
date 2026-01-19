"""
Daily calendar refresh scheduler for c-base space station.
Reloads the iCal file every day at 8am Berlin time.
"""

import threading
import time
from datetime import datetime, timedelta
import pytz
from loguru import logger
from typing import Callable, Optional


class CalendarScheduler:
    """Scheduler that reloads calendar daily at 8am Berlin time."""

    def __init__(self, reload_callback: Callable[[], bool]):
        """
        Initialize the scheduler.

        Args:
            reload_callback: Function to call to reload the calendar (should return True on success)
        """
        self.reload_callback = reload_callback
        self.berlin_tz = pytz.timezone("Europe/Berlin")
        self._scheduler_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._running = False
        self._last_reload_date: Optional[datetime] = None

    def start(self):
        """Start the daily scheduler in a background thread."""
        if self._running:
            logger.warning("Calendar scheduler is already running")
            return

        self._running = True
        self._stop_event.clear()
        self._scheduler_thread = threading.Thread(
            target=self._scheduler_loop,
            daemon=True,
            name="CalendarScheduler"
        )
        self._scheduler_thread.start()
        logger.info("📅 Calendar scheduler started - will reload daily at 8:00 AM Berlin time")

    def stop(self):
        """Stop the scheduler."""
        if not self._running:
            return

        logger.info("Stopping calendar scheduler...")
        self._running = False
        self._stop_event.set()

        if self._scheduler_thread:
            self._scheduler_thread.join(timeout=5)

        logger.info("📅 Calendar scheduler stopped")

    def _get_berlin_now(self) -> datetime:
        """Get current time in Berlin timezone."""
        return datetime.now(self.berlin_tz)

    def _get_next_reload_time(self) -> datetime:
        """Calculate the next 8am reload time in Berlin timezone."""
        now = self._get_berlin_now()

        # Start with today at 8am
        next_reload = now.replace(hour=8, minute=0, second=0, microsecond=0)

        # If we've passed 8am today, schedule for tomorrow
        if now >= next_reload:
            next_reload = next_reload + timedelta(days=1)

        return next_reload

    def _should_reload_now(self) -> bool:
        """Check if we should reload the calendar now."""
        now = self._get_berlin_now()

        # Check if it's 8am (within a 5-minute window to avoid missing it)
        is_reload_time = (
            now.hour == 8 and
            now.minute < 5
        )

        if not is_reload_time:
            return False

        # Check if we've already reloaded today
        if self._last_reload_date:
            # If we reloaded today, don't reload again
            if self._last_reload_date.date() == now.date():
                return False

        return True

    def _scheduler_loop(self):
        """Main scheduler loop - runs in background thread."""
        logger.info("Calendar scheduler loop started")

        while self._running and not self._stop_event.is_set():
            try:
                if self._should_reload_now():
                    logger.info("🔄 Daily calendar reload triggered at 8:00 AM")

                    try:
                        success = self.reload_callback()

                        if success:
                            self._last_reload_date = self._get_berlin_now()
                            logger.info(f"✅ Calendar reloaded successfully at {self._last_reload_date.strftime('%Y-%m-%d %H:%M:%S %Z')}")
                        else:
                            logger.error("❌ Calendar reload failed")

                    except Exception as e:
                        logger.error(f"❌ Error during calendar reload: {e}")

                # Calculate time until next check (check every minute)
                # This ensures we don't miss the 8am window
                self._stop_event.wait(timeout=60)

            except Exception as e:
                logger.error(f"Error in scheduler loop: {e}")
                # Wait a bit before retrying
                self._stop_event.wait(timeout=60)

        logger.info("Calendar scheduler loop ended")

    def get_next_reload_time_str(self) -> str:
        """Get a human-readable string of when the next reload will occur."""
        next_reload = self._get_next_reload_time()
        return next_reload.strftime("%Y-%m-%d %H:%M:%S %Z")

    def get_last_reload_time_str(self) -> str:
        """Get a human-readable string of when the last reload occurred."""
        if self._last_reload_date:
            return self._last_reload_date.strftime("%Y-%m-%d %H:%M:%S %Z")
        return "Never (initial load at startup)"

    def force_reload(self) -> bool:
        """
        Manually trigger a calendar reload (useful for testing).

        Returns:
            True if reload succeeded, False otherwise
        """
        logger.info("🔄 Manual calendar reload triggered")

        try:
            success = self.reload_callback()

            if success:
                self._last_reload_date = self._get_berlin_now()
                logger.info(f"✅ Manual calendar reload successful at {self._last_reload_date.strftime('%Y-%m-%d %H:%M:%S %Z')}")
            else:
                logger.error("❌ Manual calendar reload failed")

            return success

        except Exception as e:
            logger.error(f"❌ Error during manual calendar reload: {e}")
            return False


# Global scheduler instance
_calendar_scheduler: Optional[CalendarScheduler] = None


def get_calendar_scheduler() -> Optional[CalendarScheduler]:
    """Get the global calendar scheduler instance."""
    return _calendar_scheduler


def start_calendar_scheduler(reload_callback: Callable[[], bool]) -> CalendarScheduler:
    """
    Start the global calendar scheduler.

    Args:
        reload_callback: Function to call to reload the calendar

    Returns:
        The CalendarScheduler instance
    """
    global _calendar_scheduler

    if _calendar_scheduler is not None:
        logger.warning("Calendar scheduler already exists, stopping old one...")
        _calendar_scheduler.stop()

    _calendar_scheduler = CalendarScheduler(reload_callback)
    _calendar_scheduler.start()

    return _calendar_scheduler


def stop_calendar_scheduler():
    """Stop the global calendar scheduler."""
    global _calendar_scheduler

    if _calendar_scheduler:
        _calendar_scheduler.stop()
        _calendar_scheduler = None
