"""
Conversation memory compaction service to prevent performance degradation.

Runs periodic cleanup of old conversation data while preserving recent context.
"""

import asyncio
import threading
from datetime import datetime, timedelta
from typing import Optional

from loguru import logger
from conversation_logger import ConversationLogger


class MemoryCompactor:
    """
    Background service to compact conversation memory and prevent performance issues.
    """
    
    def __init__(
        self, 
        db_path: str = "conversations.db",
        compact_interval_hours: int = 6,
        keep_recent_messages: int = 20,
        cleanup_days_old: int = 7
    ):
        self.conversation_logger = ConversationLogger(db_path)
        self.compact_interval_hours = compact_interval_hours
        self.keep_recent_messages = keep_recent_messages
        self.cleanup_days_old = cleanup_days_old
        self._running = False
        self._task: Optional[asyncio.Task] = None
        self._thread: Optional[threading.Thread] = None
        
        logger.info(f"MemoryCompactor initialized: compact every {compact_interval_hours}h, "
                   f"keep {keep_recent_messages} recent messages, cleanup {cleanup_days_old}d+ old")

    def start_background_compaction(self):
        """Start background compaction in a separate thread."""
        if self._running:
            logger.warning("MemoryCompactor already running")
            return
            
        self._running = True
        self._thread = threading.Thread(target=self._run_compaction_loop, daemon=True)
        self._thread.start()
        logger.info("🧹 MemoryCompactor background thread started")

    def stop_background_compaction(self):
        """Stop background compaction."""
        self._running = False
        if self._task:
            self._task.cancel()
        if self._thread:
            self._thread.join(timeout=5)
        logger.info("🛑 MemoryCompactor stopped")

    def _run_compaction_loop(self):
        """Run the compaction loop in a separate thread."""
        try:
            # Create new event loop for this thread
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            
            # Run the async compaction loop
            loop.run_until_complete(self._async_compaction_loop())
        except Exception as e:
            logger.error(f"MemoryCompactor thread error: {e}")
        finally:
            try:
                loop.close()
            except:
                pass

    async def _async_compaction_loop(self):
        """Async loop for periodic compaction."""
        interval_seconds = self.compact_interval_hours * 3600
        
        while self._running:
            try:
                # Wait for the next compaction interval
                await asyncio.sleep(interval_seconds)
                
                if not self._running:
                    break
                    
                # Perform compaction
                await self.compact_memory()
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Compaction loop error: {e}")
                # Continue running despite errors
                await asyncio.sleep(60)  # Wait 1 minute before retry

    async def compact_memory(self):
        """Perform memory compaction synchronously."""
        try:
            logger.info("🧹 Starting conversation memory compaction...")
            
            # Run compaction in thread pool to avoid blocking
            loop = asyncio.get_event_loop()
            
            # Compact old conversations
            await loop.run_in_executor(
                None, 
                self.conversation_logger.compact_old_conversations,
                self.cleanup_days_old,
                self.keep_recent_messages
            )
            
            # Clean up empty sessions
            await loop.run_in_executor(
                None,
                self.conversation_logger.cleanup_empty_sessions
            )
            
            # Get some stats
            sessions = await loop.run_in_executor(
                None,
                self.conversation_logger.get_all_sessions
            )
            
            logger.info(f"✅ Memory compaction completed. Active sessions: {len(sessions)}")
            
        except Exception as e:
            logger.error(f"Memory compaction failed: {e}")

    def compact_session(self, session_id: str, keep_recent: Optional[int] = None):
        """Compact a specific session manually."""
        keep_recent = keep_recent or self.keep_recent_messages
        
        try:
            message_count = self.conversation_logger.get_session_message_count(session_id)
            
            if message_count <= keep_recent:
                logger.debug(f"Session {session_id} has {message_count} messages, no compaction needed")
                return
                
            # Get recent messages
            recent_messages = self.conversation_logger.get_recent_conversation_history(
                session_id, keep_recent
            )
            
            # Delete the session and re-add recent messages
            self.conversation_logger.delete_session(session_id)
            
            for timestamp, speaker, message_text in recent_messages:
                self.conversation_logger.log_conversation(
                    session_id, speaker, message_text, timestamp
                )
            
            logger.info(f"🗜️ Compacted session {session_id}: {message_count} → {len(recent_messages)} messages")
            
        except Exception as e:
            logger.error(f"Failed to compact session {session_id}: {e}")


# Global instance for easy access
_memory_compactor: Optional[MemoryCompactor] = None


def get_memory_compactor(
    db_path: str = "conversations.db",
    compact_interval_hours: int = 6,
    keep_recent_messages: int = 20,
    cleanup_days_old: int = 7
) -> MemoryCompactor:
    """Get or create the global memory compactor instance."""
    global _memory_compactor
    
    if _memory_compactor is None:
        _memory_compactor = MemoryCompactor(
            db_path=db_path,
            compact_interval_hours=compact_interval_hours,
            keep_recent_messages=keep_recent_messages,
            cleanup_days_old=cleanup_days_old
        )
    
    return _memory_compactor


def start_memory_compaction(**kwargs):
    """Start background memory compaction with the given parameters."""
    compactor = get_memory_compactor(**kwargs)
    compactor.start_background_compaction()
    return compactor


def stop_memory_compaction():
    """Stop background memory compaction."""
    global _memory_compactor
    if _memory_compactor:
        _memory_compactor.stop_background_compaction()