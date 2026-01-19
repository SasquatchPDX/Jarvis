"""
Conversation logging system for the chatbot with SQLite storage.
"""

import sqlite3
import uuid
from datetime import datetime, timedelta
from typing import Optional
import os
from loguru import logger

class ConversationLogger:
    def __init__(self, db_path: str = None):
        if db_path is None:
            # Use data directory if it exists (Docker volume), otherwise current directory
            data_dir = os.path.join(os.path.dirname(__file__), "data")
            if os.path.isdir(data_dir):
                db_path = os.path.join(data_dir, "conversations.db")
            else:
                db_path = "conversations.db"
        self.db_path = db_path
        # Ensure parent directory exists (if there is one)
        parent_dir = os.path.dirname(os.path.abspath(self.db_path))
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        self.init_database()

    def init_database(self):
        """Initialize the SQLite database with the conversations table."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS conversations (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        session_id TEXT NOT NULL,
                        timestamp DATETIME NOT NULL,
                        speaker TEXT NOT NULL,
                        message_text TEXT NOT NULL,
                        created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                    )
                """)
                conn.execute("""
                    CREATE INDEX IF NOT EXISTS idx_session_id ON conversations(session_id)
                """)
                conn.execute("""
                    CREATE INDEX IF NOT EXISTS idx_timestamp ON conversations(timestamp)
                """)
                conn.commit()
                logger.info(f"Database initialized at {self.db_path}")
        except Exception as e:
            logger.error(f"Failed to initialize database: {e}")
            raise

    def generate_session_id(self) -> str:
        """Generate a new unique session ID."""
        return str(uuid.uuid4())

    def log_conversation(self, session_id: str, speaker: str, message_text: str, timestamp: Optional[datetime] = None):
        """
        Log a conversation message to the database.
        
        Args:
            session_id: Unique identifier for the conversation session
            speaker: Either 'user' or 'bot'
            message_text: The actual conversation text
            timestamp: When the message occurred (defaults to now)
        """
        if timestamp is None:
            timestamp = datetime.now()
            
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("""
                    INSERT INTO conversations (session_id, timestamp, speaker, message_text)
                    VALUES (?, ?, ?, ?)
                """, (session_id, timestamp, speaker, message_text))
                conn.commit()
                logger.debug(f"Logged {speaker} message for session {session_id}: {message_text[:50]}...")
        except Exception as e:
            logger.error(f"Failed to log conversation: {e}")

    def get_conversation_history(self, session_id: str, limit: Optional[int] = None) -> list:
        """
        Retrieve conversation history for a given session.
        
        Args:
            session_id: The session ID to retrieve
            limit: Maximum number of messages to return (most recent first)
            
        Returns:
            List of tuples (timestamp, speaker, message_text)
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                if limit:
                    cursor = conn.execute("""
                        SELECT timestamp, speaker, message_text 
                        FROM conversations 
                        WHERE session_id = ? 
                        ORDER BY timestamp DESC 
                        LIMIT ?
                    """, (session_id, limit))
                else:
                    cursor = conn.execute("""
                        SELECT timestamp, speaker, message_text 
                        FROM conversations 
                        WHERE session_id = ? 
                        ORDER BY timestamp ASC
                    """, (session_id,))
                
                return cursor.fetchall()
        except Exception as e:
            logger.error(f"Failed to retrieve conversation history: {e}")
            return []

    def get_recent_conversation_history(self, session_id: str, max_messages: int = 20) -> list:
        """
        Get recent conversation history with automatic compaction for performance.
        
        Args:
            session_id: The session ID to retrieve
            max_messages: Maximum number of recent messages to return
            
        Returns:
            List of tuples (timestamp, speaker, message_text) - most recent messages
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.execute("""
                    SELECT timestamp, speaker, message_text 
                    FROM conversations 
                    WHERE session_id = ? 
                    ORDER BY timestamp DESC 
                    LIMIT ?
                """, (session_id, max_messages))
                
                # Return in chronological order (oldest first)
                results = cursor.fetchall()
                return list(reversed(results))
        except Exception as e:
            logger.error(f"Failed to retrieve recent conversation history: {e}")
            return []

    def compact_old_conversations(self, days_old: int = 7, keep_recent: int = 10):
        """
        Compact old conversations by removing excessive old messages while keeping recent ones.
        
        Args:
            days_old: Remove messages older than this many days (except recent ones)
            keep_recent: Number of recent messages to keep per session
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                # Get sessions with old messages
                cutoff_date = datetime.now() - timedelta(days=days_old)
                
                # For each session, keep only the most recent messages if the session has old messages
                cursor = conn.execute("""
                    SELECT DISTINCT session_id 
                    FROM conversations 
                    WHERE timestamp < ?
                """, (cutoff_date,))
                
                old_sessions = [row[0] for row in cursor.fetchall()]
                
                for session_id in old_sessions:
                    # Get message count for this session
                    count_cursor = conn.execute("""
                        SELECT COUNT(*) FROM conversations WHERE session_id = ?
                    """, (session_id,))
                    message_count = count_cursor.fetchone()[0]
                    
                    # If session has more messages than we want to keep
                    if message_count > keep_recent:
                        # Delete old messages, keeping only the most recent ones
                        conn.execute("""
                            DELETE FROM conversations 
                            WHERE session_id = ? 
                            AND id NOT IN (
                                SELECT id FROM conversations 
                                WHERE session_id = ? 
                                ORDER BY timestamp DESC 
                                LIMIT ?
                            )
                        """, (session_id, session_id, keep_recent))
                
                conn.commit()
                deleted_count = conn.total_changes
                logger.info(f"Compacted conversations: removed {deleted_count} old messages from {len(old_sessions)} sessions")
                
        except Exception as e:
            logger.error(f"Failed to compact conversations: {e}")

    def get_session_message_count(self, session_id: str) -> int:
        """Get the total number of messages in a session."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.execute("""
                    SELECT COUNT(*) FROM conversations WHERE session_id = ?
                """, (session_id,))
                return cursor.fetchone()[0]
        except Exception as e:
            logger.error(f"Failed to get message count: {e}")
            return 0

    def cleanup_empty_sessions(self):
        """Remove sessions with no actual conversation messages (only system events)."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                # Find sessions that only have system messages
                cursor = conn.execute("""
                    SELECT session_id 
                    FROM conversations 
                    GROUP BY session_id 
                    HAVING COUNT(CASE WHEN speaker != 'system' THEN 1 END) = 0
                """)
                
                empty_sessions = [row[0] for row in cursor.fetchall()]
                
                for session_id in empty_sessions:
                    conn.execute("DELETE FROM conversations WHERE session_id = ?", (session_id,))
                
                conn.commit()
                logger.info(f"Cleaned up {len(empty_sessions)} empty sessions")
                
        except Exception as e:
            logger.error(f"Failed to cleanup empty sessions: {e}")

    def get_all_sessions(self) -> list:
        """
        Get all unique session IDs from the database.
        
        Returns:
            List of session IDs
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.execute("SELECT DISTINCT session_id FROM conversations ORDER BY created_at DESC")
                return [row[0] for row in cursor.fetchall()]
        except Exception as e:
            logger.error(f"Failed to retrieve sessions: {e}")
            return []

    def delete_session(self, session_id: str):
        """Delete all messages for a given session."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("DELETE FROM conversations WHERE session_id = ?", (session_id,))
                conn.commit()
                logger.info(f"Deleted session {session_id}")
        except Exception as e:
            logger.error(f"Failed to delete session: {e}")