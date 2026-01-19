#!/usr/bin/env python3
"""
Manual memory compaction utility for conversation database.

Usage:
    python compact_memory.py                    # Compact with default settings
    python compact_memory.py --keep 15          # Keep only 15 recent messages
    python compact_memory.py --days 3           # Clean up messages older than 3 days
    python compact_memory.py --stats            # Show current database stats
    python compact_memory.py --session <id>     # Compact specific session
"""

import argparse
import asyncio
from conversation_logger import ConversationLogger
from memory_compactor import MemoryCompactor


def show_stats(logger: ConversationLogger):
    """Show current database statistics."""
    sessions = logger.get_all_sessions()
    print(f"📊 Database Statistics:")
    print(f"   Total sessions: {len(sessions)}")
    
    total_messages = 0
    for session_id in sessions[:10]:  # Show first 10 sessions
        count = logger.get_session_message_count(session_id)
        total_messages += count
        print(f"   Session {session_id[:8]}...: {count} messages")
    
    if len(sessions) > 10:
        remaining_count = 0
        for session_id in sessions[10:]:
            remaining_count += logger.get_session_message_count(session_id)
        total_messages += remaining_count
        print(f"   ... and {len(sessions) - 10} more sessions: {remaining_count} messages")
    
    print(f"   Total messages: {total_messages}")


async def main():
    parser = argparse.ArgumentParser(description="Compact conversation memory database")
    parser.add_argument("--keep", type=int, default=20, 
                       help="Number of recent messages to keep per session (default: 20)")
    parser.add_argument("--days", type=int, default=7,
                       help="Remove messages older than this many days (default: 7)")
    parser.add_argument("--stats", action="store_true",
                       help="Show database statistics only")
    parser.add_argument("--session", type=str,
                       help="Compact specific session ID")
    parser.add_argument("--db", type=str, default="conversations.db",
                       help="Database path (default: conversations.db)")
    
    args = parser.parse_args()
    
    logger = ConversationLogger(args.db)
    compactor = MemoryCompactor(
        db_path=args.db,
        keep_recent_messages=args.keep,
        cleanup_days_old=args.days
    )
    
    if args.stats:
        show_stats(logger)
        return
    
    if args.session:
        print(f"🗜️ Compacting session {args.session}...")
        compactor.compact_session(args.session, args.keep)
        print("✅ Session compaction completed")
        return
    
    print(f"🧹 Starting memory compaction...")
    print(f"   Keeping {args.keep} recent messages per session")
    print(f"   Cleaning up messages older than {args.days} days")
    
    show_stats(logger)
    print()
    
    await compactor.compact_memory()
    
    print("\n📊 After compaction:")
    show_stats(logger)
    
    print("✅ Memory compaction completed!")


if __name__ == "__main__":
    asyncio.run(main())