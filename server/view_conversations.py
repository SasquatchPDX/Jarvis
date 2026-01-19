#!/usr/bin/env python3
"""
Utility script to view conversation logs from the SQLite database.
"""

import argparse
import sys
from datetime import datetime
from conversation_logger import ConversationLogger

def format_timestamp(timestamp_str):
    """Format timestamp for better readability."""
    try:
        dt = datetime.fromisoformat(timestamp_str.replace('Z', '+00:00'))
        return dt.strftime('%Y-%m-%d %H:%M:%S')
    except:
        return timestamp_str

def list_sessions(logger):
    """List all available conversation sessions."""
    sessions = logger.get_all_sessions()
    
    if not sessions:
        print("No conversation sessions found.")
        return
    
    print(f"Found {len(sessions)} session(s):")
    print("-" * 50)
    
    for session_id in sessions:
        history = logger.get_conversation_history(session_id, limit=1)
        if history:
            first_message = history[0]
            timestamp = format_timestamp(first_message[0])
            print(f"Session ID: {session_id}")
            print(f"Started: {timestamp}")
            print()

def view_session(logger, session_id, limit=None):
    """View conversation history for a specific session."""
    history = logger.get_conversation_history(session_id, limit=limit)
    
    if not history:
        print(f"No conversation history found for session {session_id}")
        return
    
    print(f"Conversation History for Session: {session_id}")
    print("=" * 70)
    print()
    
    for timestamp_str, speaker, message in history:
        timestamp = format_timestamp(timestamp_str)
        speaker_label = f"[{speaker.upper()}]".ljust(8)
        print(f"{timestamp} {speaker_label}: {message}")
    
    print()
    print(f"Total messages: {len(history)}")

def search_conversations(logger, search_term):
    """Search for conversations containing a specific term."""
    sessions = logger.get_all_sessions()
    found = False
    
    for session_id in sessions:
        history = logger.get_conversation_history(session_id)
        matching_messages = [(ts, speaker, msg) for ts, speaker, msg in history 
                           if search_term.lower() in msg.lower()]
        
        if matching_messages:
            found = True
            print(f"Session: {session_id}")
            print("-" * 40)
            
            for timestamp_str, speaker, message in matching_messages:
                timestamp = format_timestamp(timestamp_str)
                speaker_label = f"[{speaker.upper()}]".ljust(8)
                # Highlight the search term
                highlighted_message = message.replace(
                    search_term, f"**{search_term}**"
                )
                print(f"{timestamp} {speaker_label}: {highlighted_message}")
            print()
    
    if not found:
        print(f"No conversations found containing '{search_term}'")

def main():
    parser = argparse.ArgumentParser(
        description="View conversation logs from the chatbot"
    )
    parser.add_argument(
        "--db-path", 
        default="conversations.db",
        help="Path to the SQLite database file"
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # List sessions command
    list_parser = subparsers.add_parser('list', help='List all conversation sessions')
    
    # View session command
    view_parser = subparsers.add_parser('view', help='View a specific conversation session')
    view_parser.add_argument('session_id', help='Session ID to view')
    view_parser.add_argument('--limit', type=int, help='Limit number of messages to display')
    
    # Search command
    search_parser = subparsers.add_parser('search', help='Search conversations for a term')
    search_parser.add_argument('term', help='Search term')
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    try:
        logger = ConversationLogger(args.db_path)
    except Exception as e:
        print(f"Error accessing database: {e}")
        sys.exit(1)
    
    if args.command == 'list':
        list_sessions(logger)
    elif args.command == 'view':
        view_session(logger, args.session_id, args.limit)
    elif args.command == 'search':
        search_conversations(logger, args.term)

if __name__ == "__main__":
    main()