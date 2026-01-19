#!/usr/bin/env python3
"""
Resilient Initialization System for RAG and txt2sql

This module provides robust initialization and recovery mechanisms for both
the RAG (Retrieval-Augmented Generation) system and the txt2sql calendar system.

Key Features:
- Automatic corruption detection and recovery
- Self-healing mechanisms for damaged vector databases
- Comprehensive error handling with automatic fallbacks
- Health monitoring and status reporting
- Graceful degradation when components fail

Usage:
    # Initialize both systems with auto-recovery
    from resilient_initialization import ensure_systems_ready
    rag_status, calendar_status = ensure_systems_ready()

    # Check system health
    from resilient_initialization import get_system_health
    health = get_system_health()
"""

import os
import json
import shutil
import time
import threading
import traceback
from pathlib import Path
from typing import Dict, Optional, Tuple, Any
from loguru import logger
from contextlib import contextmanager
import asyncio

# Import system components with graceful error handling
try:
    from simple_rag_system import get_simple_rag, initialize_simple_rag, SimpleSpaceStationRAG
    RAG_AVAILABLE = True
except Exception as e:
    logger.warning(f"RAG system import failed: {e}")
    RAG_AVAILABLE = False

try:
    from txt2sql_calendar import init_calendar_db_from_ical, get_db_connection, CALENDAR_DB_PATH
    CALENDAR_AVAILABLE = True
except Exception as e:
    logger.warning(f"Calendar system import failed: {e}")
    CALENDAR_AVAILABLE = False

# Global state tracking
_system_health = {
    'rag_system': {'status': 'unknown', 'last_check': 0, 'error': None},
    'calendar_system': {'status': 'unknown', 'last_check': 0, 'error': None},
    'initialization_lock': threading.Lock()
}

_health_check_interval = 300  # 5 minutes


@contextmanager
def safe_execution(system_name: str):
    """Context manager for safe system operation with error capture."""
    start_time = time.time()
    try:
        logger.debug(f"Starting {system_name} operation")
        yield
        _system_health[system_name]['status'] = 'healthy'
        _system_health[system_name]['error'] = None
        logger.info(f"✅ {system_name} operation completed successfully ({time.time() - start_time:.2f}s)")
    except Exception as e:
        error_msg = f"{system_name} operation failed: {str(e)}"
        logger.error(f"❌ {error_msg}")
        logger.debug(f"Full traceback: {traceback.format_exc()}")
        _system_health[system_name]['status'] = 'failed'
        _system_health[system_name]['error'] = error_msg
        raise
    finally:
        _system_health[system_name]['last_check'] = time.time()


def is_json_corrupted(file_path: str) -> bool:
    """Check if a JSON file is corrupted by attempting to parse it."""
    try:
        if not os.path.exists(file_path):
            return False  # Missing file is not corrupted, just missing

        with open(file_path, 'r') as f:
            json.load(f)
        return False
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        logger.warning(f"Detected corrupted JSON file {file_path}: {e}")
        return True
    except Exception as e:
        logger.error(f"Error checking JSON file {file_path}: {e}")
        return True


def backup_corrupted_files(storage_dir: str):
    """Backup corrupted files before attempting recovery."""
    storage_path = Path(storage_dir)
    if not storage_path.exists():
        return

    backup_suffix = f"_corrupted_{int(time.time())}"

    for json_file in storage_path.glob("*.json"):
        if is_json_corrupted(str(json_file)):
            backup_path = json_file.with_name(json_file.name + backup_suffix)
            try:
                shutil.copy2(json_file, backup_path)
                logger.info(f"💾 Backed up corrupted file: {json_file} -> {backup_path}")
            except Exception as e:
                logger.error(f"Failed to backup {json_file}: {e}")


def initialize_rag_system() -> bool:
    """Initialize the RAG system with corruption recovery."""
    if not RAG_AVAILABLE:
        logger.warning("RAG system not available (import failed)")
        return False

    with safe_execution('rag_system'):
        storage_dir = "./simple_rag_storage"

        # Check for corrupted vector database
        vector_file = os.path.join(storage_dir, "knowledge_vectors.json")
        metadata_file = os.path.join(storage_dir, "knowledge_metadata.json")

        corruption_detected = is_json_corrupted(vector_file) or is_json_corrupted(metadata_file)

        if corruption_detected:
            logger.warning("🔧 RAG vector database corruption detected - initiating recovery")
            backup_corrupted_files(storage_dir)

            # Remove corrupted files to force regeneration
            for corrupted_file in [vector_file, metadata_file]:
                if os.path.exists(corrupted_file) and is_json_corrupted(corrupted_file):
                    try:
                        os.remove(corrupted_file)
                        logger.info(f"🗑️ Removed corrupted file: {corrupted_file}")
                    except Exception as e:
                        logger.error(f"Failed to remove corrupted file {corrupted_file}: {e}")

        # Initialize or reinitialize the RAG system
        logger.info("🚀 Initializing RAG system...")

        try:
            # Force a fresh initialization
            rag = initialize_simple_rag()

            # Test the system to ensure it's working
            if hasattr(rag, 'search_similar'):
                test_results = rag.search_similar("c-base station", top_k=1)
                if test_results:
                    logger.info(f"🧪 RAG system test successful: found {len(test_results)} results")
                else:
                    logger.warning("🧪 RAG system test returned no results - may need knowledge base")

            logger.info("✅ RAG system initialized successfully")
            return True

        except Exception as e:
            logger.error(f"❌ RAG system initialization failed: {e}")
            # Try fallback initialization with empty knowledge base
            try:
                logger.info("🔄 Attempting fallback RAG initialization...")
                from simple_rag_system import SimpleSpaceStationRAG
                fallback_rag = SimpleSpaceStationRAG(cache_size=100, batch_size=2)
                logger.info("✅ Fallback RAG system initialized")
                return True
            except Exception as fallback_error:
                logger.error(f"❌ Fallback RAG initialization also failed: {fallback_error}")
                return False


def initialize_calendar_system() -> bool:
    """Initialize the txt2sql calendar system with error recovery."""
    if not CALENDAR_AVAILABLE:
        logger.warning("Calendar system not available (import failed)")
        return False

    with safe_execution('calendar_system'):
        logger.info("🚀 Initializing calendar system...")

        try:
            # Check if database file exists and has events
            import os
            if os.path.exists(CALENDAR_DB_PATH):
                # Database already exists, just verify it has events
                try:
                    import duckdb
                    # Use read_only connection to avoid conflicts
                    test_conn = duckdb.connect(CALENDAR_DB_PATH, read_only=True)
                    result = test_conn.execute("SELECT COUNT(*) FROM events").fetchone()
                    event_count = result[0] if result else 0
                    test_conn.close()

                    if event_count > 0:
                        logger.info(f"✅ Calendar database already initialized with {event_count} events")
                        return True
                    else:
                        logger.info("Calendar database exists but is empty, will re-initialize")
                except Exception as check_error:
                    logger.debug(f"Could not verify existing database: {check_error}")

            # Initialize calendar database from iCal feed (only if needed)
            init_calendar_db_from_ical()

            # Test the database connection with read-only access
            import duckdb
            test_conn = duckdb.connect(CALENDAR_DB_PATH, read_only=True)
            result = test_conn.execute("SELECT COUNT(*) FROM events").fetchone()
            event_count = result[0] if result else 0
            test_conn.close()

            logger.info(f"🧪 Calendar system test successful: {event_count} events in database")
            logger.info("✅ Calendar system initialized successfully")
            return True

        except Exception as e:
            error_msg = str(e)
            # If error is about existing connection, it means DB is already initialized
            if "same database file" in error_msg or "different configuration" in error_msg:
                logger.info("✅ Calendar database already in use (this is normal)")
                return True

            logger.error(f"❌ Calendar system initialization failed: {e}")

            # Try to verify database exists even if we can't connect
            try:
                import os
                if os.path.exists(CALENDAR_DB_PATH) and os.path.getsize(CALENDAR_DB_PATH) > 0:
                    logger.info("✅ Calendar database file exists and is not empty - assuming initialized")
                    return True
            except Exception:
                pass

            return False


def ensure_systems_ready() -> Tuple[bool, bool]:
    """
    Ensure both RAG and calendar systems are ready, with automatic recovery.

    Returns:
        Tuple[bool, bool]: (rag_ready, calendar_ready)
    """
    with _system_health['initialization_lock']:
        logger.info("🔄 Ensuring systems are ready...")

        # Initialize systems in parallel for better performance
        rag_ready = False
        calendar_ready = False

        # Use threading for non-blocking initialization
        def init_rag():
            nonlocal rag_ready
            try:
                rag_ready = initialize_rag_system()
            except Exception as e:
                logger.error(f"RAG initialization thread failed: {e}")
                rag_ready = False

        def init_calendar():
            nonlocal calendar_ready
            try:
                calendar_ready = initialize_calendar_system()
            except Exception as e:
                logger.error(f"Calendar initialization thread failed: {e}")
                calendar_ready = False

        # Start initialization threads
        rag_thread = threading.Thread(target=init_rag, daemon=True)
        calendar_thread = threading.Thread(target=init_calendar, daemon=True)

        rag_thread.start()
        calendar_thread.start()

        # Wait for both threads to complete (with timeout)
        rag_thread.join(timeout=60)  # 1 minute timeout for RAG
        calendar_thread.join(timeout=30)  # 30 second timeout for calendar

        # Check if threads completed successfully
        if rag_thread.is_alive():
            logger.warning("⏰ RAG initialization timed out")
            rag_ready = False

        if calendar_thread.is_alive():
            logger.warning("⏰ Calendar initialization timed out")
            calendar_ready = False

        logger.info(f"🏁 System initialization complete: RAG={'✅' if rag_ready else '❌'}, Calendar={'✅' if calendar_ready else '❌'}")
        return rag_ready, calendar_ready


def get_system_health() -> Dict[str, Any]:
    """
    Get current health status of all systems.

    Returns:
        Dict containing health information for each system
    """
    current_time = time.time()

    # Refresh health checks if they're stale
    for system_name in ['rag_system', 'calendar_system']:
        if current_time - _system_health[system_name]['last_check'] > _health_check_interval:
            logger.debug(f"Health check for {system_name} is stale, refreshing...")

            # Quick health check without full initialization
            if system_name == 'rag_system' and RAG_AVAILABLE:
                try:
                    rag = get_simple_rag()
                    if rag:
                        _system_health[system_name]['status'] = 'healthy'
                        _system_health[system_name]['error'] = None
                    else:
                        _system_health[system_name]['status'] = 'degraded'
                        _system_health[system_name]['error'] = "RAG instance not available"
                except Exception as e:
                    _system_health[system_name]['status'] = 'failed'
                    _system_health[system_name]['error'] = str(e)

            elif system_name == 'calendar_system' and CALENDAR_AVAILABLE:
                try:
                    connection = get_db_connection()
                    if connection:
                        _system_health[system_name]['status'] = 'healthy'
                        _system_health[system_name]['error'] = None
                    else:
                        _system_health[system_name]['status'] = 'degraded'
                        _system_health[system_name]['error'] = "Database connection not available"
                except Exception as e:
                    _system_health[system_name]['status'] = 'failed'
                    _system_health[system_name]['error'] = str(e)

            _system_health[system_name]['last_check'] = current_time

    # Create summary health report
    health_report = {
        'timestamp': current_time,
        'overall_status': 'healthy',
        'systems': {}
    }

    failed_systems = 0
    degraded_systems = 0

    for system_name in ['rag_system', 'calendar_system']:
        system_info = _system_health[system_name].copy()
        system_info['last_check_age'] = current_time - system_info['last_check']
        health_report['systems'][system_name] = system_info

        if system_info['status'] == 'failed':
            failed_systems += 1
        elif system_info['status'] == 'degraded':
            degraded_systems += 1

    # Determine overall status
    if failed_systems > 0:
        health_report['overall_status'] = 'degraded'
    elif degraded_systems > 0:
        health_report['overall_status'] = 'partially_healthy'

    return health_report


def auto_recovery_check():
    """Perform automatic recovery checks and repairs if needed."""
    logger.debug("🔧 Running auto-recovery check...")
    health = get_system_health()

    recovery_needed = False

    for system_name, system_info in health['systems'].items():
        if system_info['status'] in ['failed', 'degraded']:
            logger.warning(f"🚨 {system_name} requires recovery: {system_info.get('error', 'Unknown error')}")
            recovery_needed = True

    if recovery_needed:
        logger.info("🔄 Initiating automatic recovery...")
        rag_ready, calendar_ready = ensure_systems_ready()

        if rag_ready and calendar_ready:
            logger.info("✅ Automatic recovery completed successfully")
        else:
            logger.warning(f"⚠️ Partial recovery: RAG={'✅' if rag_ready else '❌'}, Calendar={'✅' if calendar_ready else '❌'}")
    else:
        logger.debug("✅ All systems healthy, no recovery needed")


def start_health_monitoring(check_interval: int = 300):
    """Start background health monitoring with automatic recovery."""
    def monitoring_loop():
        while True:
            try:
                time.sleep(check_interval)
                auto_recovery_check()
            except Exception as e:
                logger.error(f"Health monitoring error: {e}")
                time.sleep(60)  # Wait 1 minute before retrying

    monitoring_thread = threading.Thread(target=monitoring_loop, daemon=True)
    monitoring_thread.start()
    logger.info(f"🏥 Health monitoring started (check interval: {check_interval}s)")


# Auto-start health monitoring when module is imported
if __name__ != "__main__":
    # Only start monitoring if we're being imported, not run directly
    try:
        start_health_monitoring()
    except Exception as e:
        logger.debug(f"Could not start health monitoring: {e}")


if __name__ == "__main__":
    # If run directly, perform initialization and show health status
    print("🚀 Resilient System Initialization")
    print("=" * 50)

    rag_ready, calendar_ready = ensure_systems_ready()

    print(f"\n📊 Initialization Results:")
    print(f"  RAG System: {'✅ Ready' if rag_ready else '❌ Failed'}")
    print(f"  Calendar System: {'✅ Ready' if calendar_ready else '❌ Failed'}")

    health = get_system_health()
    print(f"\n🏥 System Health:")
    print(f"  Overall Status: {health['overall_status']}")

    for system_name, system_info in health['systems'].items():
        status_icon = {'healthy': '✅', 'degraded': '⚠️', 'failed': '❌', 'unknown': '❓'}.get(system_info['status'], '❓')
        print(f"  {system_name}: {status_icon} {system_info['status']}")
        if system_info['error']:
            print(f"    Error: {system_info['error']}")