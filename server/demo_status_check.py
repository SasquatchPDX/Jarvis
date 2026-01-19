#!/usr/bin/env python3
"""
Demo Status Check - Verify all systems are ready for demo
"""

import sys
from simple_rag_system import get_simple_rag
from txt2sql_calendar import get_db_connection
import requests

print("=" * 70)
print("🎬 DEMO READINESS CHECK")
print("=" * 70)
print()

# Check 1: RAG System
print("1️⃣  RAG System Check")
print("-" * 70)
try:
    rag = get_simple_rag()

    # Test search
    test_query = "What is Cassandra"
    results = rag.search_similar(test_query, top_k=2)

    if results and len(results) > 0:
        print(f"✅ RAG system ONLINE")
        print(f"   - Vector database loaded with vectors")
        print(f"   - Search test successful: '{test_query}'")
        print(f"   - Found {len(results)} relevant results:")
        for i, r in enumerate(results[:2], 1):
            print(f"      {i}. {r['source']} (score: {r['score']:.3f})")
        rag_status = True
    else:
        print("❌ RAG system loaded but search returned no results")
        rag_status = False
except Exception as e:
    print(f"❌ RAG system FAILED: {e}")
    rag_status = False
print()

# Check 2: Calendar System
print("2️⃣  Calendar System Check")
print("-" * 70)
try:
    conn = get_db_connection()
    if conn:
        result = conn.execute("SELECT COUNT(*) as count FROM events").fetchone()
        event_count = result[0] if result else 0
        print(f"✅ Calendar system ONLINE")
        print(f"   - Database connected")
        print(f"   - {event_count} events loaded")
        calendar_status = True
    else:
        print("❌ Calendar database connection failed")
        calendar_status = False
except Exception as e:
    print(f"❌ Calendar system FAILED: {e}")
    calendar_status = False
print()

# Check 3: Ollama/LLM
print("3️⃣  LLM System Check")
print("-" * 70)
try:
    response = requests.get("http://192.168.178.121:11434/api/tags", timeout=5)
    if response.status_code == 200:
        models = response.json().get('models', [])
        gpt_oss = [m for m in models if 'gpt-oss' in m['name']]
        if gpt_oss:
            print(f"✅ Ollama LLM ONLINE")
            print(f"   - Connected to http://192.168.178.121:11434")
            print(f"   - Found {len(gpt_oss)} gpt-oss model(s)")
            for model in gpt_oss:
                print(f"      • {model['name']}")
            llm_status = True
        else:
            print("⚠️  Ollama online but gpt-oss model not found")
            llm_status = False
    else:
        print(f"❌ Ollama returned status {response.status_code}")
        llm_status = False
except Exception as e:
    print(f"❌ LLM system FAILED: {e}")
    llm_status = False
print()

# Check 4: Bot WebRTC Server
print("4️⃣  Bot WebRTC Server Check")
print("-" * 70)
try:
    response = requests.get("http://localhost:7860/health", timeout=2)
    bot_running = True
except:
    # Try to check if port is open
    import socket
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        result = sock.connect_ex(('localhost', 7860))
        if result == 0:
            print(f"✅ Bot server LISTENING on port 7860")
            bot_running = True
        else:
            print(f"❌ Bot server NOT listening on port 7860")
            bot_running = False
    except Exception as e:
        print(f"❌ Cannot check bot server: {e}")
        bot_running = False
    finally:
        sock.close()
print()

# Overall Status
print("=" * 70)
print("📊 OVERALL DEMO READINESS")
print("=" * 70)

all_systems = [
    ("RAG System", rag_status),
    ("Calendar System", calendar_status),
    ("LLM (Ollama)", llm_status),
    ("Bot Server", bot_running)
]

passed = sum(1 for _, status in all_systems if status)
total = len(all_systems)

for system, status in all_systems:
    icon = "✅" if status else "❌"
    print(f"{icon} {system}")

print()
if passed == total:
    print("🎉 ALL SYSTEMS READY FOR DEMO! 🎉")
    sys.exit(0)
else:
    print(f"⚠️  {total - passed}/{total} systems need attention")
    sys.exit(1)
