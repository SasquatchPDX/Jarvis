# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## ⚠️ CRITICAL - DO NOT MODIFY THESE ⚠️

**Before making ANY changes to text display, spacing, or greetings, read the "RECURRING ISSUES" section in Troubleshooting below. These problems have been solved multiple times - do not break the working solutions.**

**Quick Reference - DO NOT CHANGE:**
1. **Client event listener** (`MessagesPanel.tsx` ~117): MUST use `RTVIEvent.BotLlmText` (not BotTtsText)
2. **Token processing** (`MessagesPanel.tsx` ~122): MUST NOT use `.trim()` on individual tokens
3. **Chunk rendering** (`MessagesPanel.tsx` ~242): MUST NOT add spaces between chunks
4. **Server pipeline** (`bot.py` ~784, ~818): MUST keep `text_first_processor` in pipeline
5. **Introduction trigger** (`bot.py` ~1017): MUST send empty TranscriptionFrame to trigger greeting

**If text display, spacing, or greetings are broken, check the Troubleshooting section below for the root cause and solution.**

---

## Project Overview

This is a c-base space station voice AI chatbot featuring "Cassandra", an AI with a grumpy but helpful personality. The system combines:
- **Real-time voice interaction** via Pipecat framework and WebRTC
- **Local LLM processing** using Ollama with gpt-oss:20b model  
- **Multilingual RAG system** with vector search and translation
- **Calendar integration** with natural language to SQL queries
- **React frontend** with sci-fi terminal interface

The bot serves as the AI interface for a space station, providing crew members with technical information, emergency procedures, and calendar/event management.

## Development Commands

### Server Setup & Running
```bash
# Initial setup
cd server
python3.12 -m venv venv  # or reuse existing venv in project root
source venv/bin/activate
pip install -r requirements.txt

# Install additional dependencies for RAG & txt2sql
pip install duckdb requests icalendar pytz python-dateutil pandas nano-vectordb PyPDF2 markdown

# 🛡️ BULLETPROOF DEMO SOLUTION 🛡️
# After comprehensive crash analysis, this is the DEFINITIVE solution for all crash patterns:

# PRODUCTION-READY: Bulletproof startup with comprehensive crash prevention
./start_BULLETPROOF.sh

# ⚠️ CRITICAL: Process Management Rules ⚠️
# ALWAYS kill ALL test instances after testing is completed
# ONLY ONE server instance should ever be running at a time
# Use these commands to ensure clean state:
pkill -9 -f "python.*bot" && pkill -9 -f "api_server" && pkill -9 -f "start_" && pkill -9 -f "npm run dev"
lsof -ti:7860,5001,9001,9002,9003 | xargs -r kill -9

# This provides COMPLETE crash prevention for ALL identified patterns:
# ✅ Metal/GPU crash prevention (failed assertion _status < MTLCommandBufferStatusCommitted)
# ✅ Context aggregator bug fixes ('NoneType' object has no attribute 'user')
# ✅ Semaphore leak prevention (resource_tracker warnings)
# ✅ macOS timeout compatibility (GNU timeout not available)
# ✅ 3-tier fallback system (main → pipecat → simple bot)
# ✅ Comprehensive environment hardening
# ✅ Intelligent process cleanup and port management
# ✅ Real-time crash detection with automatic recovery

# KEY CRASH FIXES IMPLEMENTED:
# - Balanced GPU/Metal configuration: GPU enabled with safeguards, Metal crash detection in kokoro_tts.py
# - Environment variables allow GPU usage but with fallback protection (PYTORCH_ENABLE_MPS_FALLBACK=1)
# - Kokoro TTS uses GPU when possible, gracefully falls back to CPU on Metal errors
# - Whisper STT can be disabled via DISABLE_MLX_WHISPER=1 for stability (currently CPU-only)
# - Fixed OpenAILLMContext initialization in bot_resilient.py
# - Enhanced multiprocessing cleanup in bot.py
# - Surgical process/port cleanup preventing conflicts
# - 90-second monitoring accommodating calendar loading time

# DEPRECATED - DO NOT USE THESE SCRIPTS (they have known crash patterns):
# ❌ start_demo_reliable.sh (has Metal crashes and timeout issues)
# ❌ start_ZERO_crashes.sh (incomplete crash prevention)
# ❌ start_bot_clean.sh (context aggregator bug)

# EMERGENCY FALLBACK CHAIN (if primary fails):
# 1. Basic Pipecat runner
python -m pipecat.runner.run --transport webrtc --host 0.0.0.0 --port 7860
# 2. Simple bot (if exists)
python bot_simple.py
# 3. Manual recovery
pkill -9 -f "python.*bot" && lsof -ti:7860 | xargs -r kill -9 && sleep 3

# Start API server for LLM provider switching (port 5001)
python api_server.py
```

### Client Setup & Running
```bash
cd client
npm install

# ⚠️ ALWAYS use port 9002 for consistency
npm run dev -- --port 9002     # Development server (MUST use port 9002)
npm run build                   # Production build
npm run preview                 # Preview production build

# ⚠️ CRITICAL: Always verify only ONE client instance is running
# Check before starting: lsof -i :9002
# Kill existing clients: pkill -9 -f "npm run dev"
```

### RAG System Management
```bash
# Re-initialize RAG embeddings (includes both knowledge_base/ and knowledge_base_translated/)
python -c "from simple_rag_system import initialize_simple_rag; initialize_simple_rag()"

# Test RAG functionality
python -c "from simple_rag_system import get_simple_rag; rag = get_simple_rag(); print(rag.search_similar('c-base station', top_k=3))"

# Add new knowledge documents
python add_knowledge.py new_document.txt

# Translation testing
python test_translation.py
python quick_translation_test.py
```

### Calendar/Database Management
```bash
# Initialize calendar database from c-base iCal feed
python -c "from txt2sql_calendar import init_calendar_db_from_ical; init_calendar_db_from_ical()"

# Test calendar queries
python test_calendar_fix.py
```

**Calendar System Best Practices:**
- **Host names are stored in lowercase** - All `pate` (host) fields are normalized to lowercase during ingestion
- **Case-insensitive searches** - SQL uses `LOWER(pate) LIKE '%searchterm%'` for host searches
- **LLM-based name extraction** - Replaced hardcoded regex with LLM extraction for flexibility:
  - **Host queries**: LLM extracts host name from any natural phrasing ("events where Alice hosts", "what's Bob organizing", etc.)
  - **User queries**: LLM analyzes conversation history to identify username from any introduction pattern
  - Handles typos, informal language, creative phrasings without code changes
  - Extracts username from both user messages ("my name is X") and bot acknowledgments ("Fine, X—what can I do?")
- **Immediate canned responses** - Calendar queries trigger instant personality responses while SQL executes
- **Fast pattern matching** - Common queries (today, tomorrow, upcoming, specific events) use pre-built SQL patterns for <100ms response times
- **Flexible fallback** - If LLM extraction fails, falls back to returning all hosted events

## Architecture Overview

### Core System Architecture
```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   React Client  │    │  Voice Bot Core  │    │  Knowledge APIs │
│   (port 9002)   │◄──►│   (port 7860)    │◄──►│   (port 5001)   │
└─────────────────┘    └──────────────────┘    └─────────────────┘
                              │
                         ┌────▼────┐
                         │ Ollama  │
                         │(11434)  │
                         └─────────┘
```

### Voice Processing Pipeline (Pipecat)
```
Audio Input → STT (Whisper/CPU) → RAGContextProcessor → LLMContextAggregator →
LLM (gpt-oss) → TTS (Kokoro GPU/fallback) → Audio Output
```

Key pipeline components:
- **RAGContextProcessor**: Enhances queries with relevant knowledge base context
- **Txt2SQLEnricher**: Processes calendar-related queries with database lookups  
- **ConversationLogger**: Logs all interactions to SQLite database
- **MultilingualProcessor**: Handles translation and multilingual responses

### Data Storage Architecture

**Vector Database (RAG)**
- `simple_rag_storage/knowledge_vectors.json` - Vector embeddings (957 chunks)
- `simple_rag_storage/knowledge_metadata.json` - Document metadata
- Uses nano-vectordb for local vector similarity search

**Knowledge Base Sources**
- `knowledge_base/` - Original documents (German/mixed languages)  
- `knowledge_base_translated/` - English translations
- Supports .txt, .md, .pdf file formats

**Calendar Database**
- `calendar.duckdb` - DuckDB database with c-base events from iCal feed
- Automatically refreshed from https://c-base.org/calendar/events.ics
- Supports natural language to SQL conversion

**Conversation Storage**  
- `conversations.db` - SQLite database with full conversation logs
- Tracks user interactions, response times, model performance

## Key Components

### Server Components

**bot.py** - Main voice bot entry point
- Initializes Pipecat pipeline with WebRTC transport
- Configures RAG, translation, and calendar processors
- Handles cleanup and resource management for multiprocessing

**simple_rag_system.py** - Core RAG implementation  
- Vector similarity search using Ollama embeddings (nomic-embed-text)
- Automatic document chunking and indexing
- Supports both English and multilingual content via translation

**txt2sql_calendar.py** - Calendar integration
- Downloads and parses c-base iCal events into DuckDB
- Converts natural language queries to SQL 
- Provides event context for LLM responses

**api_server.py** - REST API for client communication
- LLM provider switching (Ollama/OpenAI/GPT5)
- Runs on port 5001 (avoiding macOS AirPlay conflicts)

**translation_service.py** - Multilingual support
- Language detection and translation via LLM
- Supports 10+ languages with system TTS voices

### Client Components

**React/TypeScript SPA with Pipecat integration**
- WebRTC audio handling via @pipecat-ai/small-webrtc-transport
- Sci-fi terminal UI theme with real-time status indicators
- LLM provider selection dropdown integrated with connection controls
- **Boot sequence with startup sound** - Plays "Joi Startup.mp3" on page load
- **Text display timing**: Listens for `BotLlmText` events (not `BotTtsText`) to show text immediately as LLM generates it, before TTS processing

**⚠️ CRITICAL - Startup Sound Requirements:**
- **File location**: `client/public/sounds/startup/Joi Startup.mp3` (MUST exist)
- **File size**: ~62KB MP3 audio file
- **Implementation**: `BootSequence.tsx` component handles playback
- **Browser behavior**: Sound plays on first user interaction (click/keypress) due to browser autoplay policies
- **DO NOT DELETE** this file or remove the BootSequence component - it's a core UX feature
- The sound is played at 50% volume and attempts playback on component mount, then on any user interaction until successful

**⚠️ CRITICAL - Message Text Spacing Implementation:**
- **File**: `client/src/components/MessagesPanel.tsx` (lines ~115-150)
- **How it works**: LLM tokens arrive individually via `BotLlmText` events with spacing embedded in the tokens themselves
- **Critical rules**:
  - **DO NOT trim()** individual tokens - this strips the spacing (e.g., `" world".trim()` becomes `"world"` losing the space)
  - **DO NOT** add spaces between chunks - tokens already have spacing (e.g., `" world"` includes leading space)
  - Remove language tags with `.replace(/\([a-z]{2}\)/g, '')` but don't trim afterwards
- **Implementation**:
  ```tsx
  // Processing each token (DON'T trim!)
  const cleanBotText = data.text.replace(/\([a-z]{2}\)/g, '');

  // Rendering chunks (no spaces between)
  {message.chunks.map((chunk, index) => (
    <span key={chunk.id}>{chunk.text}</span>
  ))}
  ```
- LLM tokenizer embeds spacing in tokens - just concatenate them directly

## Configuration Notes

### Port Configuration
- **Client dev server**: 9002 (MANDATORY - always use --port 9002 flag)
- **Voice bot WebRTC**: 7860
- **API server**: 5001 (changed from 5000 to avoid macOS AirPlay conflict)
- **Ollama**: 11434 (default)

⚠️ **CRITICAL**: Never allow Vite to auto-select ports. Always explicitly use port 9002 for client to ensure consistency and prevent multiple instances running on different ports.

### LLM Models
- **Primary**: gpt-oss:20b (chat completions + RAG responses)
- **Embeddings**: nomic-embed-text (768-dimensional vectors)  
- **Translation**: gpt-oss:20b (can be switched to qwen2.5:7b for better multilingual)

### Environment Variables
Set in bot.py for macOS compatibility:
- `PYTORCH_ENABLE_MPS_FALLBACK=1` - GPU fallback handling
- `MULTIPROCESSING_START_METHOD=spawn` - Prevents semaphore leaks
- `OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES` - macOS multiprocessing fix

## Troubleshooting

### ⚠️ RECURRING ISSUES - READ THIS FIRST ⚠️

**These issues have been solved multiple times. DO NOT change the solutions without understanding the full context.**

#### 1. Text Display Timing & Lag Issues

**Problem**: Several-second lag between when bot starts speaking and when text appears in UI

**Root Cause**: Client was listening for `BotTtsText` events (which fire AFTER TTS processes text) instead of `BotLlmText` events (which fire immediately when LLM generates text)

**Solution (CURRENT & WORKING)**:
- Client listens to `RTVIEvent.BotLlmText` in `MessagesPanel.tsx` line ~117
- This shows text instantly as LLM generates it, before TTS processing
- **DO NOT** change back to `BotTtsText` - that reintroduces the lag

**Critical Architecture Notes**:
- `text_first_processor` MUST stay in the server pipeline (bot.py lines ~784, ~818)
- Even though it seems redundant (RTVIProcessor also emits events), removing it breaks frame flow
- DO NOT remove `text_first_processor` - this breaks bot responsiveness

---

#### 2. Text Spacing Issues

**Problem**: Text appears with incorrect spacing - either no spaces at all ("Hello,I'mCassandra") or extra spaces within words ("bask ing", "C assandra")

**Root Cause**: Misunderstanding how LLM tokens work
- LLM tokens include their own spacing (e.g., " world" has leading space)
- `.trim()` on individual tokens strips this spacing → no spaces
- Adding spaces between chunks creates extra spaces within words

**Solution (CURRENT & WORKING)**:
```tsx
// In MessagesPanel.tsx ~122 - DON'T trim individual tokens!
const cleanBotText = data.text.replace(/\([a-z]{2}\)/g, '');  // Remove language tags, NO .trim()

// In rendering ~242 - DON'T add spaces between chunks!
{message.chunks.map((chunk, index) => (
  <span key={chunk.id}>{chunk.text}</span>  // Just concatenate directly
))}
```

**Critical Rules**:
- **DO NOT** add `.trim()` to individual LLM tokens - strips spacing
- **DO NOT** add spaces between chunks - tokens already have spacing
- **DO** remove language tags with `.replace(/\([a-z]{2}\)/g, '')`
- Just concatenate tokens directly - LLM tokenizer handles spacing

---

#### 3. Greeting/Introduction Issues

**Problem**: Either duplicate greetings (bot introduces itself twice) or no greeting at all (complete silence after startup)

**Evolution of this issue**:
1. Original: Hardcoded TTSTextFrame greeting → worked but didn't show in UI
2. Removed hardcoded greeting → bot went completely silent (no trigger for LLM)
3. Current: Empty TranscriptionFrame triggers LLM introduction

**Solution (CURRENT & WORKING)**:
- Bot sends empty `TranscriptionFrame` after initialization (bot.py line ~1017)
- This triggers LLM to respond according to SYSTEM_INSTRUCTION
- LLM generates introduction that goes through normal pipeline
- Introduction appears in UI (BotLlmText) and is spoken (TTS)
- **DO NOT** add hardcoded greetings - causes duplicates
- **DO NOT** remove the TranscriptionFrame trigger - causes silence

**Code location**: `server/bot.py` lines ~1011-1021 in `on_client_connected` handler

---

### Common Issues

**🚨 CRITICAL: Bot Crashes (Metal/GPU/Context Errors)**
- **Root cause**: Metal GPU command buffer assertions in MLX libraries (Kokoro TTS, Whisper STT)
- **Solution**: Use `./start_BULLETPROOF.sh` ONLY - uses balanced GPU configuration with safeguards
- **Current config**: Kokoro TTS uses GPU with Metal crash detection, Whisper uses CPU-only for stability
- **DO NOT USE**: `start_demo_reliable.sh`, `start_ZERO_crashes.sh`, `start_bot_clean.sh`
- **Emergency**: If bulletproof script fails, use fallback chain documented above
- **GPU control**: Set `DISABLE_KOKORO_TTS=1` to force CPU-only TTS if needed

**Port Conflicts**
- macOS AirPlay uses port 5000 - API server moved to 5001
- Check `client/src/components/LLMProviderSelector.tsx` for correct API endpoint

**Port 7860 "Address Already in Use" Errors**
- **Bulletproof solution**: The new startup script handles this automatically
- **Manual fix**:
  ```bash
  # Comprehensive cleanup (handled by bulletproof script)
  pkill -9 -f "python.*bot" && lsof -ti:7860 | xargs -r kill -9 && sleep 3
  ./start_BULLETPROOF.sh
  ```

**RAG System Issues**  
- Corrupted vector DB: Delete `simple_rag_storage/*.json` and re-initialize
- Missing embeddings: Run `initialize_simple_rag()` to rebuild vector index
- Poor search results: Check if both `knowledge_base/` and `knowledge_base_translated/` are indexed

**Multiprocessing/Memory Issues**
- **FIXED**: Semaphore leaks prevented by enhanced cleanup in `bot.py` and bulletproof script
- **FIXED**: Metal GPU crashes handled via balanced configuration and runtime detection in `kokoro_tts.py`
- MLX cache cleared on each TTS generation for stability (`mx.clear_cache()`)

**Audio/WebRTC Issues**
- Browser permissions required for microphone access
- Check WebRTC connection status in client UI
- Verify bot.py is running on correct host/port for WebRTC

**🚨 CRITICAL: Boot Sequence Infinite Loop (React Duplicate Key Errors)**
- **Symptoms**:
  - Browser console shows >1000 warnings: "Encountered two children with the same key, `boot-...`"
  - UI freezes or constantly re-renders
  - Boot sequence never completes
  - WebRTC connection unstable/reconnecting constantly
  - User input not displayed
  - Cassandra greeting not heard

- **Root cause**:
  - WebRTC reconnections trigger message clearing in MessagesPanel
  - Message clearing resets boot sequence state
  - Boot sequence restarts with same keys, creating React conflicts
  - Infinite loop of boot → reconnect → clear → boot → ...

- **Solution** (ALREADY IMPLEMENTED in `client/src/components/MessagesPanel.tsx`):
  ```tsx
  // Add ref to track if boot has been shown
  const hasShownBootSequence = useRef(false);

  // Only clear messages on reconnect AFTER boot is done
  useEffect(() => {
    if (previousTransportState.current !== "ready" && transportState === "ready") {
      if (hasShownBootSequence.current) {  // ← KEY FIX
        setMessages([]);
      }
    }
    previousTransportState.current = transportState;
  }, [transportState]);

  // Only show boot sequence if never shown before
  {showBootSequence && !bootComplete && !hasShownBootSequence.current ? (
    <BootSequence onComplete={() => {
      setShowBootSequence(false);
      setBootComplete(true);
      hasShownBootSequence.current = true;  // ← Mark as shown
    }} />
  ) : ...}
  ```

- **Prevention**: Never clear messages while boot sequence is running
- **Verification**: Check browser console - should have ZERO duplicate key warnings

**Cassandra Opening Greeting**
- **Implementation**: Cassandra introduces herself via the normal LLM flow based on SYSTEM_INSTRUCTION
- **How it works**:
  1. Initialization sequence sent to UI (text only)
  2. Bot becomes ready
  3. Empty TranscriptionFrame is queued to trigger LLM introduction
  4. LLM generates introduction based on SYSTEM_INSTRUCTION: "Introduce yourself, note a recent failure and damaged memory, then ask for the user's name and any questions about the station."
  5. Introduction appears in UI (via BotLlmText) and is spoken via TTS

- **Why this approach**: The empty TranscriptionFrame triggers the LLM to respond according to the SYSTEM_INSTRUCTION, ensuring the greeting goes through the normal pipeline (appears in UI + spoken) without duplication

**Startup Sound Not Playing**
- **Implementation**: `client/src/components/BootSequence.tsx` lines ~40-80
- **Browser autoplay policy**: Sound REQUIRES user interaction (click, keypress) to play
- **Debugging**: Check browser console for:
  - `🔊 Attempting to play startup sound...` - playback attempt
  - `✓ Startup sound playing!` - success
  - `⚠️ Startup sound blocked (will retry on user interaction)` - blocked by browser

- **If sound never plays**:
  - Verify file exists: `client/public/sounds/startup/Joi Startup.mp3`
  - Check browser console for errors
  - Try clicking anywhere on the page after boot sequence
  - Check browser sound settings / permissions

### Performance Optimization

**RAG Performance**
- Vector DB holds ~957 chunks from 10 documents (4.5MB storage)
- Search limited to top-k=3 results for response speed
- Translation adds 2-3 seconds per query - consider caching for frequent docs

**Calendar Performance**  
- iCal parsing cached, only updates on bot restart
- DuckDB queries optimized with date indexing
- Berlin timezone calculations cached via `lru_cache`

## Character & Personality

**Cassandra AI Personality**
- Grumpy but ultimately helpful space station AI
- Sarcastic responses while providing accurate technical information  
- Maintains character consistency across RAG-enhanced responses
- Uses c-base specific terminology and references

The RAG system preserves personality while ensuring factual accuracy from knowledge base documents.