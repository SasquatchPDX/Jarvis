"""
Session-aware bot launcher for multiple simultaneous conversations.

This module provides a FastAPI server that can handle multiple WebRTC connections
with unique session IDs, allowing for simultaneous conversations.
"""

import asyncio
import uuid
from contextlib import asynccontextmanager
from typing import Dict

from fastapi import BackgroundTasks, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from loguru import logger

try:
    from pipecat.transports.network.webrtc_connection import SmallWebRTCConnection
    from pipecat.runner.types import SmallWebRTCRunnerArguments
except ImportError as e:
    logger.error(f"Pipecat dependencies not available: {e}")
    raise

# Store active connections with their session IDs
pcs_map: Dict[str, SmallWebRTCConnection] = {}
session_map: Dict[str, str] = {}  # pc_id -> session_id


class SessionAwareRunnerArguments(SmallWebRTCRunnerArguments):
    """Extended runner arguments that include a session ID."""

    def __init__(self, webrtc_connection: SmallWebRTCConnection, session_id: str):
        super().__init__(webrtc_connection)
        self.session_id = session_id


def create_session_app():
    """Create a FastAPI app with session-aware WebRTC handling."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        """Manage FastAPI application lifecycle and cleanup connections."""
        yield
        coros = [pc.disconnect() for pc in pcs_map.values()]
        await asyncio.gather(*coros)
        pcs_map.clear()
        session_map.clear()

    app = FastAPI(lifespan=lifespan)

    # CORS middleware for client connections
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.post("/api/offer")
    async def offer(request: Request, background_tasks: BackgroundTasks):
        """Handle WebRTC offer requests with session ID support."""

        # Parse JSON body
        body = await request.json()

        pc_id = body.get("pc_id")
        session_id = body.get("session_id")

        # Also check query parameters for session ID
        if not session_id:
            session_id = request.query_params.get("session_id")

        # Generate session ID if not provided
        if not session_id:
            session_id = str(uuid.uuid4())
            logger.info(f"Generated new session ID: {session_id}")
        else:
            logger.info(f"Using provided session ID: {session_id}")

        if pc_id and pc_id in pcs_map:
            # Reuse existing connection
            pipecat_connection = pcs_map[pc_id]
            logger.info(f"Reusing existing connection for pc_id: {pc_id}, session: {session_id}")
            await pipecat_connection.renegotiate(
                sdp=body["sdp"],
                type=body["type"],
                restart_pc=body.get("restart_pc", False),
            )
        else:
            # Create new connection
            pipecat_connection = SmallWebRTCConnection()
            await pipecat_connection.initialize(sdp=body["sdp"], type=body["type"])

            logger.info(f"Created new WebRTC connection for session: {session_id}")

            @pipecat_connection.event_handler("closed")
            async def handle_disconnected(webrtc_connection: SmallWebRTCConnection):
                """Handle WebRTC connection closure and cleanup."""
                logger.info(f"Connection closed for pc_id: {webrtc_connection.pc_id}, session: {session_map.get(webrtc_connection.pc_id, 'unknown')}")
                pcs_map.pop(webrtc_connection.pc_id, None)
                session_map.pop(webrtc_connection.pc_id, None)

            # Import and launch bot with session ID
            try:
                import bot
                runner_args = SessionAwareRunnerArguments(
                    webrtc_connection=pipecat_connection,
                    session_id=session_id
                )
                background_tasks.add_task(bot.bot, runner_args)
                logger.info(f"Launched bot for session: {session_id}")
            except Exception as e:
                logger.error(f"Failed to launch bot for session {session_id}: {e}")
                raise

        answer = pipecat_connection.get_answer()

        # Store the connection and session mapping
        pcs_map[answer["pc_id"]] = pipecat_connection
        session_map[answer["pc_id"]] = session_id

        # Add session_id to the response
        answer["session_id"] = session_id

        return answer

    @app.get("/api/sessions")
    async def get_active_sessions():
        """Get list of active sessions."""
        return {
            "active_sessions": list(session_map.values()),
            "total_connections": len(pcs_map)
        }

    @app.get("/")
    async def root():
        """Simple status page."""
        return HTMLResponse("""
        <html>
            <head><title>C-Base Voice Bot - Session Server</title></head>
            <body>
                <h1>C-Base Voice Bot Session Server</h1>
                <p>WebRTC endpoint: /api/offer</p>
                <p>Active sessions: /api/sessions</p>
                <p>Multiple simultaneous conversations supported</p>
            </body>
        </html>
        """)

    return app


def run_session_server(host: str = "0.0.0.0", port: int = 7860):
    """Run the session-aware bot server."""
    import uvicorn

    app = create_session_app()
    logger.info(f"Starting session-aware bot server on {host}:{port}")
    logger.info("Multiple simultaneous conversations are now supported!")

    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    run_session_server()