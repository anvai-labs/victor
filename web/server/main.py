import base64
import hashlib
import hmac
import inspect
import logging
import asyncio
import uuid
import subprocess
import tempfile
import time
import os
from datetime import datetime, timezone
from typing import AsyncIterator, Callable, Coroutine, Dict, Any, Optional, Tuple
from anyio import CancelScope
from pydantic import BaseModel
from fastapi import (
    Depends,
    FastAPI,
    Request,
    WebSocket,
    WebSocketDisconnect,
    Body,
    Response,
    HTTPException,
    Query,
)
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from victor.config.settings import load_settings
from victor.core.async_utils import aclosing_if_supported
from victor.framework.client import VictorClient
from victor.framework.session_config import SessionConfig
from victor.integrations.api.chat_sse_response import ChatSSEResponse
from web.server.session_store import (
    InMemorySessionStore,
    PrincipalSessionLimitReached,
    SessionLimitReached,
    SessionReservation,
    SessionReservationInvalid,
    SessionScope,
    SessionStore,
    WebSession,
    legacy_web_scope,
    set_session_store,
)

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="Victor AI Assistant API", version="2.0.0")

# CORS configuration for cross-origin requests
# Set CORS_ORIGINS environment variable for production (comma-separated)
# Example: CORS_ORIGINS="https://yourdomain.com,https://app.yourdomain.com"
cors_origins_env = os.getenv("CORS_ORIGINS", "")
if cors_origins_env:
    allowed_origins = [origin.strip() for origin in cors_origins_env.split(",")]
else:
    # Default to localhost for development
    allowed_origins = ["http://localhost:5173", "http://127.0.0.1:5173"]

logger.info(f"CORS enabled for origins: {allowed_origins}")

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load settings once at startup
try:
    settings = load_settings()
    logger.info("Settings loaded successfully")
except Exception as e:
    logger.critical(f"FATAL: Failed to load settings: {e}")
    import sys

    sys.exit(1)  # Fail fast - don't start with broken config

# Security and limits (configurable via settings / env vars)
server_settings = settings.server
if server_settings is None:
    raise RuntimeError("Server settings are required")
API_KEY = (
    server_settings.server_api_key.get_secret_value() if server_settings.server_api_key else None
)
# ServerSettings owns default secret generation; never sign with SecretStr's
# masked representation or silently generate a second, unrelated secret here.
if not server_settings.server_session_secret:
    raise RuntimeError("Server session signing secret is required")
if getattr(server_settings, "server_session_secret_auto_generated", False):
    # Production honesty (Codex finding 22): the per-process generated
    # default keeps single-process dev/test working, but tokens signed by
    # this process cannot verify in another worker. Make that visible.
    logger.warning(
        "server.server_session_secret is AUTO-GENERATED for this process: "
        "session tokens will NOT verify across workers or restarts. Set "
        "server.server_session_secret explicitly for any multi-worker or "
        "persistent-session deployment."
    )
SESSION_SECRET = server_settings.server_session_secret.get_secret_value()
SESSION_TTL = server_settings.server_session_ttl_seconds
MAX_SESSIONS = server_settings.server_max_sessions
MAX_MESSAGE_BYTES = server_settings.server_max_message_bytes
RENDER_MAX_BYTES = server_settings.render_max_payload_bytes
RENDER_TIMEOUT = server_settings.render_timeout_seconds
RENDER_SEMAPHORE = asyncio.Semaphore(server_settings.render_max_concurrency)

# Session management: typed, self-locking, injectable store (P0-B).
# Swap backends (service-backed, Redis) via set_session_store() at startup.
SESSION_STORE: SessionStore = set_session_store(InMemorySessionStore(MAX_SESSIONS))

# Configuration constants
HEARTBEAT_INTERVAL = 30  # seconds
SESSION_IDLE_TIMEOUT = 3600  # 1 hour in seconds
CLEANUP_INTERVAL = 300  # 5 minutes
MESSAGE_TIMEOUT = 300  # 5 minutes for receive timeout

# Track background tasks for graceful shutdown
_background_tasks: list[asyncio.Task[None]] = []


def _get_bearer_token(raw_header: Optional[str]) -> Optional[str]:
    if not raw_header:
        return None
    if raw_header.lower().startswith("bearer "):
        return raw_header.split(" ", 1)[1].strip()
    return raw_header.strip()


async def _require_api_key(request: Request) -> None:
    """FastAPI dependency: enforce API key when configured."""
    if not API_KEY:
        return  # Auth disabled (development)

    header_token = _get_bearer_token(request.headers.get("Authorization"))
    query_token = request.query_params.get("api_key")
    token = header_token or query_token

    if token != API_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized")


def _issue_session_token(session_id: str) -> str:
    """Create an HMAC-signed session token."""
    issued_at = int(time.time())
    payload = f"{session_id}:{issued_at}"
    signature = hmac.new(SESSION_SECRET.encode(), payload.encode(), hashlib.sha256).hexdigest()
    token_bytes = f"{payload}:{signature}".encode()
    return base64.urlsafe_b64encode(token_bytes).decode()


def _parse_session_token(token: str) -> Optional[Tuple[str, int]]:
    """Validate a session token and return (session_id, issued_at)."""
    try:
        decoded = base64.urlsafe_b64decode(token.encode()).decode()
        session_id, issued_at_str, signature = decoded.split(":")
        expected_sig = hmac.new(
            SESSION_SECRET.encode(),
            f"{session_id}:{issued_at_str}".encode(),
            hashlib.sha256,
        ).hexdigest()
        if not hmac.compare_digest(signature, expected_sig):
            return None
        issued_at = int(issued_at_str)
        if time.time() - issued_at > SESSION_TTL:
            return None
        return session_id, issued_at
    except Exception:
        return None


def _validate_render_payload(payload: str) -> None:
    if len(payload.encode()) > RENDER_MAX_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Render payload too large (max {RENDER_MAX_BYTES} bytes)",
        )


async def _render_with_limits(render_fn: Callable[[str, int], str], payload: str) -> str:
    """Apply size, concurrency, and timeout limits to renderers."""
    _validate_render_payload(payload)
    async with RENDER_SEMAPHORE:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, lambda: render_fn(payload, RENDER_TIMEOUT))


class SessionTokenRequest(BaseModel):
    """Request model for issuing session tokens."""

    session_id: Optional[str] = None


def _render_plantuml_svg(source: str, timeout: Optional[int] = None) -> str:
    """Render PlantUML text to SVG using local plantuml CLI."""
    try:
        proc = subprocess.run(
            ["plantuml", "-tsvg", "-pipe"],
            input=source.encode(),
            capture_output=True,
            check=True,
            timeout=timeout,
        )
        return proc.stdout.decode()
    except subprocess.CalledProcessError as exc:
        raise HTTPException(
            status_code=500, detail=f"PlantUML render failed: {exc.stderr.decode()}"
        ) from exc


def _render_mermaid_svg(source: str, timeout: Optional[int] = None) -> str:
    """Render Mermaid text to SVG using local mmdc CLI."""
    try:
        with (
            tempfile.NamedTemporaryFile(mode="w+", suffix=".mmd", delete=True) as fin,
            tempfile.NamedTemporaryFile(mode="r", suffix=".svg", delete=True) as fout,
        ):
            fin.write(source)
            fin.flush()
            cmd = ["mmdc", "-i", fin.name, "-o", fout.name]
            subprocess.run(cmd, check=True, capture_output=True, timeout=timeout)
            fout.seek(0)
            return fout.read()
    except subprocess.CalledProcessError as exc:
        raise HTTPException(
            status_code=500, detail=f"Mermaid render failed: {exc.stderr.decode()}"
        ) from exc


def _render_drawio_svg(source: str, timeout: Optional[int] = None) -> str:
    """Render Draw.io (or Lucid-style XML) to SVG using local drawio CLI."""
    try:
        with (
            tempfile.NamedTemporaryFile(mode="w+", suffix=".drawio", delete=True) as fin,
            tempfile.NamedTemporaryFile(mode="r", suffix=".svg", delete=True) as fout,
        ):
            fin.write(source)
            fin.flush()
            # drawio CLI flags: -x (export), -f svg (format), -o output
            cmd = ["drawio", "-x", "-f", "svg", "-o", fout.name, fin.name]
            subprocess.run(cmd, check=True, capture_output=True, timeout=timeout)
            fout.seek(0)
            return fout.read()
    except FileNotFoundError:
        raise HTTPException(
            status_code=500,
            detail="drawio CLI not found. Please install draw.io desktop/CLI.",
        ) from None
    except subprocess.CalledProcessError as exc:
        raise HTTPException(
            status_code=500, detail=f"Draw.io render failed: {exc.stderr.decode()}"
        ) from exc


@app.post("/render/plantuml")
async def render_plantuml(
    payload: str = Body(..., media_type="text/plain"),
    _: None = Depends(_require_api_key),
) -> Response:
    svg = await _render_with_limits(_render_plantuml_svg, payload)
    return Response(content=svg, media_type="image/svg+xml")


@app.post("/render/mermaid")
async def render_mermaid(
    payload: str = Body(..., media_type="text/plain"),
    _: None = Depends(_require_api_key),
) -> Response:
    svg = await _render_with_limits(_render_mermaid_svg, payload)
    return Response(content=svg, media_type="image/svg+xml")


@app.post("/render/drawio")
async def render_drawio(
    payload: str = Body(..., media_type="text/plain"),
    _: None = Depends(_require_api_key),
) -> Response:
    svg = await _render_with_limits(_render_drawio_svg, payload)
    return Response(content=svg, media_type="image/svg+xml")


def _render_graphviz_svg(source: str, engine: str = "dot", timeout: Optional[int] = None) -> str:
    """Render Graphviz DOT to SVG using local graphviz CLI.

    Supported engines: dot, neato, fdp, circo, twopi, sfdp
    - dot: Hierarchical/layered graphs (default)
    - neato: Spring model layouts
    - fdp: Force-directed placement
    - circo: Circular layout
    - twopi: Radial layouts
    - sfdp: Large graph layouts (scalable force-directed)
    """
    valid_engines = {"dot", "neato", "fdp", "circo", "twopi", "sfdp"}
    if engine not in valid_engines:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid engine '{engine}'. Must be one of: {', '.join(valid_engines)}",
        )

    try:
        proc = subprocess.run(
            [engine, "-Tsvg"],
            input=source.encode(),
            capture_output=True,
            check=True,
            timeout=timeout,
        )
        return proc.stdout.decode()
    except FileNotFoundError:
        raise HTTPException(
            status_code=500,
            detail=f"Graphviz engine '{engine}' not found. Install: brew install graphviz (macOS) or apt-get install graphviz (Linux)",
        )
    except subprocess.CalledProcessError as exc:
        raise HTTPException(
            status_code=500, detail=f"Graphviz render failed: {exc.stderr.decode()}"
        )


def _render_d2_svg(source: str, timeout: Optional[int] = None) -> str:
    """Render D2 diagram to SVG using local d2 CLI.

    D2 is a modern diagram scripting language with features:
    - Auto-layout algorithms
    - Built-in themes
    - Icons and shapes
    - Connections and relationships
    """
    try:
        with (
            tempfile.NamedTemporaryFile(mode="w+", suffix=".d2", delete=True) as fin,
            tempfile.NamedTemporaryFile(mode="r", suffix=".svg", delete=True) as fout,
        ):
            fin.write(source)
            fin.flush()
            cmd = ["d2", fin.name, fout.name]
            subprocess.run(cmd, check=True, capture_output=True, timeout=timeout)
            fout.seek(0)
            return fout.read()
    except FileNotFoundError:
        raise HTTPException(
            status_code=500,
            detail="d2 CLI not found. Install: curl -fsSL https://d2lang.com/install.sh | sh -s --",
        )
    except subprocess.CalledProcessError as exc:
        raise HTTPException(status_code=500, detail=f"D2 render failed: {exc.stderr.decode()}")


@app.post("/render/graphviz")
async def render_graphviz(
    payload: str = Body(..., media_type="text/plain"),
    engine: str = "dot",
    _: None = Depends(_require_api_key),
) -> Response:
    """Render Graphviz DOT diagram to SVG.

    Query param 'engine' can be: dot (default), neato, fdp, circo, twopi, sfdp
    """
    svg = await _render_with_limits(
        lambda text, timeout: _render_graphviz_svg(text, engine, timeout),
        payload,
    )
    return Response(content=svg, media_type="image/svg+xml")


@app.post("/render/d2")
async def render_d2(
    payload: str = Body(..., media_type="text/plain"),
    _: None = Depends(_require_api_key),
) -> Response:
    """Render D2 diagram to SVG."""
    svg = await _render_with_limits(_render_d2_svg, payload)
    return Response(content=svg, media_type="image/svg+xml")


async def _finish_session_cleanup(cleanup: Coroutine[Any, Any, None]) -> None:
    """Drain accepted session cleanup without forwarding requester cancellation."""
    with CancelScope(shield=True):
        task = asyncio.create_task(cleanup)
        cancelled = None
        while not task.done():
            try:
                await asyncio.wait((task,))
            except asyncio.CancelledError as exc:
                cancelled = exc
        task.result()
        if cancelled is not None:
            raise cancelled


async def _shutdown_session_agent(session: WebSession) -> None:
    """Close the runtime through its public owner; keep the legacy adapter fallback."""
    try:
        agent = session.agent
        close = getattr(agent, "close", None)
        if inspect.iscoroutinefunction(close):
            await close()
            return
        if hasattr(agent, "shutdown"):
            await agent.shutdown()
        if hasattr(agent, "provider"):
            await agent.provider.close()
    except Exception:
        logger.warning("Failed to close removed web session %s", session.session_id, exc_info=True)


async def _close_removed_sessions(sessions: list[WebSession]) -> None:
    for session in sessions:
        await _shutdown_session_agent(session)


async def heartbeat_loop(websocket: WebSocket, store: SessionStore, scope: SessionScope) -> None:
    """Send periodic ping messages to keep connection alive and detect dead connections."""
    session_id = scope.session_id
    try:
        while True:
            await asyncio.sleep(HEARTBEAT_INTERVAL)
            try:
                await websocket.send_text("[ping]")
                # Update last activity on successful ping
                await store.touch_scoped(scope)
            except Exception as e:
                logger.warning(f"Heartbeat failed for session {session_id}: {e}")
                break
    except asyncio.CancelledError:
        logger.debug(f"Heartbeat loop cancelled for session {session_id}")


async def cleanup_idle_sessions() -> None:
    """Background task to clean up idle sessions to prevent memory leaks."""
    logger.info("Starting idle session cleanup task")
    store = SESSION_STORE
    try:
        while True:
            try:
                await asyncio.sleep(CLEANUP_INTERVAL)

                # Removal (with token revocation) is atomic in the store; agent
                # shutdown happens out here so a slow shutdown can't block
                # connects/heartbeats the way the old inline lock did.
                expired = await store.pop_idle(SESSION_IDLE_TIMEOUT)
                if expired:
                    # Once removed, only this batch owns the clients. Shutdown
                    # must let the batch finish even if it cancels the sweeper.
                    await _finish_session_cleanup(_close_removed_sessions(expired))

            except Exception as e:
                logger.error(f"Error in cleanup task: {e}", exc_info=True)

    except asyncio.CancelledError:
        logger.info("Idle session cleanup task cancelled gracefully")
        raise  # Re-raise to properly handle task cancellation


@app.on_event("startup")
async def startup_event() -> None:
    """Start background tasks on server startup."""
    logger.info("Starting background tasks...")
    task = asyncio.create_task(cleanup_idle_sessions())
    _background_tasks.append(task)
    logger.info("Server started successfully with background tasks tracked")


async def _stop_web_sessions(store: SessionStore) -> None:
    tasks = tuple(_background_tasks)
    _background_tasks.clear()
    for task in tasks:
        task.cancel()
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)
    await _close_removed_sessions(await store.pop_all())


@app.on_event("shutdown")
async def shutdown_event() -> None:
    """Stop sweeping, drain removed sessions, then retire the remaining clients."""
    await _finish_session_cleanup(_stop_web_sessions(SESSION_STORE))


@app.get("/health")
async def health_check(_: None = Depends(_require_api_key)) -> dict[str, Any]:
    """Health check endpoint."""
    return {
        "status": "healthy",
        "active_sessions": await SESSION_STORE.active_count(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.post("/session/token")
async def issue_session_token(
    payload: SessionTokenRequest, _: None = Depends(_require_api_key)
) -> Dict[str, str]:
    """Issue a signed session token for WebSocket reuse."""
    store = SESSION_STORE
    session_id = payload.session_id
    if session_id:
        if not await store.contains_scoped(legacy_web_scope(session_id)):
            raise HTTPException(status_code=404, detail="Session not found")
    else:
        # Advisory only: a provisional token does not reserve a slot or start a client.
        if not await store.has_capacity():
            raise HTTPException(status_code=429, detail="Session limit reached")
        session_id = str(uuid.uuid4())
    # Legacy tokens are validated by their wire envelope at reconnect, not by
    # a bare-ID index. Only an exact stored scope can authorize session reuse.
    return {"session_token": _issue_session_token(session_id), "session_id": session_id}


async def _send_session_token(websocket: WebSocket, token: str) -> None:
    # Both forms are part of the legacy WebSocket handshake.
    await websocket.send_text(f"[session] {token}")
    await websocket.send_json({"type": "session", "token": token})


async def _discard_unadmitted_client(
    store: SessionStore, reservation: SessionReservation, agent: Optional[VictorClient]
) -> None:
    try:
        if agent is not None:
            await agent.close()
    except Exception:
        logger.warning("Failed to close an unadmitted chat client", exc_info=True)
    finally:
        await store.discard_reservation(reservation)


async def _open_web_session(
    store: SessionStore, websocket: Optional[WebSocket] = None
) -> WebSession:
    reservation = await store.reserve_legacy_session()
    agent = None
    adopted = False
    try:
        token = None
        if websocket is not None:
            token = _issue_session_token(reservation.scope.session_id)
            await _send_session_token(websocket, token)
        agent = VictorClient(SessionConfig())
        await agent.initialize()
        if websocket is not None:
            await agent.start_embedding_preload()
        session = await store.complete_initialization(
            reservation, agent, connect=True, session_token=token
        )
        adopted = True
        return session
    finally:
        if not adopted:
            # Keep the capacity slot through close, including on request cancellation.
            await _finish_session_cleanup(_discard_unadmitted_client(store, reservation, agent))


class ChatStreamRequest(BaseModel):
    """Request model for the typed SSE chat stream (UX P1)."""

    message: str
    session_id: Optional[str] = None


@app.post("/chat/stream")
async def chat_stream(
    payload: ChatStreamRequest, _: None = Depends(_require_api_key)
) -> StreamingResponse:
    """Versioned JSON-over-SSE event stream for one chat turn (UX P1).

    Emits the framework's typed events on the shared v1 wire contract
    (victor/framework/wire_events.py): thinking → tool_call → tool_result →
    content → stream_end, with in-stream failures surfaced as error events.
    Debuggable with a plain ``curl -N``.
    """
    from victor.framework.wire_events import stream_sse

    store = SESSION_STORE
    if payload.session_id:
        session = await store.acquire_scoped_connection(legacy_web_scope(payload.session_id))
        if session is None:
            raise HTTPException(status_code=404, detail="Session not found")
    else:
        try:
            session = await _open_web_session(store)
        except (SessionLimitReached, PrincipalSessionLimitReached) as exc:
            raise HTTPException(status_code=429, detail="Session limit reached") from exc
        except SessionReservationInvalid as exc:
            raise HTTPException(status_code=503, detail="Session no longer available") from exc
    agent = session.agent
    scope = legacy_web_scope(session.session_id)

    async def event_source() -> AsyncIterator[str]:
        async with aclosing_if_supported(stream_sse(agent, payload.message)) as frames:
            async for frame in frames:
                yield frame
        await store.touch_scoped(scope)

    async def release_connection() -> None:
        await store.release_scoped_connection(scope)

    return ChatSSEResponse(
        event_source(),
        headers={"X-Session-Id": scope.session_id, "Cache-Control": "no-cache"},
        on_close=release_connection,
    )


# --- Minimal compatibility REST endpoints for VS Code client ---


@app.get("/history")
async def get_history(
    limit: int = Query(20, ge=1, le=200), _: None = Depends(_require_api_key)
) -> Dict[str, Any]:
    """Return an empty history list (placeholder to satisfy VS Code client)."""
    return {"history": [], "limit": limit}


@app.get("/session/{session_id}/metrics")
async def get_session_metrics(
    session_id: str, _: None = Depends(_require_api_key)
) -> Dict[str, Any]:
    """Per-session runtime telemetry (tokens, context, cost) for one session.

    Backs observability for the failure mode seen in execution logs (repeated
    tool timeouts + runaway context growth): lets a client poll session
    metrics without touching the websocket. Reads the framework telemetry
    port (``VictorClient.get_session_metrics``) — never agent internals.
    """
    session = await SESSION_STORE.get_scoped(legacy_web_scope(session_id))
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")

    result: Dict[str, Any] = {"session_id": session_id}
    get_metrics = getattr(session.agent, "get_session_metrics", None)
    if callable(get_metrics):
        try:
            metrics = await get_metrics()
            if isinstance(metrics, dict):
                result["metrics"] = metrics
        except Exception as e:
            logger.warning(f"Session {session_id}: metrics lookup failed: {e}")

    last_cost = getattr(session.agent, "get_last_turn_cost", None)
    if callable(last_cost):
        try:
            cost = last_cost()
            if isinstance(cost, dict):
                result["last_turn"] = cost
        except Exception as e:
            logger.warning(f"Session {session_id}: last-turn cost lookup failed: {e}")

    return result


@app.get("/credentials/get")
async def get_credentials(
    provider: str = Query(...), _: None = Depends(_require_api_key)
) -> Dict[str, Any]:
    """Placeholder credentials endpoint."""
    return {"provider": provider, "api_key": None}


@app.get("/models")
async def list_models(_: None = Depends(_require_api_key)) -> Dict[str, Any]:
    """Placeholder models endpoint."""
    return {"models": []}


@app.get("/providers")
async def list_providers(_: None = Depends(_require_api_key)) -> Dict[str, Any]:
    """Placeholder providers endpoint."""
    return {"providers": []}


@app.get("/rl/stats")
async def rl_stats(_: None = Depends(_require_api_key)) -> Dict[str, Any]:
    """Placeholder RL stats endpoint."""
    return {"success": True, "stats": {}}


async def _stream_websocket_turn(
    websocket: WebSocket, agent: VictorClient, message: str, read_ahead: asyncio.Task[str]
) -> None:
    """Own the turn until close; a pending receive can signal a quiet disconnect.

    A received message remains in read_ahead for the next loop iteration.
    Endpoint cancellation or disconnect during a pull cancels that pull once;
    the iterator owns any internal unwinding in __anext__().
    """

    closing_iterator = False
    abandoning = False

    def require_connected_peer() -> None:
        if read_ahead.done() and not read_ahead.cancelled():
            # A queued message or another receive error belongs to the next turn.
            error = read_ahead.exception()
            if isinstance(error, WebSocketDisconnect):
                raise error

    async def send_text(text: str) -> None:
        # The reader may have completed before the supervising task is rescheduled.
        require_connected_peer()
        try:
            await websocket.send_text(text)
        except OSError as exc:
            # Some ASGI stacks report the dead peer directly as a send error.
            raise WebSocketDisconnect(code=1006) from exc

    async def send_turn() -> None:
        nonlocal closing_iterator
        disconnected = None
        try:
            async with aclosing_if_supported(agent.stream_chat(message)) as chunks:
                try:
                    async for chunk in chunks:
                        if abandoning:
                            break
                        if chunk.content:
                            try:
                                await send_text(chunk.content)
                            except WebSocketDisconnect as exc:
                                disconnected = exc
                                break
                finally:
                    # Announce the explicit close before the first await in aclose().
                    closing_iterator = True
        except Exception:
            if disconnected is None:
                raise
            logger.exception("WebSocket iterator cleanup failed after peer disconnect")
        finally:
            closing_iterator = False
        if disconnected is not None:
            raise disconnected

    # As with SSE, give the sender a single cancellation outside AnyIO level
    # cancellation so pending model work and iterator finalizers can unwind.
    sender = asyncio.create_task(send_turn())
    try:
        done, _ = await asyncio.wait((sender, read_ahead), return_when=asyncio.FIRST_COMPLETED)
        require_connected_peer()
        if sender not in done:
            await asyncio.wait((sender,))
    except (asyncio.CancelledError, WebSocketDisconnect):
        abandoning = True
        if not sender.done() and not closing_iterator:
            sender.cancel()
        with CancelScope(shield=True):
            while not sender.done():
                try:
                    await asyncio.wait((sender,))
                except asyncio.CancelledError:
                    # Repeated host cancellation cannot interrupt the owned drain.
                    continue
        if not sender.cancelled():
            try:
                sender.result()
            except WebSocketDisconnect:
                pass
            except Exception:
                logger.exception("WebSocket turn failed during cancellation cleanup")
        raise
    sender.result()
    # The endpoint must observe completion without cancellation before sending EOF.
    await send_text("")


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    """Enhanced WebSocket endpoint with heartbeat, timeout, and error handling."""
    scope = None
    heartbeat_task = None
    read_ahead: asyncio.Task[str] | None = None
    store = SESSION_STORE

    try:
        # API key validation (FastAPI deps not available for websockets)
        if API_KEY:
            header_token = _get_bearer_token(websocket.headers.get("authorization"))
            query_token = websocket.query_params.get("api_key")
            api_token = header_token or query_token
            if api_token != API_KEY:
                await websocket.close(code=4401, reason="Unauthorized")
                return

        await websocket.accept()
        logger.info("WebSocket connection established.")

        # Session-aware agent reuse with signed tokens
        incoming_token = websocket.query_params.get("session_token")
        parsed = _parse_session_token(incoming_token) if incoming_token else None

        requested_scope = legacy_web_scope(parsed[0]) if parsed else None
        session = (
            await store.acquire_scoped_connection(requested_scope) if requested_scope else None
        )
        if session is not None:
            scope = requested_scope
            if incoming_token:
                await _send_session_token(websocket, incoming_token)
        else:
            try:
                session = await _open_web_session(store, websocket)
                scope = legacy_web_scope(session.session_id)
            except (SessionLimitReached, PrincipalSessionLimitReached):
                await websocket.send_text("[error] Session limit reached, try later.")
                await websocket.close(code=1013, reason="Session limit reached")
                return
            except WebSocketDisconnect:
                return
            except Exception as e:
                logger.error(f"Failed to create VictorClient: {e}", exc_info=True)
                await websocket.send_text(f"[error] Could not initialize agent: {str(e)}")
                await websocket.close(code=1011, reason="Agent initialization failed")
                return
        agent = session.agent
        assert scope is not None
        session_id = scope.session_id

        # Start heartbeat loop
        heartbeat_task = asyncio.create_task(heartbeat_loop(websocket, store, scope))

        # Main message loop with timeout
        while True:
            try:
                # Receive message with timeout to prevent hanging
                if read_ahead is None:
                    read_ahead = asyncio.create_task(websocket.receive_text())
                user_message = await asyncio.wait_for(read_ahead, timeout=MESSAGE_TIMEOUT)
                read_ahead = None

                logger.info(f"Session {session_id}: Received message")

                # Enforce message size limits
                if len(user_message.encode()) > MAX_MESSAGE_BYTES:
                    await websocket.send_text(
                        f"[error] Message too large (max {MAX_MESSAGE_BYTES} bytes)"
                    )
                    continue

                # Update last activity
                await store.touch_scoped(scope)

                # Handle special commands
                if user_message.strip() == "__reset_session__":
                    await agent.reset_conversation()
                    await websocket.send_text("[session] reset")
                    logger.info(f"Session {session_id}: Conversation reset")
                    continue

                # Read one message ahead, but never dispatch it until this turn
                # completes. No second receive starts while the slot is full.
                read_ahead = asyncio.create_task(websocket.receive_text())
                try:
                    await _stream_websocket_turn(websocket, agent, user_message, read_ahead)
                except WebSocketDisconnect:
                    raise
                except Exception as e:
                    logger.error(
                        f"Session {session_id}: Error during agent response: {e}",
                        exc_info=True,
                    )
                    await websocket.send_text(
                        f"[error] An error occurred while processing your request: {str(e)}"
                    )

            except asyncio.TimeoutError:
                logger.warning(f"Session {session_id}: Timeout waiting for message")
                await websocket.send_text("[error] Connection timeout. Please refresh.")
                break

            except WebSocketDisconnect:
                logger.info(f"Session {session_id}: WebSocket disconnected by client")
                break

    except WebSocketDisconnect:
        logger.info("WebSocket connection disconnected.")
    except Exception as e:
        logger.exception("Unexpected error in WebSocket")
        try:
            await websocket.send_text(f"[error] Server error: {str(e)}")
        except (WebSocketDisconnect, RuntimeError) as send_error:
            logger.debug(f"Failed to send error message to client: {send_error}")
    finally:
        background = tuple(task for task in (read_ahead, heartbeat_task) if task is not None)
        try:
            with CancelScope(shield=True):
                for task in background:
                    if not task.done():
                        task.cancel()
                if background:
                    await asyncio.gather(*background, return_exceptions=True)
        finally:
            if scope is not None:
                with CancelScope(shield=True):
                    await store.release_scoped_connection(scope)
                logger.debug(f"Session {scope.session_id}: Connection released")

        logger.info("WebSocket connection closed and cleaned up.")
