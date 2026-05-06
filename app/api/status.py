# app/api/status.py
"""
Server status API — lets the frontend know whether the NeoCall server is online.

Two endpoints:
  GET /api/status          → instant JSON poll (200 = online)
  GET /api/status/stream   → SSE stream: fires "server_online" on connect,
                             "server_shutdown" just before the server exits,
                             "heartbeat" every 20s to keep the connection alive.

Frontend usage pattern:
  Option A — Simple poll (every 10s):
      const res = await fetch('http://server/api/status')
      const online = res.ok

  Option B — SSE stream (instant notification):
      const es = new EventSource('http://server/api/status/stream')
      es.onmessage = (e) => {
          const { event } = JSON.parse(e.data)
          if (event === 'server_online')   setOnline(true)
          if (event === 'server_shutdown') setOnline(false)
          if (event === 'heartbeat')       setOnline(true)   // still alive
      }
      es.onerror = () => setOnline(false)   // connection dropped = server gone

Note: when the server crashes (not a clean shutdown), the SSE connection drops
and es.onerror fires — the frontend can treat that as offline too.
"""
import asyncio
import json
from datetime import datetime, timezone

from fastapi import APIRouter
from fastapi.responses import JSONResponse, StreamingResponse

router = APIRouter(prefix="/api/status", tags=["Server Status"])

# Set at startup, read by /api/status
_started_at: str = ""

# All SSE clients subscribed to the status stream.
# On server shutdown, a shutdown event is pushed to all of them.
_status_subscribers: set[asyncio.Queue] = set()


def set_started_at(ts: str):
    """Called from lifespan once startup is complete."""
    global _started_at
    _started_at = ts


async def broadcast_shutdown():
    """
    Called from lifespan shutdown — push server_shutdown to all SSE clients
    so the frontend can immediately flip to offline without waiting for a timeout.
    """
    payload = json.dumps({"event": "server_shutdown"})
    for q in list(_status_subscribers):
        try:
            q.put_nowait(payload)
        except asyncio.QueueFull:
            pass


# ── GET /api/status ────────────────────────────────────────────────────────────

@router.get("", summary="Server health check")
async def get_status():
    """
    Returns 200 + JSON when server is running.
    Frontend polls this; no response (timeout/connection refused) = offline.

    Response:
        { "status": "online", "started_at": "2026-05-06T10:00:00+00:00" }
    """
    return JSONResponse({
        "status":     "online",
        "started_at": _started_at,
    })


# ── GET /api/status/stream ─────────────────────────────────────────────────────

@router.get("/stream", summary="SSE stream for server online/offline events")
async def status_stream():
    """
    Server-Sent Events stream.

    Events:
      { "event": "server_online",   "started_at": "..." }  — on connect
      { "event": "heartbeat" }                              — every 20s
      { "event": "server_shutdown" }                        — before clean exit
    """
    q: asyncio.Queue = asyncio.Queue(maxsize=10)
    _status_subscribers.add(q)

    # Fire server_online immediately so the frontend knows it's connected
    await q.put(json.dumps({"event": "server_online", "started_at": _started_at}))

    async def _generate():
        try:
            while True:
                try:
                    payload = await asyncio.wait_for(q.get(), timeout=20.0)
                    yield f"data: {payload}\n\n"
                    # If server_shutdown was sent, close the stream gracefully
                    if '"server_shutdown"' in payload:
                        return
                except asyncio.TimeoutError:
                    yield f"data: {json.dumps({'event': 'heartbeat'})}\n\n"
        except asyncio.CancelledError:
            pass
        finally:
            _status_subscribers.discard(q)

    return StreamingResponse(
        _generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control":    "no-cache",
            "X-Accel-Buffering": "no",
            "Connection":       "keep-alive",
        },
    )
