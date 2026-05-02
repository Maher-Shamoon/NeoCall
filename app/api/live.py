# app/api/live.py
"""
Server-Sent Events (SSE) endpoints for the Next.js Live Monitoring tab.

Two endpoints:
  GET /api/live/calls          → stream ALL active calls (super_admin)
  GET /api/live/calls/{sid}    → stream ONE specific call

Event shape (JSON inside SSE data field):
  { "event": "call_start", "stream_sid": "MZ...", "neocall_number": "...", "caller_number": "..." }
  { "event": "turn",       "stream_sid": "MZ...", "role": "user"|"assistant", "text": "...", "ts": "ISO" }
  { "event": "call_end",   "stream_sid": "MZ...", "duration_s": 87.2, "resolution": "resolved" }
  { "event": "heartbeat" }
"""
import asyncio
import json
from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from app.core.broadcaster import broadcaster
from app.core.security import verify_api_key

router = APIRouter(prefix="/api/live", tags=["Live Monitoring"])


async def _sse_generator(queue: asyncio.Queue, stream_sid: str = None):
    """Reads from queue, yields SSE strings. Heartbeat every 15s keeps connection alive."""
    try:
        while True:
            try:
                payload = await asyncio.wait_for(queue.get(), timeout=15.0)
                yield f"data: {payload}\n\n"
            except asyncio.TimeoutError:
                yield f"data: {json.dumps({'event': 'heartbeat'})}\n\n"
    except asyncio.CancelledError:
        pass
    finally:
        broadcaster.unsubscribe(queue, stream_sid)


@router.get("/calls", summary="Stream ALL active call events", response_class=StreamingResponse)
async def stream_all_calls(_: str = Depends(verify_api_key)):
    """
    Super admin — watches every call live.

    Next.js:
        const es = new EventSource('http://localhost:8000/api/live/calls',
            { headers: { 'x-api-key': 'YOUR_KEY' } })
        es.onmessage = (e) => console.log(JSON.parse(e.data))
    """
    queue = broadcaster.subscribe(stream_sid=None)
    return StreamingResponse(
        _sse_generator(queue, stream_sid=None),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )


@router.get("/calls/{stream_sid}", summary="Stream events for ONE call", response_class=StreamingResponse)
async def stream_one_call(stream_sid: str, _: str = Depends(verify_api_key)):
    """
    Business admin — watches a specific active call.

    Next.js:
        const es = new EventSource(`http://localhost:8000/api/live/calls/${sid}`,
            { headers: { 'x-api-key': 'YOUR_KEY' } })
    """
    queue = broadcaster.subscribe(stream_sid=stream_sid)
    return StreamingResponse(
        _sse_generator(queue, stream_sid=stream_sid),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )