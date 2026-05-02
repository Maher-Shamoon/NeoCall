# app/core/broadcaster.py
"""
In-memory event broadcaster for live call monitoring.

How it works:
  - Each SSE client (Next.js browser tab) subscribes with an asyncio.Queue
  - When a call turn happens, broadcast() puts the event into ALL queues
  - SSE endpoint reads from the queue and streams to the browser
  - Zero external dependencies (no Redis, no Kafka) — pure Python asyncio

This module is completely isolated — removing it has zero effect on
the rest of the codebase (WebSocket, DB, ASR/LLM/TTS all unaffected).
"""
import asyncio
import json
from typing import Dict, Set


class EventBroadcaster:
    def __init__(self):
        # stream_sid → set of queues (one queue per connected SSE client)
        self._subscribers: Dict[str, Set[asyncio.Queue]] = {}
        # "all" key for clients that want ALL calls (super_admin dashboard)
        self._global_subscribers: Set[asyncio.Queue] = set()

    def _get_or_create(self, stream_sid: str) -> Set[asyncio.Queue]:
        if stream_sid not in self._subscribers:
            self._subscribers[stream_sid] = set()
        return self._subscribers[stream_sid]

    def subscribe(self, stream_sid: str = None) -> asyncio.Queue:
        """
        Subscribe to events for a specific call (stream_sid),
        or pass None to receive ALL call events (super_admin view).
        Returns a queue — read from it in your SSE endpoint.
        """
        q = asyncio.Queue(maxsize=100)
        if stream_sid:
            self._get_or_create(stream_sid).add(q)
        else:
            self._global_subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue, stream_sid: str = None):
        """Call this when SSE client disconnects to clean up the queue."""
        if stream_sid and stream_sid in self._subscribers:
            self._subscribers[stream_sid].discard(q)
            if not self._subscribers[stream_sid]:
                del self._subscribers[stream_sid]
        else:
            self._global_subscribers.discard(q)

    async def broadcast(self, stream_sid: str, event: dict):
        """
        Push an event to all subscribers for this stream_sid
        AND to all global subscribers.
        Called from twilio_stream.py after every turn.
        """
        payload = json.dumps({**event, "stream_sid": stream_sid})

        # Notify call-specific subscribers
        for q in list(self._get_or_create(stream_sid)):
            try:
                q.put_nowait(payload)
            except asyncio.QueueFull:
                pass  # slow client — skip, don't block the call

        # Notify global subscribers (super_admin watching all calls)
        for q in list(self._global_subscribers):
            try:
                q.put_nowait(payload)
            except asyncio.QueueFull:
                pass

    async def broadcast_call_start(self, stream_sid: str, neocall_number: str, caller_number: str):
        await self.broadcast(stream_sid, {
            "event":          "call_start",
            "neocall_number": neocall_number,
            "caller_number":  caller_number,
        })

    async def broadcast_turn(self, stream_sid: str, role: str, text: str, ts_iso: str):
        await self.broadcast(stream_sid, {
            "event": "turn",
            "role":  role,
            "text":  text,
            "ts":    ts_iso,
        })

    async def broadcast_call_end(self, stream_sid: str, duration_s: float, resolution: str):
        await self.broadcast(stream_sid, {
            "event":      "call_end",
            "duration_s": duration_s,
            "resolution": resolution,
        })


# Singleton — import this in twilio_stream.py and live.py
broadcaster = EventBroadcaster()