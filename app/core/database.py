# app/core/database.py
import time
from datetime import datetime, timezone
from typing import Optional

from motor.motor_asyncio import AsyncIOMotorClient
from app.core.config import settings


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class MongoDB:
    client: Optional[AsyncIOMotorClient] = None

    def get_db(self):
        if not self.client:
            raise RuntimeError("MongoDB not connected")
        return self.client[settings.MONGODB_DB]

    async def connect(self):
        print("🔄 Connecting to MongoDB...")
        self.client = AsyncIOMotorClient(settings.MONGODB_URI)
        await self.client.admin.command("ping")
        print(f"✅ MongoDB connected → database: '{settings.MONGODB_DB}'")

    async def disconnect(self):
        if self.client:
            self.client.close()
            print("🛑 MongoDB disconnected")

    async def ping_latency(self) -> float:
        """Returns MongoDB round-trip latency in milliseconds."""
        t0 = time.monotonic()
        await self.client.admin.command("ping")
        return round((time.monotonic() - t0) * 1000, 2)

    async def create_call(
        self,
        call_sid:       str,
        stream_sid:     str,
        neocall_number: str = "",
        caller_number:  str = "",
        call_type:      str = "inbound",   # inbound by default
    ) -> dict:
        now_iso = _now_iso()

        # For inbound:  business is receiver, customer is caller
        # For outbound: business is caller,   customer is receiver
        if call_type == "outbound":
            actual_caller   = neocall_number   # business initiated the call
            actual_receiver = caller_number    # contact picked up
        else:
            actual_caller   = caller_number    # customer called in
            actual_receiver = neocall_number   # business number received it

        doc = {
            # ── Identity ───────────────────────────────────────────────────
            "callId":            stream_sid,
            "call_sid":          call_sid,
            "stream_sid":        stream_sid,

            # ── Participants ───────────────────────────────────────────────
            "neocall_number":    neocall_number,   # always the business number
            "caller_number":     actual_caller,    # who initiated the call
            "receiver_number":   actual_receiver,  # who received the call

            # ── Call classification ────────────────────────────────────────
            "call_type":         call_type,        # "inbound" | "outbound"
            "caller_intent":     None,             # filled after call ends
            "resolution_rate":   None,             # 0-100, filled after call ends

            # ── Timing ────────────────────────────────────────────────────
            "started_at_iso":    now_iso,
            "started_at":        time.time(),
            "ended_at_iso":      None,
            "ended_at":          None,
            "duration_s":        None,

            # ── Status ────────────────────────────────────────────────────
            "call_status":       "active",         # active | completed | missed | failed
            "resolution_status": "unknown",        # unknown | resolved | unresolved

            # ── Conversation ───────────────────────────────────────────────
            "interrupt_count":   0,
            "turns":             [],

            # ── Performance metrics ────────────────────────────────────────
            "metrics": {
                "llm_api_latency_avg_s": None,   # LLM API response time
                "asr_latency_avg_s":     None,   # ASR processing time
                "tts_latency_avg_s":     None,   # TTS generation time
                "total_turns":           0,
            }
        }
        db = self.get_db()
        await db.callhistories.insert_one(doc)
        print(f"📋 New call record → callId: {stream_sid} | type: {call_type}")
        return doc

    async def add_turn(self, stream_sid: str, role: str, text: str):
        db = self.get_db()
        await db.callhistories.update_one(
            {"stream_sid": stream_sid},
            {"$push": {"turns": {
                "role":   role,
                "text":   text,
                "ts":     time.time(),
                "ts_iso": _now_iso(),
            }}}
        )

    async def finish_call(
        self,
        stream_sid:        str,
        interrupt_count:   int,
        asr_avg:           float,
        llm_avg:           float,
        tts_avg:           float,
        total_turns:       int,
        call_status:       str = "completed",
        resolution_status: str = "unknown",
        caller_intent:     str = None,
        resolution_rate:   int = None,
    ):
        db = self.get_db()

        doc = await db.callhistories.find_one(
            {"stream_sid": stream_sid},
            {"started_at": 1, "turns": 1}
        )
        if not doc:
            print(f"⚠️  finish_call: {stream_sid} not found")
            return

        now      = time.time()
        duration = round(now - doc["started_at"], 2)

        # Derive resolution_status from resolution_rate if available
        if resolution_rate is not None:
            resolution_status = "resolved" if resolution_rate >= 50 else "unresolved"
        elif resolution_status == "unknown":
            resolution_status = "resolved" if total_turns >= 2 else "unresolved"

        await db.callhistories.update_one(
            {"stream_sid": stream_sid},
            {"$set": {
                "ended_at":          now,
                "ended_at_iso":      _now_iso(),
                "duration_s":        duration,
                "call_status":       call_status,
                "resolution_status": resolution_status,
                "caller_intent":     caller_intent,
                "resolution_rate":   resolution_rate,
                "interrupt_count":   interrupt_count,
                "metrics": {
                    "llm_api_latency_avg_s": round(llm_avg, 3) if llm_avg else None,
                    "asr_latency_avg_s":     round(asr_avg, 3) if asr_avg else None,
                    "tts_latency_avg_s":     round(tts_avg, 3) if tts_avg else None,
                    "total_turns":           total_turns,
                }
            }}
        )
        print(f"✅ Call finalized: {stream_sid} | {duration}s | "
              f"{resolution_status} | intent: {caller_intent} | rate: {resolution_rate}%")

    async def get_call(self, stream_sid: str) -> Optional[dict]:
        db = self.get_db()
        return await db.callhistories.find_one({"stream_sid": stream_sid}, {"_id": 0})

    async def get_calls_for_business(self, neocall_number: str, limit: int = 100) -> list:
        db = self.get_db()
        cursor = (
            db.callhistories
            .find({"neocall_number": neocall_number}, {"_id": 0})
            .sort("started_at", -1)
            .limit(limit)
        )
        return await cursor.to_list(length=limit)

    async def get_all_calls(self, limit: int = 100) -> list:
        db = self.get_db()
        cursor = (
            db.callhistories
            .find({}, {"_id": 0})
            .sort("started_at", -1)
            .limit(limit)
        )
        return await cursor.to_list(length=limit)

    async def get_summary(self, neocall_number: str = None) -> dict:
        db = self.get_db()

        match_filter = {"call_status": "completed"}
        total_filter = {}
        if neocall_number:
            match_filter["neocall_number"] = neocall_number
            total_filter["neocall_number"] = neocall_number

        pipeline = [
            {"$match": match_filter},
            {"$group": {
                "_id":                   None,
                "completed_calls":       {"$sum": 1},
                "avg_duration_s":        {"$avg": "$duration_s"},
                "avg_interrupts":        {"$avg": "$interrupt_count"},
                "avg_llm_latency_s":     {"$avg": "$metrics.llm_api_latency_avg_s"},
                "avg_asr_latency_s":     {"$avg": "$metrics.asr_latency_avg_s"},
                "avg_tts_latency_s":     {"$avg": "$metrics.tts_latency_avg_s"},
                "avg_resolution_rate":   {"$avg": "$resolution_rate"},
                "resolved_count":        {"$sum": {"$cond": [{"$eq": ["$resolution_status", "resolved"]}, 1, 0]}},
                "unresolved_count":      {"$sum": {"$cond": [{"$eq": ["$resolution_status", "unresolved"]}, 1, 0]}},
                # Intent breakdown
                "intent_billing":        {"$sum": {"$cond": [{"$eq": ["$caller_intent", "billing"]}, 1, 0]}},
                "intent_technical":      {"$sum": {"$cond": [{"$eq": ["$caller_intent", "technical"]}, 1, 0]}},
                "intent_support":        {"$sum": {"$cond": [{"$eq": ["$caller_intent", "support"]}, 1, 0]}},
                "intent_sales":          {"$sum": {"$cond": [{"$eq": ["$caller_intent", "sales"]}, 1, 0]}},
                "intent_general":        {"$sum": {"$cond": [{"$eq": ["$caller_intent", "general"]}, 1, 0]}},
                # Call type breakdown
                "inbound_count":         {"$sum": {"$cond": [{"$eq": ["$call_type", "inbound"]}, 1, 0]}},
                "outbound_count":        {"$sum": {"$cond": [{"$eq": ["$call_type", "outbound"]}, 1, 0]}},
            }}
        ]

        total   = await db.callhistories.count_documents(total_filter)
        results = await db.callhistories.aggregate(pipeline).to_list(length=1)
        agg     = results[0] if results else {}

        return {
            "total_calls":         total,
            "completed_calls":     agg.get("completed_calls", 0),
            "avg_duration_s":      round(agg.get("avg_duration_s") or 0, 2),
            "avg_interrupts":      round(agg.get("avg_interrupts") or 0, 2),
            "avg_resolution_rate": round(agg.get("avg_resolution_rate") or 0, 1),
            "performance": {
                "avg_llm_api_latency_s": round(agg.get("avg_llm_latency_s") or 0, 3),
                "avg_asr_latency_s":     round(agg.get("avg_asr_latency_s") or 0, 3),
                "avg_tts_latency_s":     round(agg.get("avg_tts_latency_s") or 0, 3),
            },
            "resolution": {
                "resolved_calls":   agg.get("resolved_count", 0),
                "unresolved_calls": agg.get("unresolved_count", 0),
            },
            "intent_breakdown": {
                "billing":   agg.get("intent_billing", 0),
                "technical": agg.get("intent_technical", 0),
                "support":   agg.get("intent_support", 0),
                "sales":     agg.get("intent_sales", 0),
                "general":   agg.get("intent_general", 0),
            },
            "call_type_breakdown": {
                "inbound":  agg.get("inbound_count", 0),
                "outbound": agg.get("outbound_count", 0),
            }
        }


mongodb = MongoDB()