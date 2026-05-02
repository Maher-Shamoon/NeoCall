# app/api/metrics.py
import time
from fastapi import APIRouter, Depends
from app.core.config import settings
from app.core.database import mongodb
from app.core.security import verify_api_key

router = APIRouter(tags=["Metrics"])

_server_start = time.time()


@router.get("/health", summary="Public health check — no auth required")
async def health():
    """Returns 200 OK. Used by uptime monitors and load balancers."""
    return {
        "status":   "ok",
        "service":  settings.APP_NAME,
        "version":  settings.APP_VERSION,
        "uptime_s": round(time.time() - _server_start, 1),
    }


@router.get("/api/metrics", summary="Full system metrics (protected)")
async def metrics(_: str = Depends(verify_api_key)):
    """
    Returns two sections:

    1. system  → live values (uptime, DB latency)
                 NOT stored in MongoDB — measured fresh on every request

    2. call_stats → aggregated from MongoDB callhistories
                    includes LLM latency averaged across all completed calls,
                    intent breakdown, resolution rates, call type counts
    """
    # ── Live system metrics (measured now, not stored) ─────────────────────
    uptime_s = round(time.time() - _server_start, 1)

    try:
        db_latency_ms = await mongodb.ping_latency()
        db_status     = "connected"
    except Exception:
        db_latency_ms = None
        db_status     = "error"

    # ── Historical call metrics (aggregated from MongoDB) ──────────────────
    call_stats = await mongodb.get_summary()

    return {
        "system": {
            # Live — recalculated on every request
            "uptime_s":      uptime_s,
            "uptime_human":  _format_uptime(uptime_s),
            "db_latency_ms": db_latency_ms,   # round-trip ping to Atlas
            "db_status":     db_status,
        },
        "call_stats": call_stats
        # call_stats contains:
        #   total_calls, completed_calls, avg_duration_s, avg_resolution_rate
        #   performance.avg_llm_api_latency_s  ← LLM API response time (avg)
        #   performance.avg_asr_latency_s
        #   performance.avg_tts_latency_s
        #   resolution.resolved_calls / unresolved_calls
        #   intent_breakdown.billing/technical/support/sales/general
        #   call_type_breakdown.inbound/outbound
    }


def _format_uptime(seconds: float) -> str:
    seconds = int(seconds)
    d, rem = divmod(seconds, 86400)
    h, rem = divmod(rem, 3600)
    m, s   = divmod(rem, 60)
    if d:
        return f"{d}d {h}h {m}m"
    if h:
        return f"{h}h {m}m {s}s"
    return f"{m}m {s}s"