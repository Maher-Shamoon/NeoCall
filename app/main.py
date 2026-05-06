# app/main.py

import app.utils.suppress_warnings  # must be first

# Pre-import pyarrow/pandas/sklearn before any threads start (Windows DLL safety).
try:
    import pyarrow  # noqa
    import pandas   # noqa
    import sklearn  # noqa
except ImportError:
    pass

import brain.config  # noqa

import logging
logging.getLogger("pymongo").setLevel(logging.WARNING)
logging.getLogger("motor").setLevel(logging.WARNING)

import asyncio
from contextlib import asynccontextmanager
from urllib.parse import unquote
from fastapi import FastAPI, WebSocket, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from twilio.twiml.voice_response import VoiceResponse

from app.core.config import settings
from app.core.database import mongodb
from app.services.model_manager import model_manager
from app.websocket.twilio_stream import handle_media_stream
from app.api import calls, agent, metrics, live, status as status_api
from app.api.status import set_started_at, broadcast_shutdown



import time as _time


def _fmt(s: float) -> str:
    return f"{s:.2f}s"


def _preload_embedder():
    # Must run single-threaded before PyMongo spawns socket threads (Windows DLL safety).
    try:
        from brain.vectorstore import _get_embedder
        _get_embedder()
    except Exception as e:
        print(f"[FAIL]  EMB | Pre-load failed: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    import concurrent.futures
    workers  = settings.THREAD_POOL_WORKERS
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=workers)
    loop     = asyncio.get_event_loop()
    loop.set_default_executor(executor)

    print("=" * 60)
    print(f"  {settings.APP_NAME}  v{settings.APP_VERSION}  —  startup")
    print("=" * 60)
    print(f"[ OK ]  SYS | Thread pool: {workers} workers")
    from brain.outbound_campaign import MAX_CONCURRENT as _obd_max
    print(f"[ OK ]  SYS | Inbound limit: {settings.INBOUND_MAX_CONCURRENT} concurrent"
          f"  |  Outbound limit: {_obd_max} concurrent")

    t_total = _time.monotonic()

    # ── STEP 1: Embedder pre-load (before MongoDB, Windows DLL safety) ────────
    print("[LOAD]  EMB | Pre-loading embedding model...")
    t0 = _time.monotonic()
    await loop.run_in_executor(None, _preload_embedder)
    print(f"[ OK ]  EMB | Embedding model pre-loaded ({_fmt(_time.monotonic()-t0)})")

    # ── STEP 2: MongoDB ───────────────────────────────────────────────────────
    print("[LOAD]  DB  | Connecting to MongoDB Atlas...")
    t0 = _time.monotonic()
    await mongodb.connect()
    print(f"[ OK ]  DB  | MongoDB connected ({_fmt(_time.monotonic()-t0)})")

    # ── STEP 3: ASR + TTS + Vectorstore ──────────────────────────────────────
    print("[LOAD]  ALL | Loading ASR / TTS / Vectorstore...")
    t0 = _time.monotonic()
    model_manager.load_all()
    print(f"[ OK ]  ALL | All models loaded ({_fmt(_time.monotonic()-t0)})")

    # ── STEP 4: Config preload (companyDatabaseUrl + audioFileUrl) + voice clones ─
    # Loads all per-user URLs into memory so calls never wait for a Mongo lookup.
    # Also starts the background poller that watches for real-time URL changes.
    print("[LOAD]  CFG | Preloading business configs (DB URLs + audio URLs)...")
    t0 = _time.monotonic()
    from brain.db_tool import preload_all_configs, get_audio_url
    await asyncio.to_thread(preload_all_configs)
    print(f"[ OK ]  CFG | Business configs loaded ({_fmt(_time.monotonic()-t0)})")

    # Pre-warm voice clones for every user that has an audioFileUrl.
    # Fallback chain per user: ElevenLabs IVC → LMNT clone → EL default voice.
    # Uses the already-loaded _config_store — no extra Mongo round-trip.
    async def _prewarm_voice_clones():
        try:
            from brain.db_tool import _config_store, _config_lock
            with _config_lock:
                entries = [(uid, cfg["audio_url"])
                           for uid, cfg in _config_store.items()
                           if cfg.get("audio_url")]
            if not entries:
                print("[ OK ]  TTS | No voice clones configured — skipping pre-warm")
                return
            print(f"[LOAD]  TTS | Pre-warming {len(entries)} voice clone(s) (EL → LMNT fallback)...")

            async def _warm_one(uid: str, url: str):
                """Try EL IVC, fall back to LMNT, log outcome."""
                # ── Try ElevenLabs IVC ─────────────────────────────────────────
                try:
                    from brain.tts import _get_or_create_cloned_voice
                    vid = await asyncio.to_thread(_get_or_create_cloned_voice, uid, url)
                    if vid:
                        return ("el", uid, vid)
                except Exception as e:
                    print(f"[WARN]  TTS | EL pre-warm error for {uid[:8]}: {e}")

                # ── EL failed — check if plan-blocked, try LMNT ────────────────
                try:
                    from brain.tts import _voice_clone_cache, _CLONE_PLAN_ERROR
                    el_blocked = _voice_clone_cache.get(uid) == _CLONE_PLAN_ERROR
                except Exception:
                    el_blocked = False

                if el_blocked:
                    print(f"[WARN]  TTS | EL plan blocks IVC for {uid[:8]} — trying LMNT...")
                    try:
                        from brain.tts_lmnt import get_or_create_lmnt_voice
                        vid = await asyncio.to_thread(get_or_create_lmnt_voice, uid, url)
                        if vid:
                            return ("lmnt", uid, vid)
                    except Exception as e:
                        print(f"[WARN]  TTS | LMNT pre-warm error for {uid[:8]}: {e}")

                return ("none", uid, None)

            results = await asyncio.gather(
                *[_warm_one(uid, url) for uid, url in entries],
                return_exceptions=True,
            )

            el_ok   = sum(1 for r in results if isinstance(r, tuple) and r[0] == "el")
            lmnt_ok = sum(1 for r in results if isinstance(r, tuple) and r[0] == "lmnt")
            failed  = sum(1 for r in results if not isinstance(r, tuple) or r[0] == "none")
            print(f"[ OK ]  TTS | Clone pre-warm done: "
                  f"{el_ok} ElevenLabs, {lmnt_ok} LMNT, {failed} using default voice")
        except Exception as e:
            print(f"[WARN]  TTS | Voice clone pre-warm error: {e}")

    t0 = _time.monotonic()
    await _prewarm_voice_clones()
    print(f"[ OK ]  TTS | Clone pre-warm done ({_fmt(_time.monotonic()-t0)})")

    # ── STEP 5: Campaign poller ───────────────────────────────────────────────
    from brain.outbound_campaign import start_campaign_poller
    start_campaign_poller(loop)
    print("[ OK ]  OBD | Outbound campaign poller started")

    # ── STEP 6: Mark server as online ─────────────────────────────────────────
    from datetime import datetime, timezone as _tz
    set_started_at(datetime.now(_tz.utc).isoformat())

    print("=" * 60)
    print(f"  READY — total startup: {_fmt(_time.monotonic()-t_total)}")
    print("  Waiting for calls...")
    print("=" * 60)

    try:
        yield
    except (asyncio.CancelledError, KeyboardInterrupt):
        pass
    finally:
        # ── Shutdown ──────────────────────────────────────────────────────────
        print("\n[STOP]  SYS | Shutting down...")
        # Notify all SSE clients immediately so the frontend flips to offline
        # before the TCP connection drops.
        try:
            await broadcast_shutdown()
            await asyncio.sleep(0.3)   # give SSE frames time to flush
        except Exception:
            pass

        # Stop all running outbound campaigns and cancel their asyncio tasks
        # BEFORE disconnecting MongoDB — campaigns need DB to write final status.
        try:
            from brain.outbound_campaign import shutdown_all_campaigns
            await asyncio.wait_for(shutdown_all_campaigns(), timeout=5.0)
        except Exception:
            pass

        try:
            from brain.vectorstore import stop_poller
            stop_poller()
        except Exception:
            pass
        try:
            from brain.db_tool import stop_config_poller
            stop_config_poller()
        except Exception:
            pass
        try:
            await asyncio.wait_for(mongodb.disconnect(), timeout=3.0)
        except Exception:
            pass
        executor.shutdown(wait=False)
        print("[ OK ]  SYS | Shutdown complete")


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="NeoCall AI — Real-time voice calling engine",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(calls.router)
app.include_router(agent.router)
app.include_router(metrics.router)
app.include_router(live.router)
app.include_router(status_api.router)


# ── Inbound calls ──────────────────────────────────────────────────────────────
@app.api_route("/voice", methods=["GET", "POST"])
@app.api_route("/voice/", methods=["GET", "POST"])
async def voice(request: Request):
    print("📞 Inbound voice webhook")
    to_number   = request.query_params.get("To",   "")
    from_number = request.query_params.get("From", "")
    if request.method == "POST" and (not to_number or not from_number):
        try:
            form        = await request.form()
            to_number   = form.get("To",   to_number)
            from_number = form.get("From", from_number)
        except Exception:
            pass

    print(f"   To: {to_number} | From: {from_number}")
    response = VoiceResponse()
    connect  = response.connect()
    stream   = connect.stream(url=settings.NGROK_URL)
    stream.parameter(name="neocall_number", value=to_number)
    stream.parameter(name="caller_number",  value=from_number)
    stream.parameter(name="call_type",      value="inbound")
    return Response(content=str(response), media_type="application/xml")


# ── Outbound calls (Twilio calls this when contact picks up) ───────────────────
@app.api_route("/voice-outbound", methods=["GET", "POST"])
async def voice_outbound(request: Request):
    params = dict(request.query_params)

    campaign_id     = params.get("campaign_id", "")
    contact_id      = params.get("contact_id", "")
    user_id         = params.get("user_id", "")
    contact_name    = unquote(params.get("contact_name", ""))
    call_purpose    = params.get("call_purpose", "general")
    language        = params.get("language", "en")
    agent_notes     = unquote(params.get("agent_notes", ""))
    business_number = unquote(params.get("business_number", ""))

    caller_number = ""
    if request.method == "POST":
        try:
            form          = await request.form()
            caller_number = form.get("To", "")
        except Exception:
            pass

    print(f"📞 Outbound picked up → {contact_name} ({caller_number})")

    response = VoiceResponse()
    connect  = response.connect()
    stream   = connect.stream(url=settings.NGROK_URL)
    stream.parameter(name="neocall_number",  value=business_number)
    stream.parameter(name="caller_number",   value=caller_number)
    stream.parameter(name="call_type",       value="outbound")
    stream.parameter(name="campaign_id",     value=campaign_id)
    stream.parameter(name="contact_id",      value=contact_id)
    stream.parameter(name="contact_name",    value=contact_name)
    stream.parameter(name="call_purpose",    value=call_purpose)
    stream.parameter(name="language",        value=language)
    stream.parameter(name="agent_notes",     value=agent_notes)
    stream.parameter(name="user_id",         value=user_id)
    return Response(content=str(response), media_type="application/xml")


# Replace /voice-outbound-status route entirely:
@app.api_route("/voice-outbound-status", methods=["POST"])
async def voice_outbound_status(request: Request):
    from brain.outbound_campaign import handle_status_callback

    params = dict(request.query_params)
    try:
        form        = await request.form()
        call_status = form.get("CallStatus", "")
        call_sid    = form.get("CallSid", "")
        campaign_id = params.get("campaign_id", "")
        contact_id  = params.get("contact_id", "")

        print(f"📊 Status callback: {call_sid} → {call_status} "
              f"| campaign: {campaign_id} | contact: {contact_id}")

        await asyncio.to_thread(
            handle_status_callback,
            campaign_id, contact_id, call_status, call_sid
        )

    except Exception as e:
        print(f"⚠️  Status callback error: {e}")

    return Response(content="", status_code=204)


# ── WebSocket ──────────────────────────────────────────────────────────────────
# Semaphore limiting simultaneous active calls (inbound + outbound combined).
# Set INBOUND_MAX_CONCURRENT in .env. Twilio receives a 503 if at capacity.
_inbound_sem = asyncio.Semaphore(settings.INBOUND_MAX_CONCURRENT)


@app.websocket("/media")
async def media_stream(websocket: WebSocket):
    # Try to acquire the semaphore without blocking.
    # asyncio.Semaphore has no non-blocking acquire(), so we attempt with a
    # near-zero timeout. If the semaphore is full, reject immediately.
    try:
        acquired = await asyncio.wait_for(_inbound_sem.acquire(), timeout=0.001)
    except asyncio.TimeoutError:
        acquired = False
    if not acquired:
        await websocket.accept()
        await websocket.close(code=1013)  # 1013 = Try Again Later
        return
    try:
        await handle_media_stream(websocket)
    finally:
        _inbound_sem.release()



# uvicorn app.main:app --host 0.0.0.0 --port 8000 --timeout-graceful-shutdown 1
# ngrok http 8000