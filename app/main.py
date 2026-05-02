# app/main.py

import app.utils.suppress_warnings  # must be first

# Pre-import pyarrow before any threads start.
# pyarrow's C extension DLL is not thread-safe during first import on Windows.
# Importing it here (single-threaded, no CUDA context yet) prevents the
# access violation crash that occurs when sentence_transformers triggers
# pyarrow import while CUDA/PyMongo threads are running.
import pyarrow  # noqa
import pandas   # noqa
import sklearn  # noqa

import brain.config  # noqa

import sys
sys.path.insert(0, r"D:\Desktop\neocall_new\CosyVoice")
sys.path.insert(0, r"D:\Desktop\neocall_new\CosyVoice\third_party\Matcha-TTS")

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
from app.api import calls, agent, metrics, live



def _preload_ml_models():
    """
    Pre-load all ONNX/ML models before MongoDB connects.
    Prevents Windows access violation from PyMongo socket threads
    conflicting with pyarrow/sklearn DLL initialization.
    """
    # Step 0: import problematic DLLs first, single-threaded, no CUDA context
    import pyarrow   # noqa
    import pandas    # noqa  
    import sklearn   # noqa

    # 1. Kokoro ONNX
    try:
        from brain.tts_piper_stream import _get_kokoro
        _get_kokoro()
    except Exception as e:
        print(f"⚠️  Kokoro pre-load failed: {e}")

    # 2. Sentence transformers (triggers pyarrow + sklearn import)
    try:
        from brain.vectorstore import _get_embedder
        _get_embedder()
    except Exception as e:
        print(f"⚠️  Embedder pre-load failed: {e}")

@asynccontextmanager
async def lifespan(app: FastAPI):
    loop = asyncio.get_event_loop()
    loop.set_default_executor(
        __import__('concurrent.futures', fromlist=['ThreadPoolExecutor'])
        .ThreadPoolExecutor(max_workers=200)
    )
    print("✅ Thread pool set to 200 workers")
    print(f"🚀 Starting {settings.APP_NAME} v{settings.APP_VERSION}")

    # ── STEP 1: Pre-load all ONNX/ML models BEFORE MongoDB connects ──────────
    # PyMongo spawns background socket threads immediately on connect.
    # On Windows, those threads conflict with pyarrow/sklearn DLL loading.
    # Loading ML models first avoids the access violation crash.
    print("🔄 Pre-loading ML models (before MongoDB connects)...")
    await loop.run_in_executor(None, _preload_ml_models)
    print("✅ ML models pre-loaded")

    # ── STEP 2: Now it's safe to connect MongoDB ──────────────────────────────
    await mongodb.connect()

    # ── STEP 3: Load everything else ─────────────────────────────────────────
    model_manager.load_all()

    from brain.asr import warmup as asr_warmup
    await loop.run_in_executor(None, asr_warmup)
    print("✅ ASR pool ready")

    from brain.outbound_campaign import start_campaign_poller
    start_campaign_poller(loop)
    print("✅ Campaign poller started")

    print("✅ Server fully ready — waiting for calls")
    yield
    await mongodb.disconnect()
    print("🛑 Shutdown complete")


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
@app.websocket("/media")
async def media_stream(websocket: WebSocket):
    await handle_media_stream(websocket)



# uvicorn app.main:app --host 0.0.0.0 --port 8000
# ngrok http 8000