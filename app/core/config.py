# app/core/config.py
import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    # ── Server ────────────────────────────────────────────────────
    APP_NAME: str    = os.getenv("APP_NAME", "NeoCall AI")
    APP_VERSION: str = os.getenv("APP_VERSION", "1.0.0")
    HOST: str        = os.getenv("HOST", "0.0.0.0")
    PORT: int        = int(os.getenv("PORT", 8000))

    # ── Ngrok / Twilio ────────────────────────────────────────────
    NGROK_URL: str          = os.getenv("NGROK_URL", "")
    TWILIO_ACCOUNT_SID: str = os.getenv("TWILIO_ACCOUNT_SID", "")
    TWILIO_AUTH_TOKEN: str  = os.getenv("TWILIO_AUTH_TOKEN", "")

    # ── MongoDB ───────────────────────────────────────────────────
    MONGODB_URI: str = os.getenv("MONGODB_URI", "")
    MONGODB_DB: str  = os.getenv("MONGODB_DB", "neocall")

    # ── Security ──────────────────────────────────────────────────
    API_SECRET_KEY: str = os.getenv("API_SECRET_KEY", "change-me")

    # ── CORS ──────────────────────────────────────────────────────
    ALLOWED_ORIGINS: list = os.getenv(
        "ALLOWED_ORIGINS", "http://localhost:3000"
    ).split(",")

    # ── Thread pool ───────────────────────────────────────────────
    # Controls max concurrent blocking operations (ASR, LLM, TTS).
    # Toggle via THREAD_POOL_WORKERS in .env without touching code.
    THREAD_POOL_WORKERS: int = int(os.getenv("THREAD_POOL_WORKERS", "40"))

    # ── Concurrency limits ────────────────────────────────────────
    # Max simultaneous inbound calls accepted at once.
    # Safe values: 5–15 for a single server with 40 thread workers.
    # Each active call uses ~1 thread during speech turns (I/O-bound).
    INBOUND_MAX_CONCURRENT: int = int(os.getenv("INBOUND_MAX_CONCURRENT", "10"))

    # ── VAD ───────────────────────────────────────────────────────
    VAD_AGGRESSIVENESS: int = int(os.getenv("VAD_AGGRESSIVENESS", "2"))
    SPEECH_THRESHOLD: int   = int(os.getenv("SPEECH_THRESHOLD",   "4"))
    SILENCE_THRESHOLD: int  = int(os.getenv("SILENCE_THRESHOLD",  "12"))
    MIN_SPEECH_FRAMES: int  = int(os.getenv("MIN_SPEECH_FRAMES",  "3"))
    MAX_SPEECH_SECONDS: int = int(os.getenv("MAX_SPEECH_SECONDS", "15"))


settings = Settings()
