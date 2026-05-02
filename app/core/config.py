# app/core/config.py
import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    # ── Server ────────────────────────────────────────────────
    APP_NAME: str        = os.getenv("APP_NAME", "NeoCall AI")
    APP_VERSION: str     = os.getenv("APP_VERSION", "1.0.0")
    HOST: str            = os.getenv("HOST", "0.0.0.0")
    PORT: int            = int(os.getenv("PORT", 8000))

    # ── Ngrok / Twilio ────────────────────────────────────────
    NGROK_URL: str          = os.getenv("NGROK_URL", "")
    TWILIO_ACCOUNT_SID: str = os.getenv("TWILIO_ACCOUNT_SID", "")
    TWILIO_AUTH_TOKEN: str  = os.getenv("TWILIO_AUTH_TOKEN", "")

    # ── MongoDB ───────────────────────────────────────────────
    MONGODB_URI: str     = os.getenv("MONGODB_URI", "")
    MONGODB_DB: str      = os.getenv("MONGODB_DB", "neocall")

    # ── Security ──────────────────────────────────────────────
    API_SECRET_KEY: str  = os.getenv("API_SECRET_KEY", "change-me")

    # ── CORS ──────────────────────────────────────────────────
    ALLOWED_ORIGINS: list = os.getenv(
        "ALLOWED_ORIGINS", "http://localhost:3000"
    ).split(",")

    # ── TTS / ASR ─────────────────────────────────────────────
    TTS_MODEL: str       = os.getenv("TTS_MODEL", "tts_models/en/vctk/vits")
    TTS_SPEAKER: str     = os.getenv("TTS_SPEAKER", "p225")
    ASR_MODEL: str       = os.getenv("ASR_MODEL", "small")

    # ── VAD ───────────────────────────────────────────────────
    VAD_AGGRESSIVENESS: int = int(os.getenv("VAD_AGGRESSIVENESS", 1))
    SPEECH_THRESHOLD: int   = int(os.getenv("SPEECH_THRESHOLD", 6))
    SILENCE_THRESHOLD: int  = int(os.getenv("SILENCE_THRESHOLD", 20))
    MIN_SPEECH_FRAMES: int  = int(os.getenv("MIN_SPEECH_FRAMES", 8))
    MAX_SPEECH_SECONDS: int = int(os.getenv("MAX_SPEECH_SECONDS", 15))


settings = Settings()