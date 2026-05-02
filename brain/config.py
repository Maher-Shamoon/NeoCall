# brain/config.py
"""
Central environment loader for the brain/ package.
Must be imported before any other brain/ module that needs env vars.
app/core/config.py handles the app/ layer separately.
"""
import os
from dotenv import load_dotenv

# Load .env from project root (works whether you run from neocall_new/ or anywhere)
load_dotenv(override=True)

# ── AI / LLM keys ─────────────────────────────────────────────────────────────
os.environ["GROQ_API_KEY"]       = os.getenv("GROQ_API_KEY", "")
os.environ["LANGCHAIN_API_KEY"]  = os.getenv("LANGCHAIN_API_KEY", "")
os.environ["LANGCHAIN_PROJECT"]  = os.getenv("LANGCHAIN_PROJECT", "")
os.environ["TAVILY_API_KEY"]     = os.getenv("TAVILY_API_KEY", "")
os.environ["HF_TOKEN"]           = os.getenv("HF_TOKEN", "")

# ── Twilio ─────────────────────────────────────────────────────────────────────
os.environ["TWILIO_ACCOUNT_SID"] = os.getenv("TWILIO_ACCOUNT_SID", "")
os.environ["TWILIO_AUTH_TOKEN"]  = os.getenv("TWILIO_AUTH_TOKEN", "")
os.environ["NGROK_URL"]          = os.getenv("NGROK_URL", "")

# LLM
LLM_MODEL = os.getenv("LLM_MODEL", "llama-3.1-8b-instant")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", 0.2))


# Embeddings / RAG
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "intfloat/e5-small-v2")
EMBEDDING_DIM   = int(os.getenv("EMBEDDING_DIM", 384))
CHUNK_SIZE      = int(os.getenv("CHUNK_SIZE", 400))
CHUNK_OVERLAP   = int(os.getenv("CHUNK_OVERLAP", 80))
POLL_INTERVAL   = int(os.getenv("POLL_INTERVAL", 60))
TOP_K           = int(os.getenv("TOP_K", 3))

# ── Quick sanity check on startup ─────────────────────────────────────────────
def _check():
    required = ["GROQ_API_KEY", "TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN",
                "NGROK_URL", "MONGODB_URI", "MONGODB_DB"]
    missing = [key for key in required if not os.getenv(key)]
    if missing:
        print(f"⚠️  [brain/config] Missing env vars: {', '.join(missing)}")
    else:
        print("✅ [brain/config] All required env vars loaded")

_check()

