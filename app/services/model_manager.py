# app/services/model_manager.py
import time


def _fmt(seconds: float) -> str:
    return f"{seconds:.2f}s"


class ModelManager:
    def __init__(self):
        self._tts = None

    def load_all(self):
        self._load_tts()
        self._load_vectorstore()

    def _load_tts(self):
        from brain.tts import TTS

        # ── ElevenLabs ────────────────────────────────────────────────────────
        import os
        api_key = os.getenv("ELEVENLABS_API_KEY", "").split("#")[0].strip()
        t0 = time.monotonic()
        if not api_key:
            print("[WARN]  TTS | ELEVENLABS_API_KEY not set — TTS will fail on calls")
        else:
            try:
                from elevenlabs.client import ElevenLabs
                ElevenLabs(api_key=api_key)   # validate + pre-warm httpx session
                print(f"[ OK ]  TTS | ElevenLabs client ready ({_fmt(time.monotonic()-t0)})")
            except ImportError:
                print("[FAIL]  TTS | elevenlabs package not installed — run: pip install elevenlabs")
            except Exception as e:
                print(f"[FAIL]  TTS | ElevenLabs init error: {e}")

        self._tts = TTS()

        # ── Deepgram ASR ──────────────────────────────────────────────────────
        from brain.asr import warmup as asr_warmup
        t0 = time.monotonic()
        try:
            asr_warmup()
            print(f"[ OK ]  ASR | Deepgram nova-2 ready ({_fmt(time.monotonic()-t0)})")
        except Exception as e:
            print(f"[WARN]  ASR | Deepgram warmup issue: {e}")

    def _load_vectorstore(self):
        from brain.vectorstore import warmup, _get_embedder
        import os

        device = os.getenv("EMBEDDING_DEVICE", "cpu")
        model  = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")

        # ── Embedder ──────────────────────────────────────────────────────────
        print(f"[LOAD]  EMB | Loading {model} on {device.upper()}...")
        t0 = time.monotonic()
        try:
            _get_embedder()
            print(f"[ OK ]  EMB | Embedding model ready ({_fmt(time.monotonic()-t0)})")
        except Exception as e:
            print(f"[FAIL]  EMB | Embedder load failed: {e}")
            print(f"        EMB | Fix: check EMBEDDING_MODEL and EMBEDDING_DEVICE in .env")
            return

        # ── Vectorstore ───────────────────────────────────────────────────────
        t0 = time.monotonic()
        try:
            warmup()
            print(f"[ OK ]  RAG | Vectorstore + knowledge indexes ready ({_fmt(time.monotonic()-t0)})")
        except Exception as e:
            import traceback
            print(f"[FAIL]  RAG | Vectorstore warmup failed: {e}")
            traceback.print_exc()

    @property
    def tts(self):
        if self._tts is None:
            raise RuntimeError("TTS not loaded — call model_manager.load_all() at startup")
        return self._tts


model_manager = ModelManager()
