# brain/live_voice_loop.py
from . import config
import threading
import queue
import time
import numpy as np
import tempfile
import os
from scipy.io import wavfile

from .asr import transcribe_audio
from .tts import TTS
from .graph import build_graph
from langchain_core.messages import HumanMessage

# ── Config ─────────────────────────────────────────────────────────────────────
sample_rate          = 16000
FRAME_DURATION       = 0.1
RMS_THRESHOLD        = 0.04
MIN_SPEECH_DURATION  = 0.3
SILENCE_DURATION     = 0.6
STOP_PHRASES         = ["goodbye", "hang up", "bye", "end call"]

# ── Global state ───────────────────────────────────────────────────────────────
# tts is lazy — only created when local mic testing runs (__main__).
# Instantiating TTS at import time caused a second Kokoro
# load race before the lifespan had a chance to initialise models.
_tts          = None
audio_queue   = queue.Queue()
text_queue    = queue.Queue()
stop_flag     = threading.Event()
tts_interrupt = threading.Event()
call_started  = False

graph = None


def _get_local_tts() -> TTS:
    global _tts
    if _tts is None:
        _tts = TTS()
    return _tts

def get_graph():
    global graph
    if graph is None:
        graph = build_graph()
    return graph


# ── ask_brain — full version with DB tool + history + agent_notes ──────────────
def ask_brain(
    question:           str,
    user_id:            str  = "",
    agent_notes:        str  = "",
    history:            list = None,
    primary_language:   str  = "en",
    irrelevant_count:   int  = 0,
    secondary_language: str  = "en",
    call_type:          str  = "inbound",
    ai_config:          dict = None,
    rag_context:        str  = "",
    db_needed:          bool = False,
) -> str:
    """
    Invokes the LangGraph pipeline:
      route → (optional db_lookup) → generate

    call_type: "inbound" | "outbound" — controls DB lookup and prompt strategy.
    ai_config: full aiconfigs.preferences dict (assistantName, tone, maxResponseLength, etc.)
    """
    g = get_graph()
    result = g.invoke({
        "messages":           [HumanMessage(content=question)],
        "user_id":            user_id,
        "agent_notes":        agent_notes,
        "call_type":          call_type,
        "ai_config":          ai_config or {},
        "history":            history or [],
        "db_result":          "",
        "needs_db":           db_needed,
        "primary_language":   primary_language,
        "secondary_language": secondary_language,
        "active_language":    primary_language,  # route node will update
        "irrelevant_count":   irrelevant_count,
        "db_validation_needed": False,
        "db_schema_hint":     "",
        "rag_context":        rag_context or "",
    })
    return result["messages"][-1].content


# ── Audio callback ─────────────────────────────────────────────────────────────
def input_callback(indata, frames, time_info, status):
    audio_queue.put(indata.copy())


def record_loop():
    import sounddevice as sd
    with sd.InputStream(samplerate=sample_rate, channels=1, callback=input_callback):
        while not stop_flag.is_set():
            time.sleep(0.05)


# ── ASR loop (local mic testing only) ─────────────────────────────────────────
def asr_loop(chunk_duration=2, threshold=0.01):
    global last_user_time, call_started

    buffer = np.empty((0, 1), dtype=np.int16)
    while not stop_flag.is_set():
        try:
            chunk = audio_queue.get(timeout=0.1)
            buffer = np.vstack((buffer, chunk))
        except queue.Empty:
            continue

        rms = np.sqrt(np.mean(buffer.astype(np.float32) ** 2))
        if rms < threshold:
            continue

        if len(buffer) >= chunk_duration * sample_rate:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                temp_name = f.name
                wavfile.write(temp_name, sample_rate, buffer)

            buffer = np.empty((0, 1), dtype=np.int16)

            try:
                text = transcribe_audio(temp_name)
            finally:
                if os.path.exists(temp_name):
                    try:
                        os.remove(temp_name)
                    except Exception:
                        pass

            if text.strip():
                call_started   = True
                last_user_time = time.time()
                print("📝 User:", text)

                if any(p.lower() in text.lower() for p in STOP_PHRASES):
                    stop_flag.set()
                    return

                # Local testing — no user_id, no agent_notes, no history
                response_text = ask_brain(text)
                text_queue.put(response_text)
                tts_interrupt.set()


# ── TTS loop ───────────────────────────────────────────────────────────────────
def tts_loop():
    global agent_speaking, last_agent_time
    while not stop_flag.is_set():
        try:
            text = text_queue.get(timeout=0.1)
        except queue.Empty:
            continue

        agent_speaking  = True
        last_agent_time = time.time()
        print("\n🗣 Speaking:", text)
        _get_local_tts().say(text)
        agent_speaking  = False
        last_agent_time = time.time()


# ── Main (local mic testing entry point) ───────────────────────────────────────
if __name__ == "__main__":
    print("🎙 Starting telephony pipeline... say 'hang up' to stop.")

    threads = [
        threading.Thread(target=record_loop, daemon=True),
        threading.Thread(target=asr_loop,    daemon=True),
        threading.Thread(target=tts_loop,    daemon=True),
    ]
    for t in threads:
        t.start()

    try:
        while not stop_flag.is_set():
            time.sleep(0.1)
    except KeyboardInterrupt:
        stop_flag.set()

    print("✅ Conversation ended")