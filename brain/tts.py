# brain/tts.py
"""
TTS: ElevenLabs streaming API (elevenlabs v2+)
- Model: eleven_flash_v2_5 (~75ms latency, purpose-built for real-time agents)
- Streams PCM audio as it arrives with optimize_streaming_latency=4
- ElevenLabs client reused per voice_id (no re-init per call)
- Voice cloning via IVC: cached in-memory per user_id
- Output: 320-byte PCM16 frames @ 8 kHz for Twilio
"""

import logging
import os
import queue
import re
import threading
from typing import Generator, Optional

import numpy as np

log = logging.getLogger("neocall.tts")

TWILIO_SR          = 8_000
TWILIO_FRAME_BYTES = 320          # 160 samples × 2 bytes = 20 ms @ 8 kHz PCM16
ELEVENLABS_SR      = 8_000        # pcm_8000 — already at Twilio rate, no resample needed

_STREAM_DONE = object()           # producer sentinel


def _env(key: str, default: str = "") -> str:
    return os.getenv(key, default).split("#")[0].strip()


# ── ElevenLabs client cache — one client per API key, reused across all calls ──
# Re-creating ElevenLabs() per call wastes ~15-30ms rebuilding the httpx session.
_el_client = None
_el_client_lock = threading.Lock()


def _get_el_client():
    global _el_client
    if _el_client is not None:
        return _el_client
    with _el_client_lock:
        if _el_client is not None:
            return _el_client
        from elevenlabs.client import ElevenLabs
        api_key = _env("ELEVENLABS_API_KEY")
        if not api_key:
            raise RuntimeError("ELEVENLABS_API_KEY not set")
        _el_client = ElevenLabs(api_key=api_key)
    return _el_client


# ── Voice selection ────────────────────────────────────────────────────────────

def _get_default_voice_id() -> str:
    return _env("ELEVENLABS_DEFAULT_VOICE_ID", "cgSgspJ2msm6clMCkdW9")


def _get_voice_for_language(language: str) -> str:
    lang_key = (language or "en").strip().lower().split("-")[0]
    override = _env(f"ELEVENLABS_VOICE_{lang_key.upper()}")
    return override if override else _get_default_voice_id()


# ── Voice clone cache (IVC) ────────────────────────────────────────────────────

# voice_id string → cloned voice ID
# "_PLAN_ERROR" sentinel → plan doesn't support IVC, never retry until server restart
# "_FAILED" sentinel → transient failure, retry on next poll cycle
_voice_clone_cache: dict[str, str] = {}
_clone_lock = threading.Lock()

_CLONE_PLAN_ERROR = "_PLAN_ERROR"   # permanent — don't retry
_CLONE_FAILED     = "_FAILED"       # transient — retry on next poll


def _extract_el_error(e: Exception) -> tuple[str, bool]:
    """
    Parse an ElevenLabs API exception.
    Returns (clean_message, is_permanent).
    is_permanent=True means retrying will never help (e.g. plan restriction).
    """
    err_str = str(e)
    # ElevenLabs SDK raises exceptions whose str() is the full HTTP response dump.
    # Extract the human-readable message from the body dict if present.
    try:
        import re as _re
        m = _re.search(r"'message':\s*'([^']+)'", err_str)
        if m:
            msg = m.group(1)
            permanent = any(k in err_str for k in (
                "paid_plan_required", "can_not_use_instant_voice_cloning",
                "payment_required", "quota_exceeded",
            ))
            return msg, permanent
    except Exception:
        pass
    return err_str[:120], False


def _get_or_create_cloned_voice(user_id: str, audio_url: str) -> Optional[str]:
    """
    Return a cached IVC voice_id or create one from audio_url. Thread-safe.

    Strategy:
      1. Check in-process memory cache (zero latency).
         Returns None immediately for plan-error sentinel (no retry).
      2. Check ElevenLabs for an existing voice named neocall_<user_id>
         (survives server restarts, avoids creating duplicate clones).
      3. Download audio from audio_url and create a new IVC clone.
    """
    if not user_id or not audio_url:
        return None

    cached = _voice_clone_cache.get(user_id)
    if cached == _CLONE_PLAN_ERROR:
        return None   # plan doesn't support IVC — don't retry, don't log
    if cached and cached != _CLONE_FAILED:
        return cached  # valid voice_id

    with _clone_lock:
        cached = _voice_clone_cache.get(user_id)
        if cached == _CLONE_PLAN_ERROR:
            return None
        if cached and cached != _CLONE_FAILED:
            return cached

        api_key = _env("ELEVENLABS_API_KEY")
        if not api_key:
            log.warning("ELEVENLABS_API_KEY not set — cannot clone voice")
            return None

        try:
            client     = _get_el_client()
            voice_name = f"neocall_{user_id}"

            # ── Step 1: Check if clone already exists on ElevenLabs ───────────
            try:
                existing = client.voices.get_all()
                for v in (existing.voices or []):
                    if v.name == voice_name:
                        _voice_clone_cache[user_id] = v.voice_id
                        print(f"[ OK ]  TTS | Reusing existing clone: user {user_id[:8]} → {v.voice_id}")
                        return v.voice_id
            except Exception as e:
                msg, _ = _extract_el_error(e)
                log.warning("Could not list ElevenLabs voices: %s", msg)

            # ── Step 2: Download audio and create new clone ───────────────────
            import requests as _req

            print(f"[LOAD]  TTS | Cloning voice for user {user_id[:8]}...")
            r = _req.get(audio_url, timeout=30)
            r.raise_for_status()
            audio_bytes  = r.content
            content_type = r.headers.get("content-type", "audio/mpeg").split(";")[0].strip()
            url_lower    = audio_url.lower().split("?")[0]

            if url_lower.endswith(".wav") or "wav" in content_type:
                ext, mime = "wav", "audio/wav"
            elif url_lower.endswith(".flac") or "flac" in content_type:
                ext, mime = "flac", "audio/flac"
            elif url_lower.endswith(".ogg") or "ogg" in content_type:
                ext, mime = "ogg", "audio/ogg"
            elif url_lower.endswith(".m4a") or "m4a" in content_type:
                ext, mime = "m4a", "audio/x-m4a"
            elif url_lower.endswith(".webm") or "webm" in content_type:
                ext, mime = "webm", "audio/webm"
            else:
                ext, mime = "mp3", "audio/mpeg"

            response = client.voices.ivc.create(
                name=voice_name,
                files=[(f"sample.{ext}", audio_bytes, mime)],
                description=f"NeoCall cloned voice for user {user_id}",
            )

            voice_id = response.voice_id
            _voice_clone_cache[user_id] = voice_id
            print(f"[ OK ]  TTS | Voice cloned: user {user_id[:8]} → {voice_id}")
            return voice_id

        except Exception as e:
            msg, permanent = _extract_el_error(e)
            if permanent:
                _voice_clone_cache[user_id] = _CLONE_PLAN_ERROR
                print(f"[WARN]  TTS | Voice cloning not available for user {user_id[:8]}: {msg}")
                print(f"[WARN]  TTS | Upgrade your ElevenLabs plan to enable IVC. Using default voice.")
            else:
                _voice_clone_cache[user_id] = _CLONE_FAILED
                print(f"[WARN]  TTS | Voice clone failed for user {user_id[:8]}: {msg} — will retry next poll")
            return None


# ── Audio helpers ──────────────────────────────────────────────────────────────

def _normalize(audio: np.ndarray) -> np.ndarray:
    peak = np.max(np.abs(audio))
    return audio / peak if peak > 1e-6 else audio


def _pcm_bytes_to_twilio_frames(raw_pcm: bytes) -> Generator[bytes, None, None]:
    """Convert raw PCM16-LE bytes at 8 kHz → 320-byte Twilio frames."""
    if not raw_pcm:
        return

    arr = np.frombuffer(raw_pcm, dtype=np.int16).astype(np.float32) / 32768.0
    if arr.size == 0:
        return

    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    arr = _normalize(arr)
    pcm = (arr * 32767).clip(-32767, 32767).astype(np.int16).tobytes()

    n_complete = (len(pcm) // TWILIO_FRAME_BYTES) * TWILIO_FRAME_BYTES
    for i in range(0, n_complete, TWILIO_FRAME_BYTES):
        yield pcm[i:i + TWILIO_FRAME_BYTES]

    tail = pcm[n_complete:]
    if tail:
        yield tail + b"\x00" * (TWILIO_FRAME_BYTES - len(tail))


# ── Sentence splitter ──────────────────────────────────────────────────────────

def _split_sentences(text: str) -> list[str]:
    """
    Split text into chunks for ElevenLabs synthesis.

    Strategy: keep the whole response as ONE chunk unless it exceeds 400 chars.
    Splitting into multiple sentences means multiple ElevenLabs round-trips,
    each adding ~300-600ms latency. For typical agent responses (<300 chars)
    a single call is always faster.
    Only split long responses so ElevenLabs doesn't time out on very large inputs.
    """
    text = text.strip()
    if not text:
        return []
    if len(text) <= 400:
        return [text]

    # Long response: split on sentence boundaries and merge greedily up to 400 chars
    parts = re.split(r'(?<=[.!?;])\s+', text)
    chunks: list[str] = []
    current = ""
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if not current:
            current = part
        elif len(current) + 1 + len(part) <= 400:
            current += " " + part
        else:
            chunks.append(current)
            current = part
    if current:
        chunks.append(current)
    return chunks or [text]


# ── ElevenLabs synthesis ───────────────────────────────────────────────────────

# eleven_flash_v2_5 supported language codes (32 languages, confirmed from EL docs).
# Source: https://elevenlabs.io/docs/overview/models
# Languages NOT in this set (e.g. Urdu) must omit language_code entirely —
# ElevenLabs auto-detects from the text/script, which works correctly for Urdu.
_EL_SUPPORTED_LANG_CODES = frozenset({
    "en",   # English
    "ar",   # Arabic
    "zh",   # Chinese (Mandarin)
    "de",   # German
    "hi",   # Hindi
    "fr",   # French
    "ko",   # Korean
    "pt",   # Portuguese
    "it",   # Italian
    "es",   # Spanish
    "id",   # Indonesian
    "nl",   # Dutch
    "tr",   # Turkish
    "fil",  # Filipino / Tagalog
    "pl",   # Polish
    "sv",   # Swedish
    "bg",   # Bulgarian
    "ro",   # Romanian
    "cs",   # Czech
    "el",   # Greek
    "fi",   # Finnish
    "hr",   # Croatian
    "ms",   # Malay
    "sk",   # Slovak
    "da",   # Danish
    "ta",   # Tamil
    "uk",   # Ukrainian
    "ru",   # Russian
    "hu",   # Hungarian
    "no",   # Norwegian
    "vi",   # Vietnamese
    "ja",   # Japanese
})

# Map full language names and aliases → ISO/BCP-47 codes used by ElevenLabs.
# "tl" (Deepgram/internal code for Tagalog) → "fil" (ElevenLabs uses "fil").
# "ur" (Urdu) is intentionally absent from _EL_SUPPORTED_LANG_CODES so it returns None.
_LANG_ALIAS_TO_CODE = {
    "english":    "en",  "arabic":     "ar",  "chinese":    "zh",
    "mandarin":   "zh",  "french":     "fr",  "spanish":    "es",
    "german":     "de",  "portuguese": "pt",  "italian":    "it",
    "japanese":   "ja",  "hindi":      "hi",  "urdu":       "ur",
    "tagalog":    "fil", "filipino":   "fil", "tl":         "fil",
    "korean":     "ko",  "russian":    "ru",  "turkish":    "tr",
    "dutch":      "nl",  "polish":     "pl",  "swedish":    "sv",
    "thai":       "th",  "vietnamese": "vi",  "ukrainian":  "uk",
}


def _get_el_lang_code(language: str) -> Optional[str]:
    """
    Return the ElevenLabs language_code for the given language, or None if
    eleven_flash_v2_5 does not support an explicit code for it.
    None means the language requires eleven_multilingual_v2 instead.
    """
    raw = (language or "en").strip().lower().split("-")[0]
    code = _LANG_ALIAS_TO_CODE.get(raw, raw)
    return code if code in _EL_SUPPORTED_LANG_CODES else None


def _synth_sentence_stream(
    sentence:   str,
    voice_id:   str,
    stop_event: threading.Event,
    language:   str = "en",
) -> Generator[bytes, None, None]:
    """Stream one sentence via ElevenLabs → raw PCM16 bytes at 8 kHz.

    Model selection:
      eleven_flash_v2_5     — 32 supported languages (~75ms latency)
      eleven_multilingual_v2 — all other languages (e.g. Urdu) that flash doesn't support.
                               Slightly higher latency but correct pronunciation guaranteed.
    """
    client  = _get_el_client()
    el_lang = _get_el_lang_code(language)

    # flash v2.5 only for its 32 supported languages; multilingual v2 for everything else.
    # Using flash for an unsupported language omits language_code and relies on
    # auto-detection, which is unreliable — multilingual v2 handles it properly.
    if el_lang:
        model_id = "eleven_flash_v2_5"
    else:
        model_id = "eleven_multilingual_v2"

    from elevenlabs import VoiceSettings
    stream_kwargs = dict(
        voice_id=voice_id,
        text=sentence,
        model_id=model_id,
        output_format="pcm_8000",
        voice_settings=VoiceSettings(
            stability=0.50,
            similarity_boost=0.75,
            style=0.0,
            use_speaker_boost=False,
        ),
    )

    if el_lang:
        # flash v2.5: pass explicit language_code + streaming latency optimization
        stream_kwargs["language_code"] = el_lang
        # optimize_streaming_latency=4: max reduction; safe because LLM output
        # is already clean text (no abbreviations needing EL's text normalizer).
        stream_kwargs["optimize_streaming_latency"] = 4
    # multilingual v2 does not support optimize_streaming_latency or language_code

    audio_stream = client.text_to_speech.stream(**stream_kwargs)

    for chunk in audio_stream:
        if stop_event.is_set():
            return
        if chunk:
            yield chunk


# ── Public class ───────────────────────────────────────────────────────────────

class TTS:
    """
    Low-latency streaming TTS for Twilio using ElevenLabs.

    Interface:
      stream_8k_pcm(text, language, user_id, audio_url) → Generator[bytes]
      generate_8k_pcm(text, language, user_id, audio_url) → bytes
      say(text, language, user_id, audio_url) → None

    Architecture: producer thread → bounded queue → consumer generator.
    Multiple concurrent calls each get their own producer thread + queue —
    fully isolated, no shared mutable state between calls.
    Barge-in (stop_event) lets the producer exit without draining the queue.
    """

    def __init__(self, model_name: str = "", speaker: str = ""):
        # Pre-warm shared client — zero init overhead on first real call
        if _env("ELEVENLABS_API_KEY"):
            try:
                _get_el_client()
            except Exception as e:
                log.warning("TTS pre-warm failed: %s", e)

    def stream_8k_pcm(
        self,
        text:      str,
        language:  str = "en",
        user_id:   str = "",
        audio_url: str = "",
    ) -> Generator[bytes, None, None]:
        """
        Yield 320-byte PCM16 frames at 8 kHz.

        Voice priority (when audio_url is set):
          1. ElevenLabs cloned voice (IVC) — cached after first clone
          2. LMNT cloned voice — fallback when ElevenLabs IVC unavailable
          3. ElevenLabs default voice — final fallback (no clone at all)

        When audio_url is NOT set:
          → ElevenLabs default voice (lang override or global default)
        """
        if not text or not text.strip():
            return

        # ── Voice resolution ──────────────────────────────────────────────────
        use_lmnt     = False
        lmnt_voice   = None
        el_voice_id  = None

        if audio_url and user_id:
            # Try ElevenLabs IVC first
            el_plan_blocked = _voice_clone_cache.get(user_id) == _CLONE_PLAN_ERROR
            if not el_plan_blocked:
                try:
                    el_voice_id = _get_or_create_cloned_voice(user_id, audio_url)
                except Exception as e:
                    log.warning("EL clone lookup error: %s", e)

            if not el_voice_id:
                # ElevenLabs clone unavailable — try LMNT
                try:
                    from brain.tts_lmnt import (
                        get_or_create_lmnt_voice,
                        stream_lmnt_8k_pcm,
                        LMNT_CLONE_ERROR,
                        _lmnt_clone_cache,
                    )
                    lmnt_blocked = _lmnt_clone_cache.get(user_id) == LMNT_CLONE_ERROR
                    if not lmnt_blocked:
                        lmnt_voice = get_or_create_lmnt_voice(user_id, audio_url)
                    if lmnt_voice:
                        use_lmnt = True
                        print(f"[TTS]  Using LMNT cloned voice for user {user_id[:8]}")
                    else:
                        print(f"[TTS]  Both EL+LMNT clones unavailable — using EL default voice")
                except Exception as e:
                    log.warning("LMNT clone lookup error: %s — using EL default", e)

        # ── LMNT path (cloned voice via LMNT) ────────────────────────────────
        if use_lmnt and lmnt_voice:
            try:
                _stop = threading.Event()
                yield from stream_lmnt_8k_pcm(text, lmnt_voice, language, _stop)
                return
            except Exception as e:
                log.error("LMNT stream failed: %s — falling back to EL default", e)
                # Fall through to ElevenLabs default below

        # ── ElevenLabs path (cloned or default voice) ─────────────────────────
        voice_id = el_voice_id or _get_voice_for_language(language)

        sentences  = _split_sentences(text)
        # Queue sized to buffer ~4 seconds of audio ahead of playback
        frame_q    = queue.Queue(maxsize=200)
        stop_event = threading.Event()

        def _producer():
            # carry: leftover PCM bytes that didn't fill a complete frame yet.
            # Kept across ElevenLabs chunks so frames are always exactly 320 bytes
            # with no click artifacts at chunk boundaries.
            carry = bytearray()

            def _flush_carry(final: bool = False):
                nonlocal carry
                while len(carry) >= TWILIO_FRAME_BYTES:
                    frame = bytes(carry[:TWILIO_FRAME_BYTES])
                    del carry[:TWILIO_FRAME_BYTES]
                    if stop_event.is_set():
                        return
                    try:
                        frame_q.put(frame, timeout=0.5)
                    except queue.Full:
                        if stop_event.is_set():
                            return
                if final and carry:
                    # Pad last frame to exactly 320 bytes
                    frame = bytes(carry) + b"\x00" * (TWILIO_FRAME_BYTES - len(carry))
                    carry.clear()
                    try:
                        frame_q.put(frame, timeout=0.5)
                    except queue.Full:
                        pass

            try:
                for sentence in sentences:
                    if stop_event.is_set():
                        break
                    if not sentence.strip():
                        continue
                    try:
                        for chunk in _synth_sentence_stream(sentence, voice_id, stop_event, language):
                            if stop_event.is_set():
                                return
                            if not chunk:
                                continue
                            # ElevenLabs PCM16 is already properly leveled — append raw.
                            # Per-chunk normalization causes volume pumping and crackle
                            # because tiny chunks have wildly different peak values.
                            carry.extend(chunk)
                            _flush_carry(final=False)
                    except Exception as e:
                        log.error("ElevenLabs stream error: %s", e)
                        continue

                # Flush any remaining bytes as the final padded frame
                if not stop_event.is_set():
                    _flush_carry(final=True)

            except Exception as e:
                log.error("TTS producer error: %s", e)
            finally:
                if not stop_event.is_set():
                    try:
                        frame_q.put_nowait(_STREAM_DONE)
                    except queue.Full:
                        pass

        t = threading.Thread(target=_producer, daemon=True)
        t.start()

        try:
            while True:
                try:
                    frame = frame_q.get(timeout=20.0)
                except queue.Empty:
                    log.warning("TTS queue timeout — ElevenLabs stalled or no audio")
                    break
                if frame is _STREAM_DONE:
                    break
                yield frame
        finally:
            stop_event.set()
            t.join(timeout=2.0)

    def generate_8k_pcm(
        self,
        text:      str,
        language:  str = "en",
        user_id:   str = "",
        audio_url: str = "",
    ) -> bytes:
        if not text or not text.strip():
            return b""
        return b"".join(self.stream_8k_pcm(text, language, user_id, audio_url))

    def say(
        self,
        text:      str,
        language:  str = "en",
        user_id:   str = "",
        audio_url: str = "",
    ) -> None:
        """Local mic playback for testing."""
        import sounddevice as sd
        pcm   = self.generate_8k_pcm(text, language, user_id, audio_url)
        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        sd.play(audio, samplerate=TWILIO_SR)
        sd.wait()
