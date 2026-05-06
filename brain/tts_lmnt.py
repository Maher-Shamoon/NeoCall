# brain/tts_lmnt.py
"""
LMNT TTS — voice-clone fallback when ElevenLabs IVC is unavailable.

Used ONLY when:
  1. audioFileUrl is set for the business (voice cloning requested), AND
  2. ElevenLabs rejected the clone (plan restriction, quota, etc.)

Design principle — CALLS ARE NEVER BLOCKED:
  - Voice clone creation/training runs in a background thread.
  - Until the clone is ready, get_or_create_lmnt_voice() returns None
    and the caller falls back to ElevenLabs default voice silently.
  - Once the background thread marks the clone ready in _lmnt_clone_cache,
    ALL subsequent calls automatically pick up the cloned voice.
  - Same applies when audioFileUrl changes: old clone evicted, background
    re-clone fires, calls use EL default in the meantime.

Public API:
  get_or_create_lmnt_voice(user_id, audio_url) -> Optional[str]
      Returns cached voice_id if ready, else kicks off background training
      and returns None (caller falls back to EL default).

  stream_lmnt_8k_pcm(text, voice_id, language, stop_event) -> Generator[bytes]
      Yields 320-byte PCM16-LE frames at 8 kHz (Twilio format).

  evict_lmnt_clone(user_id) -> None
      Remove a user's clone from cache and restart background training.

Sentinels in _lmnt_clone_cache:
  LMNT_CLONE_TRAINING — background thread running, not ready yet
  LMNT_CLONE_FAILED   — transient failure, retry on next poll
  LMNT_CLONE_ERROR    — permanent failure (bad key, plan), do not retry
"""

import logging
import os
import pathlib
import queue
import tempfile
import threading
import time
from typing import Generator, Optional

log = logging.getLogger("neocall.tts_lmnt")

TWILIO_SR          = 8_000
TWILIO_FRAME_BYTES = 320       # 160 samples × 2 bytes = 20 ms @ 8 kHz PCM16

_STREAM_DONE = object()

# Sentinels stored in _lmnt_clone_cache
LMNT_CLONE_TRAINING = "_LMNT_TRAINING"  # background thread running — use EL default
LMNT_CLONE_FAILED   = "_LMNT_FAILED"   # transient failure — retry next poll
LMNT_CLONE_ERROR    = "_LMNT_ERROR"    # permanent failure — do not retry

_SENTINELS = {LMNT_CLONE_TRAINING, LMNT_CLONE_FAILED, LMNT_CLONE_ERROR}


def _env(key: str, default: str = "") -> str:
    return os.getenv(key, default).split("#")[0].strip()


# ── LMNT client cache ──────────────────────────────────────────────────────────

_lmnt_client      = None
_lmnt_client_lock = threading.Lock()


def _get_lmnt_client():
    global _lmnt_client
    if _lmnt_client is not None:
        return _lmnt_client
    with _lmnt_client_lock:
        if _lmnt_client is not None:
            return _lmnt_client
        try:
            from lmnt import Lmnt
        except ImportError:
            raise RuntimeError("lmnt package not installed — run: pip install lmnt")
        api_key = _env("LMNT_API_KEY")
        if not api_key:
            raise RuntimeError("LMNT_API_KEY not set")
        _lmnt_client = Lmnt(api_key=api_key)
        print("[ OK ]  LMNT | Client initialised")
    return _lmnt_client


def _lmnt_available() -> bool:
    if not _env("LMNT_API_KEY"):
        return False
    try:
        import lmnt  # noqa
        return True
    except ImportError:
        return False


# ── Voice clone cache ──────────────────────────────────────────────────────────

_lmnt_clone_cache: dict[str, str] = {}   # user_id → voice_id | sentinel
_lmnt_clone_lock  = threading.Lock()


def _extract_lmnt_error(e: Exception) -> tuple[str, bool]:
    """Return (short_message, is_permanent)."""
    err_str = str(e)
    status  = getattr(e, "status_code", None) or getattr(e, "status", None)
    permanent = status in (401, 402, 403) or any(k in err_str.lower() for k in (
        "unauthorized", "forbidden", "payment", "quota", "plan",
        "not allowed", "invalid api", "api key",
    ))
    msg = err_str[:150]
    try:
        import re as _re
        m = _re.search(r'"message":\s*"([^"]+)"', err_str)
        if not m:
            m = _re.search(r"'message':\s*'([^']+)'", err_str)
        if m:
            msg = m.group(1)
    except Exception:
        pass
    return msg, permanent


def _is_training_error(err_str: str) -> bool:
    s = err_str.lower()
    return "not done training" in s or ("training" in s and "400" in s)


# ── Background training poller ─────────────────────────────────────────────────

_LMNT_STUCK_THRESHOLD = 900   # 15 min — delete & recreate if still preparing


def _bg_wait_and_cache(user_id: str, voice_id: str, audio_url: str) -> None:
    """
    Background thread: polls LMNT every 10s until the voice is 'ready',
    then writes the voice_id into _lmnt_clone_cache.
    Calls are NOT blocked — they use EL default until this thread finishes.

    If preparing after 15 min, deletes the stuck clone and retriggers creation.
    If not ready within 30 minutes total, marks LMNT_CLONE_FAILED.
    """
    label    = user_id[:8]
    start    = time.monotonic()
    deadline = start + 1800  # 30 minute ceiling
    attempt  = 0

    print(f"[LOAD]  LMNT | Background training watch started: user {label} → {voice_id}")
    print(f"[INFO]  LMNT | Calls for user {label} will use ElevenLabs default voice "
          f"until LMNT clone is ready")

    while time.monotonic() < deadline:
        time.sleep(10)
        attempt += 1
        elapsed = int(time.monotonic() - start)
        try:
            client = _get_lmnt_client()
            v      = client.voices.retrieve(voice_id)
            state  = getattr(v, "state", "")
            print(f"[LOAD]  LMNT | Training check #{attempt} ({elapsed}s): "
                  f"user {label} state={state}")
            if state == "ready":
                with _lmnt_clone_lock:
                    _lmnt_clone_cache[user_id] = voice_id
                print(f"[ OK ]  LMNT | Clone ready — user {label} → {voice_id}")
                print(f"[ OK ]  LMNT | Calls for user {label} will now use LMNT cloned voice")
                return
            # Stuck in preparing too long — delete and recreate
            if elapsed >= _LMNT_STUCK_THRESHOLD and state == "preparing":
                print(f"[WARN]  LMNT | Clone stuck in preparing for {elapsed}s — "
                      f"deleting and recreating for user {label}")
                try:
                    client.voices.delete(voice_id)
                    print(f"[INFO]  LMNT | Stuck clone {voice_id} deleted")
                except Exception as del_e:
                    log.warning("LMNT delete stuck clone error: %s", del_e)
                # Reset to FAILED so get_or_create_lmnt_voice() recreates it
                with _lmnt_clone_lock:
                    if _lmnt_clone_cache.get(user_id) == LMNT_CLONE_TRAINING:
                        _lmnt_clone_cache[user_id] = LMNT_CLONE_FAILED
                print(f"[INFO]  LMNT | Cache reset — recreation will trigger on next call")
                return
        except Exception as e:
            msg, _ = _extract_lmnt_error(e)
            log.warning("LMNT training check error: %s", msg)

    # Timed out
    with _lmnt_clone_lock:
        if _lmnt_clone_cache.get(user_id) == LMNT_CLONE_TRAINING:
            _lmnt_clone_cache[user_id] = LMNT_CLONE_FAILED
    print(f"[WARN]  LMNT | Training timed out (30 min) for user {label} — "
          f"will retry next poll cycle")


def _start_bg_training_watch(user_id: str, voice_id: str, audio_url: str) -> None:
    """Mark cache as TRAINING and start background polling thread."""
    with _lmnt_clone_lock:
        _lmnt_clone_cache[user_id] = LMNT_CLONE_TRAINING
    t = threading.Thread(
        target=_bg_wait_and_cache,
        args=(user_id, voice_id, audio_url),
        daemon=True,
    )
    t.start()


# ── Main public function ───────────────────────────────────────────────────────

def get_or_create_lmnt_voice(user_id: str, audio_url: str) -> Optional[str]:
    """
    Return a cached LMNT voice_id if it is ready, else None.

    Never blocks — if training is in progress or the clone hasn't been created
    yet, kicks off a background thread and returns None immediately so the
    caller falls back to ElevenLabs default voice for this call.

    Steps:
      1. Cache hit with ready voice_id → return immediately (zero latency).
      2. TRAINING sentinel → background thread already running, return None.
      3. ERROR sentinel → permanent failure, return None.
      4. FAILED / empty → try to find/create clone, start bg training if needed.
    """
    if not user_id or not audio_url:
        return None
    if not _lmnt_available():
        return None

    # Fast path outside lock
    cached = _lmnt_clone_cache.get(user_id)
    if cached == LMNT_CLONE_ERROR:
        return None
    if cached == LMNT_CLONE_TRAINING:
        return None   # background thread running — use EL default for now
    if cached and cached not in _SENTINELS:
        return cached  # ready voice_id

    with _lmnt_clone_lock:
        cached = _lmnt_clone_cache.get(user_id)
        if cached == LMNT_CLONE_ERROR:
            return None
        if cached == LMNT_CLONE_TRAINING:
            return None
        if cached and cached not in _SENTINELS:
            return cached

        # Need to create/find clone — do the minimal sync work here then hand off
        try:
            client     = _get_lmnt_client()
            voice_name = f"neocall_{user_id}"

            # Check if a clone already exists on LMNT
            found_vid   = None
            found_state = None
            try:
                for v in (client.voices.list() or []):
                    if getattr(v, "name", "") == voice_name:
                        found_vid   = getattr(v, "id",    "")
                        found_state = getattr(v, "state", "")
                        break
            except Exception as e:
                msg, _ = _extract_lmnt_error(e)
                log.warning("LMNT list voices error: %s", msg)

            if found_vid:
                if found_state == "ready":
                    # Already ready — cache and return immediately
                    _lmnt_clone_cache[user_id] = found_vid
                    print(f"[ OK ]  LMNT | Existing clone ready: "
                          f"user {user_id[:8]} → {found_vid}")
                    print(f"[ OK ]  LMNT | Calls for user {user_id[:8]} "
                          f"will use LMNT cloned voice")
                    return found_vid
                else:
                    # Still training — start background watcher, return None
                    print(f"[INFO]  LMNT | Existing clone still training: "
                          f"user {user_id[:8]} → {found_vid}")
                    _lmnt_clone_cache[user_id] = LMNT_CLONE_TRAINING
                    # Release lock before starting thread
                    threading.Thread(
                        target=_bg_wait_and_cache,
                        args=(user_id, found_vid, audio_url),
                        daemon=True,
                    ).start()
                    return None

            # No clone exists — upload audio and create one, then watch in bg
            print(f"[LOAD]  LMNT | Creating new voice clone for user {user_id[:8]}...")
            _lmnt_clone_cache[user_id] = LMNT_CLONE_TRAINING

        except Exception as e:
            msg, permanent = _extract_lmnt_error(e)
            if permanent:
                _lmnt_clone_cache[user_id] = LMNT_CLONE_ERROR
                print(f"[WARN]  LMNT | Permanent error for user {user_id[:8]}: {msg} "
                      f"— using EL default voice permanently")
            else:
                _lmnt_clone_cache[user_id] = LMNT_CLONE_FAILED
                print(f"[WARN]  LMNT | Init error for user {user_id[:8]}: {msg} "
                      f"— will retry next poll")
            return None

    # Outside lock: download audio and call voices.create() then start bg watcher.
    # This runs synchronously but is only reached once per user (first time setup).
    # Subsequent calls hit the cache before reaching here.
    def _create_and_watch():
        label = user_id[:8]
        try:
            import requests as _req
            r = _req.get(audio_url, timeout=30)
            r.raise_for_status()
            audio_bytes  = r.content
            content_type = r.headers.get("content-type", "audio/mpeg").split(";")[0].strip()
            url_lower    = audio_url.lower().split("?")[0]

            if url_lower.endswith(".wav") or "wav" in content_type:
                ext = "wav"
            elif url_lower.endswith(".mp4") or "mp4" in content_type:
                ext = "mp4"
            elif url_lower.endswith(".m4a") or "m4a" in content_type:
                ext = "m4a"
            elif url_lower.endswith(".webm") or "webm" in content_type:
                ext = "webm"
            else:
                ext = "mp3"

            tmp_path = None
            try:
                with tempfile.NamedTemporaryFile(suffix=f".{ext}", delete=False) as tmp:
                    tmp.write(audio_bytes)
                    tmp_path = pathlib.Path(tmp.name)

                client     = _get_lmnt_client()
                voice_name = f"neocall_{user_id}"
                resp       = client.voices.create(
                    name=voice_name,
                    files=[tmp_path],
                    enhance=True,
                )
            finally:
                if tmp_path:
                    try:
                        tmp_path.unlink(missing_ok=True)
                    except Exception:
                        pass

            raw_id = getattr(resp, "id", None)
            if not raw_id:
                raise RuntimeError(f"LMNT create returned no id: {resp}")

            init_state = getattr(resp, "state", "training")
            print(f"[LOAD]  LMNT | Voice upload done: user {label} → {raw_id} "
                  f"(state={init_state})")

            if init_state == "ready":
                with _lmnt_clone_lock:
                    _lmnt_clone_cache[user_id] = raw_id
                print(f"[ OK ]  LMNT | Clone ready immediately: user {label} → {raw_id}")
                print(f"[ OK ]  LMNT | Calls for user {label} will use LMNT cloned voice")
            else:
                # Start background training watcher (cache already set to TRAINING)
                _bg_wait_and_cache(user_id, raw_id, audio_url)

        except Exception as e:
            msg, permanent = _extract_lmnt_error(e)
            with _lmnt_clone_lock:
                if permanent:
                    _lmnt_clone_cache[user_id] = LMNT_CLONE_ERROR
                    print(f"[WARN]  LMNT | Permanent clone error for user {label}: {msg} "
                          f"— using EL default voice permanently")
                else:
                    _lmnt_clone_cache[user_id] = LMNT_CLONE_FAILED
                    print(f"[WARN]  LMNT | Clone creation failed for user {label}: {msg} "
                          f"— will retry next poll")

    threading.Thread(target=_create_and_watch, daemon=True).start()
    return None   # caller uses EL default while background thread runs


# ── Language code mapping ──────────────────────────────────────────────────────

_LMNT_LANG_CODES = frozenset({
    "auto", "ar", "de", "en", "es", "fr", "hi", "id", "it", "ja",
    "ko", "nl", "pl", "pt", "ru", "sv", "th", "tr", "uk", "ur", "vi", "zh",
})

_LANG_NAME_TO_CODE = {
    "english": "en", "arabic": "ar", "german": "de", "spanish": "es",
    "french": "fr", "hindi": "hi", "indonesian": "id", "italian": "it",
    "japanese": "ja", "korean": "ko", "dutch": "nl", "polish": "pl",
    "portuguese": "pt", "russian": "ru", "swedish": "sv", "thai": "th",
    "turkish": "tr", "ukrainian": "uk", "urdu": "ur", "vietnamese": "vi",
    "chinese": "zh", "mandarin": "zh",
}


def _lmnt_lang_code(language: str) -> Optional[str]:
    raw  = (language or "en").strip().lower().split("-")[0]
    code = _LANG_NAME_TO_CODE.get(raw, raw)
    return code if code in _LMNT_LANG_CODES else None


# ── LMNT streaming synthesis ───────────────────────────────────────────────────

def stream_lmnt_8k_pcm(
    text:       str,
    voice_id:   str,
    language:   str                    = "en",
    stop_event: Optional[threading.Event] = None,
) -> Generator[bytes, None, None]:
    """
    Stream speech from LMNT → yield 320-byte PCM16-LE frames at 8 kHz.
    Uses format='pcm_s16le' + sample_rate=8000 — no resampling needed.
    Producer thread + bounded queue pattern (same as ElevenLabs TTS).
    """
    if not text or not text.strip():
        return
    if stop_event is None:
        stop_event = threading.Event()

    frame_q = queue.Queue(maxsize=200)
    lang    = _lmnt_lang_code(language)

    def _producer():
        carry = bytearray()

        def _flush_carry(final: bool = False):
            nonlocal carry
            while len(carry) >= TWILIO_FRAME_BYTES:
                if stop_event.is_set():
                    return
                frame = bytes(carry[:TWILIO_FRAME_BYTES])
                del carry[:TWILIO_FRAME_BYTES]
                try:
                    frame_q.put(frame, timeout=0.5)
                except queue.Full:
                    if stop_event.is_set():
                        return
            if final and carry:
                frame = bytes(carry) + b"\x00" * (TWILIO_FRAME_BYTES - len(carry))
                carry.clear()
                try:
                    frame_q.put(frame, timeout=0.5)
                except queue.Full:
                    pass

        try:
            client = _get_lmnt_client()
            synth_kwargs: dict = dict(
                text=text,
                voice=voice_id,
                format="pcm_s16le",
                sample_rate=8000,
            )
            if lang:
                synth_kwargs["language"] = lang

            with client.speech.with_streaming_response.generate(
                **synth_kwargs
            ) as response:
                for chunk in response.iter_bytes(chunk_size=640):
                    if stop_event.is_set():
                        return
                    if not chunk:
                        continue
                    carry.extend(chunk)
                    _flush_carry(final=False)

            if not stop_event.is_set():
                _flush_carry(final=True)

        except Exception as e:
            err_str = str(e)
            if _is_training_error(err_str):
                # Voice still training — evict to TRAINING so bg watcher picks it up
                log.warning("LMNT voice still training during synthesis — "
                            "falling back to EL default next turn")
                with _lmnt_clone_lock:
                    for uid, vid in list(_lmnt_clone_cache.items()):
                        if vid == voice_id:
                            _lmnt_clone_cache[uid] = LMNT_CLONE_TRAINING
                            break
            else:
                log.error("LMNT stream error: %s", err_str[:120])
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
                log.warning("LMNT TTS queue timeout — stalled or no audio")
                break
            if frame is _STREAM_DONE:
                break
            yield frame
    finally:
        stop_event.set()
        t.join(timeout=2.0)


# ── Cache eviction ─────────────────────────────────────────────────────────────

def evict_lmnt_clone(user_id: str) -> None:
    """
    Remove a user's LMNT clone from cache AND delete it from LMNT's servers
    (called by config poller on URL change) so the next call to
    get_or_create_lmnt_voice() creates a fresh clone from the new audio file.
    """
    with _lmnt_clone_lock:
        old_voice_id = _lmnt_clone_cache.pop(user_id, None)

    # Resolve sentinel → no real voice_id to delete
    if old_voice_id in _SENTINELS or not old_voice_id:
        print(f"[DB]   [{user_id[:8]}] LMNT voice clone cache evicted (no server clone to delete)")
        return

    # Delete the old clone from LMNT's servers so a new one gets created
    try:
        client      = _get_lmnt_client()
        voice_name  = f"neocall_{user_id}"
        # Confirm the voice_id still exists and belongs to this user before deleting
        found_id = None
        for v in (client.voices.list() or []):
            if getattr(v, "name", "") == voice_name:
                found_id = getattr(v, "id", "")
                break
        if found_id:
            client.voices.delete(found_id)
            print(f"[ OK ]  LMNT | Old clone deleted from server: user {user_id[:8]} → {found_id}")
        else:
            print(f"[DB]   [{user_id[:8]}] LMNT cache evicted (voice not found on server)")
    except Exception as e:
        msg, _ = _extract_lmnt_error(e)
        print(f"[WARN]  LMNT | Could not delete old clone for {user_id[:8]}: {msg}")
