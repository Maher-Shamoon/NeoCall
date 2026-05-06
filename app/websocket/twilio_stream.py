# app/websocket/twilio_stream.py
import base64
import json
import random
import time
import asyncio
import audioop
import os
import threading
from datetime import datetime, timezone

import numpy as np
import webrtcvad

from fastapi import WebSocket

from brain.call_analyzer import analyze_call
from brain.vectorstore import resolve_user_id, _get_db as _get_vstore_db
from app.core.config import settings
from app.core.database import mongodb
from app.core.broadcaster import broadcaster
from app.services.model_manager import model_manager
from brain.asr import transcribe_audio
from brain.live_voice_loop import ask_brain
from brain.db_tool import get_company_db_url, get_audio_url, needs_db_lookup
from brain.localization import (
    get_hold_messages,
    get_greeting,
    get_unknown_number_message,
    get_silence_prompt,
    get_closing_message,
    get_goodbye_message,
    get_repeat_warn_message,
    get_llm_timeout_message,
    _normalize as _ln,
)

# Separate barge-in thresholds for each TTS engine.
# ElevenLabs and LMNT output at different loudness levels — using the same
# threshold for both causes false barge-ins with the louder LMNT audio.
# The active threshold is selected per-call once we know which TTS is in use.
BARGE_ENERGY_THRESHOLD_EL   = float(os.getenv("BARGE_ENERGY_THRESHOLD_EL",   "1200"))
BARGE_ENERGY_THRESHOLD_LMNT = float(os.getenv("BARGE_ENERGY_THRESHOLD_LMNT", "2500"))

_HANGUP_KEYWORDS = (
    "hang up", "goodbye", "bye bye", "good bye", "bye",
    "خدا حافظ", "اللہ حافظ", "الوداع", "خدا حافظ",
    "अलविदा", "ख़ुदा हाफ़िज़", "खुदा हाफिज", "अल्लाह हाफ़िज़",
    "au revoir", "à bientôt",
    "adiós", "adios", "hasta luego",
    "tchau", "até logo", "adeus",
    "arrivederci", "ciao",
)

# Standalone "bye" / short farewell phrases — require whole-word match
_HANGUP_EXACT = frozenset({"bye", "goodbye", "ok bye", "alright bye", "thanks bye"})


def _is_hangup(text: str, history: list) -> bool:
    """
    Returns True if the user intends to end the call.
    Two-stage check:
      1. Fast keyword match (zero latency).
      2. If history >= 2 turns and text is ambiguous, check via LLM.
    """
    lowered = text.lower().strip()

    # Stage 1 — exact / substring keywords
    for kw in _HANGUP_KEYWORDS:
        if kw in lowered:
            return True
    # Whole-word match for short ambiguous words like "bye"
    import re as _re
    for phrase in _HANGUP_EXACT:
        if _re.search(rf"\b{_re.escape(phrase)}\b", lowered):
            return True

    # Stage 2 — LLM intent check when history is rich enough
    if len(history) < 2:
        return False
    try:
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_core.output_parsers import StrOutputParser
        from brain.graph import _get_llm  # reuse cached client — no per-call rebuild

        recent = history[-4:]
        ctx    = "\n".join(
            f"{'User' if t['role']=='user' else 'Agent'}: {t['content']}"
            for t in recent
        )
        prompt = ChatPromptTemplate.from_template(
            "Conversation:\n{ctx}\n\nLatest message: \"{msg}\"\n"
            "Is the user clearly ending the call (goodbye/done/hanging up)? "
            "Answer NO if still asking questions or engaged.\n"
            "Reply: YES or NO only."
        )
        result = (prompt | _get_llm(0) | StrOutputParser()).invoke({"ctx": ctx, "msg": text})
        return result.strip().upper().startswith("YES")
    except Exception:
        return False


def _resolve_user(neocall_number: str) -> str:
    if not neocall_number:
        return ""
    return resolve_user_id(neocall_number) or ""


def _now_iso():
    return datetime.now(timezone.utc).isoformat()


def _fetch_ai_config(user_id: str) -> dict:
    """
    Returns config dict from aiconfigs collection:
      primary_language, secondary_language, auto_detect, audio_url
    Falls back to sensible defaults on any error.
    """
    defaults = {
        "primary_language":   "en",
        "secondary_language": "en",
        "auto_detect":        True,
        "audio_url":          "",
    }
    try:
        from bson import ObjectId as _OID
        db  = _get_vstore_db()
        doc = db["aiconfigs"].find_one(
            {"userId": _OID(user_id)},
            {"preferences": 1, "audioFileUrl": 1}
        )
        if not doc:
            return defaults
        prefs = doc.get("preferences", {}) or {}
        primary   = (prefs.get("primaryLanguage")   or "English").strip()
        secondary = (prefs.get("secondaryLanguage") or "None").strip()
        auto      = bool(prefs.get("autoDetectLanguage", True))
        audio     = (doc.get("audioFileUrl") or "").strip()
        return {
            "primary_language":   primary,
            "secondary_language": secondary,
            "auto_detect":        auto,
            "audio_url":          audio,
            "preferences":        prefs,   # full snapshot for persona / greeting
        }
    except Exception as e:
        print(f"[WARN] _fetch_ai_config: {e}")
        return defaults


def _fetch_company_name(neocall_number: str) -> str:
    try:
        db  = _get_vstore_db()
        doc = db["users"].find_one(
            {"neoCallPhoneNumber": neocall_number},
            {"company": 1}
        )
        if doc:
            return doc.get("company", "") or "our company"
    except Exception:
        pass
    return "our company"


def _banner(label: str, width: int = 60) -> str:
    inner = f"  {label}  "
    side  = "═" * max(0, (width - len(inner)) // 2)
    return f"\n╔{'═' * (width - 2)}╗\n║{side}{inner}{side}║\n╚{'═' * (width - 2)}╝"


def _divider(width: int = 60) -> str:
    return "─" * width


async def handle_media_stream(websocket: WebSocket):
    await websocket.accept()

    audio_buffer   = bytearray()
    speech_buffer  = bytearray()
    stream_sid     = None
    call_sid       = None
    neocall_number = ""
    caller_number  = ""
    user_id        = ""
    call_active    = True
    user_hung_up   = False
    call_type      = "inbound"
    campaign_id    = ""
    contact_id     = ""
    contact_name   = ""
    agent_notes        = ""
    primary_language   = "en"
    secondary_language = "en"
    auto_detect        = True
    audio_url          = ""
    ai_config          = {}   # aiconfigs.preferences snapshot

    conversation_history: list[dict] = []
    MAX_HISTORY_TURNS = 20
    irrelevant_count  = 0

    # ── Last detected language — updated every turn, used for all prompts ────
    # Ensures hold messages, silence prompts, and closing texts are in the
    # same language the caller just used, not hardcoded to primary language.
    last_detected_lang = ""   # empty until first user turn; falls back to primary

    # ── Per-call log tag (set after start event, used in every print) ─────────
    # Makes concurrent call logs distinguishable in the terminal.
    call_tag = "[CALL]"

    # ── Silence-based "anything else?" prompting ──────────────────────────────
    # The 15s window runs ONLY when:
    #   - Agent TTS has finished (not speaking)
    #   - User has not spoken since TTS ended
    #   - Agent is not processing a response
    # silence_eligible_since = None means window is NOT running.
    # It is set to now() ONLY when TTS finishes.
    # It is cleared to None when user speaks OR TTS starts.
    CALLER_SILENCE_TIMEOUT   = float(os.getenv("CALLER_SILENCE_TIMEOUT", "15"))
    silence_eligible_since: float | None = None   # None = window not active
    silence_prompt_fired     = False

    # ── Repeated-question detection ───────────────────────────────────────────
    # If the caller says essentially the same thing 3 consecutive turns,
    # warn once; on the 4th repeat — fire hangup without waiting for more speech.
    _last_texts: list[str] = []    # sliding window of last 4 user utterances
    repeated_count = 0

    vad           = webrtcvad.Vad(settings.VAD_AGGRESSIVENESS)
    sample_rate   = 8000
    frame_size    = int(sample_rate * 20 / 1000) * 2  # 320 bytes = 20ms

    SPEECH_THRESHOLD  = settings.SPEECH_THRESHOLD
    SILENCE_THRESHOLD = settings.SILENCE_THRESHOLD
    MIN_SPEECH_FRAMES = settings.MIN_SPEECH_FRAMES
    BARGE_THRESHOLD   = max(1, SPEECH_THRESHOLD - 1)
    # PCM16 = 2 bytes/sample × 8000 samples/s = 16000 bytes/s
    MAX_SPEECH_BYTES  = 16000 * settings.MAX_SPEECH_SECONDS

    speech_frames      = 0
    silence_frames     = 0
    is_speaking        = False
    speech_frame_count = 0
    barge_frames       = 0
    # Carry buffer: holds audio from short discarded captures so it can be
    # prepended to the next real capture instead of being silently dropped.
    # Cleared after it's merged into a valid capture or after 2 seconds.
    _carry_buffer: bytearray = bytearray()
    _carry_age_frames: int   = 0        # frames elapsed since carry was stored
    _CARRY_MAX_FRAMES: int   = 100      # ~2s of 20ms frames — discard if older

    # Active barge-in threshold — set after voice clone resolution.
    # Defaults to EL threshold; switches to LMNT threshold when LMNT clone is in use.
    active_barge_threshold: float = BARGE_ENERGY_THRESHOLD_EL

    tts_task                       = None
    speech_task: asyncio.Task | None = None
    is_playing_tts                 = False
    is_processing                  = False
    proc_lock                      = asyncio.Lock()
    # Pending audio buffer: captures that arrive while processing is locked
    # get merged here instead of dropped. After the current turn finishes,
    # this buffer is sent as a follow-up turn so no speech is ever lost.
    _pending_audio: bytearray = bytearray()

    call_start      = time.monotonic()
    interrupt_count = 0
    total_turns     = 0
    asr_times: list = []
    llm_times: list = []
    tts_times: list = []

    # ── send_tts ──────────────────────────────────────────────────────────────

    async def send_tts(ws: WebSocket, sid: str, text: str, tts_lang: str = "", _is_hold: bool = False):
        nonlocal is_playing_tts, silence_eligible_since
        # tts_lang: the language the agent is actually speaking this turn.
        # Falls back to primary_language if not specified (e.g. greeting, silence prompts).
        # Always normalize — primary_language may be a full name like "English".
        _lang = _ln(tts_lang or primary_language)
        if not text or not text.strip():
            return

        t0             = time.monotonic()
        is_playing_tts = True
        _completed     = False   # True only if TTS ran to completion (not cancelled)

        try:
            loop    = asyncio.get_running_loop()
            frame_q: asyncio.Queue = asyncio.Queue(maxsize=500)

            def _ts_put(item):
                try:
                    frame_q.put_nowait(item)
                except Exception:
                    pass

            def _produce():
                try:
                    for frame in model_manager.tts.stream_8k_pcm(
                        text, _lang, user_id, audio_url
                    ):
                        if not is_playing_tts:
                            break
                        loop.call_soon_threadsafe(_ts_put, frame)
                except Exception as e:
                    print(f"[TTS]  [WARN] Producer error: {e}")
                finally:
                    loop.call_soon_threadsafe(_ts_put, None)

            threading.Thread(target=_produce, daemon=True).start()

            first_frame = True
            sent        = 0

            while True:
                try:
                    frame = await asyncio.wait_for(frame_q.get(), timeout=20.0)
                except asyncio.TimeoutError:
                    print("[TTS]  [WARN] Stream timeout — ElevenLabs stalled")
                    break

                if frame is None:
                    break
                if not is_playing_tts:
                    break

                if first_frame:
                    tts_times.append(time.monotonic() - t0)
                    print(f"[TTS]  first frame: {tts_times[-1]:.2f}s")
                    first_frame = False

                mulaw_chunk = audioop.lin2ulaw(frame, 2)
                try:
                    await asyncio.wait_for(
                        ws.send_text(json.dumps({
                            "event":     "media",
                            "streamSid": sid,
                            "media":     {"payload": base64.b64encode(mulaw_chunk).decode()}
                        })), timeout=1.0
                    )
                except asyncio.TimeoutError:
                    continue
                except asyncio.CancelledError:
                    raise
                except Exception:
                    break

                sent += 1

            if sent == 0:
                print("[TTS]  [WARN] No audio frames produced — check ElevenLabs API")
            else:
                _completed = True

        finally:
            is_playing_tts = False
            # Only open the silence window when TTS ran to completion.
            # Cancelled TTS (barge-in, hold cancel) must NOT start the timer —
            # the agent is still processing and will speak again immediately.
            if _completed and not _is_hold:
                silence_eligible_since = time.monotonic()

    # ── cancel_tts ────────────────────────────────────────────────────────────

    async def cancel_tts():
        nonlocal tts_task, is_playing_tts, barge_frames, interrupt_count
        if tts_task and not tts_task.done():
            is_playing_tts = False
            tts_task.cancel()
            try:
                await tts_task
            except asyncio.CancelledError:
                pass
            barge_frames    = 0
            interrupt_count += 1
            if stream_sid:
                try:
                    await websocket.send_text(
                        json.dumps({"event": "clear", "streamSid": stream_sid})
                    )
                except Exception:
                    pass
            print(f"[TTS]  cancelled — barge-in #{interrupt_count}")

    def reset_vad():
        nonlocal speech_frames, silence_frames, is_speaking, speech_frame_count, barge_frames
        speech_buffer.clear()
        speech_frames = silence_frames = speech_frame_count = barge_frames = 0
        is_speaking   = False

    def _age_carry():
        nonlocal _carry_age_frames, _carry_buffer
        _carry_age_frames += 1
        if _carry_age_frames > _CARRY_MAX_FRAMES:
            _carry_buffer     = bytearray()
            _carry_age_frames = 0

    # ── process_speech ────────────────────────────────────────────────────────

    async def process_speech(captured: bytes):
        nonlocal tts_task, is_processing, total_turns, user_hung_up, call_active, irrelevant_count, is_playing_tts, _pending_audio
        if not call_active:
            return
        # If already processing, queue this audio to merge after current turn.
        if proc_lock.locked():
            _pending_audio.extend(captured)
            return
        await proc_lock.acquire()
        # Prepend any queued audio from captures that arrived while we were locked.
        if _pending_audio:
            captured = bytes(_pending_audio) + captured
            _pending_audio.clear()
        is_processing = True
        hold_task     = None

        try:
            # ── ASR ───────────────────────────────────────────────────────────
            t0       = time.monotonic()
            audio_np = np.frombuffer(captured, dtype=np.int16).astype(np.float32) / 32768.0

            pri_code = _ln(primary_language)
            sec_code = _ln(secondary_language)

            # ASR strategy (latency-optimised):
            #
            # When auto_detect=True AND the business has a non-English
            # primary/secondary language configured, skip the wasted auto-detect
            # round-trip (lang=None) and go straight to explicit language codes
            # in parallel. Auto-detect on short 8kHz audio is unreliable for
            # non-Latin scripts (Urdu, Arabic, Hindi, CJK, etc.) and adds a
            # full extra API round-trip (~300-500ms) before the retry fires.
            #
            # Strategy selection:
            #   - English-only config → single auto-detect pass (lang=None, fast)
            #   - Non-English primary → parallel: primary + secondary (no auto-detect)
            #   - Non-English secondary only → parallel: en(auto) + secondary

            if not auto_detect:
                # Auto-detect off — use primary language directly
                first_lang = primary_language
                parallel_langs = None
            elif pri_code != "en":
                # Non-English primary: run primary + secondary in parallel, skip auto-detect
                _asr_seen: set = set()
                parallel_langs = []
                for code in (pri_code, sec_code):
                    if code and code not in _asr_seen:
                        parallel_langs.append(code)
                        _asr_seen.add(code)
                first_lang = None   # not used; parallel path handles it
            elif sec_code != "en":
                # English primary, non-English secondary: run BOTH explicitly in parallel.
                # DO NOT use lang=None (auto-detect) here — Deepgram auto-detect on
                # short 8kHz telephone audio with non-Latin scripts (Urdu, Arabic, Hindi)
                # frequently misidentifies as English and returns garbled romanised text.
                # Firing the explicit secondary code gives the correct script transcript.
                parallel_langs = ["en", sec_code]
                first_lang = None
            else:
                # Both English — single auto-detect pass
                first_lang = None
                parallel_langs = None

            user_text = ""

            if parallel_langs is not None:
                # Fire all language probes in parallel.
                # Strategy: gather ALL results (both probes finish), then pick
                # the best by script-match score. This is correct because we
                # can't declare a winner until we know both transcripts —
                # the Urdu probe on English speech returns romanized text that
                # scores low on the non-Latin heuristic, revealing the true winner.
                asr_tasks = [
                    asyncio.create_task(
                        asyncio.wait_for(
                            asyncio.to_thread(transcribe_audio, audio_np, lang, 8000, False),
                            timeout=10.0,
                        )
                    )
                    for lang in parallel_langs
                ]
                results = await asyncio.gather(*asr_tasks, return_exceptions=True)

                def _script_score(lang_code: str, text: str) -> float:
                    """Fraction of alpha chars that match the expected script."""
                    alpha = [ch for ch in text if ch.isalpha()]
                    if not alpha:
                        return 0.0
                    if lang_code == "en":
                        latin = sum(1 for ch in alpha if ord(ch) <= 0x024F)
                        return latin / len(alpha)
                    else:
                        non_latin = sum(1 for ch in alpha if ord(ch) > 0x024F)
                        return non_latin / len(alpha)

                # Build list of (lang_code, transcript) for non-empty results
                candidates = []
                for lang, res in zip(parallel_langs, results):
                    if isinstance(res, str) and res.strip():
                        candidates.append((lang or "auto", res.strip()))

                if candidates:
                    best_lang, best_text = candidates[0]
                    best_score = _script_score(candidates[0][0], candidates[0][1])
                    for lang_code, transcript in candidates[1:]:
                        score = _script_score(lang_code, transcript)
                        if score > best_score:
                            best_score = score
                            best_lang, best_text = lang_code, transcript

                    # Tie-break on equal scores (e.g. pure Latin words like "Details",
                    # "Okay", "Business" spoken during an Urdu/Arabic conversation).
                    # Strategy: prefer whichever language the caller used most in
                    # recent history — don't snap to "en" for a single Latin word
                    # when the caller has been speaking Urdu/Arabic all along.
                    if len(candidates) > 1:
                        scores = [_script_score(lc, tx) for lc, tx in candidates]
                        if max(scores) - min(scores) < 1e-6:
                            # Count non-English turns in recent history
                            _non_en_turns = sum(
                                1 for t in conversation_history[-6:]
                                if t.get("role") == "user" and
                                any(ord(ch) > 0x024F for ch in t.get("content", "") if ch.isalpha())
                            )
                            # If more non-English than English recent turns,
                            # pick the non-English probe on ties
                            if _non_en_turns >= 2:
                                for lang_code, transcript in candidates:
                                    if lang_code != "en":
                                        best_lang, best_text = lang_code, transcript
                                        break
                            else:
                                # Lean English — alphanumeric IDs, short Latin words
                                for lang_code, transcript in candidates:
                                    if lang_code == "en":
                                        best_lang, best_text = lang_code, transcript
                                        break

                    chosen_lang, user_text = best_lang, best_text
                    scores_str = " | ".join(
                        f"{lc}={_script_score(lc, tx):.2f}" for lc, tx in candidates
                    )
                    # Print full transcripts for every probe so nothing is hidden
                    for lc, tx in candidates:
                        marker = "✓" if lc == chosen_lang else " "
                        print(f"[ASR]  [{marker}] {lc}: \"{tx}\"")
                    print(f"[ASR]  scores: {scores_str} → {chosen_lang} selected")
            else:
                try:
                    user_text = await asyncio.wait_for(
                        asyncio.to_thread(transcribe_audio, audio_np, first_lang, 8000, False),
                        timeout=10.0,
                    )
                except asyncio.TimeoutError:
                    print("[ASR]  TIMEOUT (10s) — skipping turn")
                    return

            asr_elapsed = time.monotonic() - t0
            asr_times.append(asr_elapsed)

            if not call_active or not user_text.strip():
                print(f"{call_tag} [ASR]  ({asr_elapsed:.2f}s) — empty, skipping")
                return

            print(f"\n{call_tag} [ASR]  ({asr_elapsed:.2f}s) \"{user_text.strip()}\"")

            # ── User spoke — stop the silence window ──────────────────────────
            nonlocal silence_eligible_since, silence_prompt_fired
            silence_eligible_since = None   # window not active while user/agent exchange is live
            silence_prompt_fired   = False

            # ── History ───────────────────────────────────────────────────────
            conversation_history.append({"role": "user", "content": user_text.strip()})
            if len(conversation_history) > MAX_HISTORY_TURNS:
                del conversation_history[:-MAX_HISTORY_TURNS]

            if stream_sid:
                await mongodb.add_turn(stream_sid, "user", user_text.strip())
                await broadcaster.broadcast_turn(stream_sid, "user", user_text.strip(), _now_iso())
            total_turns += 1

            # ── Language detection — must run before hangup so goodbye uses
            # the caller's actual last language, not the business primary ────────
            nonlocal last_detected_lang
            from brain.graph import _detect_active_language
            detected_lang = _detect_active_language(
                user_text, primary_language, secondary_language
            )

            # Guard: if the text is short (≤3 words) and contains NO non-Latin
            # characters, the heuristic is unreliable (e.g. "Details", "Okay",
            # "Business" score equally for en and ur). In that case keep the last
            # confirmed language instead of snapping back to primary.
            # Exception: skip guard when user explicitly requested a language switch
            # (e.g. "Use Arabic", "Arabic please") — honor their request immediately.
            from brain.graph import _detect_explicit_lang_request
            _word_count    = len(user_text.strip().split())
            _has_non_latin = any(ord(ch) > 0x024F for ch in user_text if ch.isalpha())
            _is_explicit   = bool(_detect_explicit_lang_request(user_text, primary_language, secondary_language))
            if _word_count <= 3 and not _has_non_latin and last_detected_lang and not _is_explicit:
                detected_lang = last_detected_lang

            # Track last detected language for hold/silence/close prompts
            last_detected_lang = detected_lang

            # ── Repeated-question detection ───────────────────────────────────
            # Tracks last 4 user utterances. If 3 consecutive turns are >60%
            # similar (same words), warn; on the 4th — fire hangup immediately.
            nonlocal repeated_count, _last_texts
            _last_texts.append(user_text.strip().lower())
            if len(_last_texts) > 4:
                _last_texts.pop(0)

            def _is_repeat(texts: list) -> bool:
                if len(texts) < 2:
                    return False
                words_last = set(texts[-1].split())
                words_prev = set(texts[-2].split())
                if not words_last or not words_prev:
                    return False
                return len(words_last & words_prev) / max(len(words_last), len(words_prev)) > 0.6

            if _is_repeat(_last_texts):
                repeated_count += 1
            else:
                repeated_count = 0

            if repeated_count >= 3:
                print(f"{call_tag} [WARN] Repeated question x{repeated_count+1} — ending call")
                user_hung_up = True
                call_active  = False
                await cancel_tts()
                warn_text = get_repeat_warn_message(detected_lang)
                if stream_sid:
                    await mongodb.add_turn(stream_sid, "assistant", warn_text)
                    await broadcaster.broadcast_turn(stream_sid, "assistant", warn_text, _now_iso())
                warn_task = asyncio.create_task(send_tts(websocket, stream_sid, warn_text, detected_lang))
                try:
                    await asyncio.wait_for(warn_task, timeout=10.0)
                except Exception:
                    pass
                return

            # ── Hang-up detection (keyword + LLM-backed) ─────────────────────
            if await asyncio.to_thread(_is_hangup, user_text, conversation_history):
                print(f"{call_tag} [CALL] Hang-up intent — saying goodbye")
                user_hung_up = True
                call_active  = False

                # Cancel any in-progress TTS before playing goodbye
                await cancel_tts()

                # Goodbye in the language the caller was last speaking
                goodbye_text = get_goodbye_message(detected_lang)
                print(f"{call_tag} [CALL] Goodbye in '{detected_lang}': {goodbye_text}")
                if stream_sid:
                    await mongodb.add_turn(stream_sid, "assistant", goodbye_text)
                    await broadcaster.broadcast_turn(stream_sid, "assistant", goodbye_text, _now_iso())
                goodbye_task = asyncio.create_task(send_tts(websocket, stream_sid, goodbye_text, detected_lang))
                try:
                    await asyncio.wait_for(goodbye_task, timeout=10.0)
                except Exception:
                    pass
                return

            await cancel_tts()
            if not call_active:
                return

            # ── Parallel: RAG pre-fetch + needs_db_lookup + hold TTS ─────────
            # Strategy:
            #   1. Start RAG retrieval immediately (I/O-bound, ~300-800ms).
            #   2. If user has a DB: fire hold TTS at the same time.
            #   3. Run needs_db_lookup concurrently with both.
            #   4. Pass pre-fetched RAG context into ask_brain so generate()
            #      doesn't need to call retrieve_context() again.
            # On non-DB turns: RAG is already done by the time LLM starts → saves
            # ~300-800ms that was previously sequential inside generate().
            hold_task   = None
            prefetch_rag_ctx = ""
            db_url      = get_company_db_url(user_id) if user_id else None
            _recent_ctx = " | ".join(
                t["content"] for t in conversation_history[-4:]
                if t.get("content")
            )

            from brain.vectorstore import retrieve_context as _retrieve_context

            if db_url:
                # Fire hold TTS + needs_db_lookup + RAG all at once
                hold_msg  = random.choice(get_hold_messages(last_detected_lang or primary_language))
                hold_task = asyncio.create_task(send_tts(websocket, stream_sid, hold_msg, last_detected_lang or primary_language, _is_hold=True))
                # Run needs_db_lookup and RAG concurrently while hold plays
                async def _empty_str():
                    return ""

                _db_needed, prefetch_rag_ctx = await asyncio.gather(
                    asyncio.to_thread(needs_db_lookup, user_text, _recent_ctx),
                    asyncio.to_thread(_retrieve_context, user_text, user_id) if user_id else _empty_str(),
                )
                print(f"{call_tag} [DB]   URL found | needs_lookup={bool(_db_needed)}")
                if not _db_needed:
                    # DB not needed — cancel hold and clear Twilio buffer.
                    # Do NOT save hold_msg to MongoDB — it was cancelled and
                    # would pollute conversation history with a phantom turn.
                    if hold_task and not hold_task.done():
                        is_playing_tts = False
                        hold_task.cancel()
                        try:
                            await hold_task
                        except asyncio.CancelledError:
                            pass
                        hold_task = None
                        if stream_sid:
                            try:
                                await websocket.send_text(
                                    json.dumps({"event": "clear", "streamSid": stream_sid})
                                )
                            except Exception:
                                pass
                else:
                    # DB IS needed — hold message was played, now persist it
                    if stream_sid:
                        await mongodb.add_turn(stream_sid, "assistant", hold_msg)
                        await broadcaster.broadcast_turn(stream_sid, "assistant", hold_msg, _now_iso())
            else:
                _db_needed = False
                print(f"{call_tag} [DB]   No companyDatabaseUrl configured for this user")
                # No DB — still pre-fetch RAG so LLM doesn't stall on it
                if user_id:
                    prefetch_rag_ctx = await asyncio.to_thread(_retrieve_context, user_text, user_id)

            # ── History + language context log ────────────────────────────────
            hist_turns = len(conversation_history)
            print(f"{call_tag} [CTX]  History: {hist_turns} turn(s)  |  "
                  f"Detected lang: {detected_lang}  "
                  f"(primary={_ln(primary_language)}, secondary={_ln(secondary_language)})"
                  f"  AutoDetect: {auto_detect}")

            # ── LLM ───────────────────────────────────────────────────────────
            t0 = time.monotonic()
            try:
                response_text = await asyncio.wait_for(
                    asyncio.to_thread(
                        ask_brain,
                        user_text,
                        user_id,
                        agent_notes,
                        conversation_history,
                        primary_language,
                        irrelevant_count,
                        secondary_language,
                        call_type,
                        ai_config,
                        prefetch_rag_ctx,
                        bool(_db_needed),
                    ),
                    timeout=20.0,
                )
            except asyncio.TimeoutError:
                print(f"{call_tag} ⏱  LLM timeout (20s) — using fallback")
                response_text = get_llm_timeout_message(detected_lang)

            llm_elapsed = time.monotonic() - t0
            llm_times.append(llm_elapsed)

            # ── Parse control markers ─────────────────────────────────────────
            should_end_call = "[END_CALL]" in response_text
            is_irrelevant   = "[IRRELEVANT]" in response_text
            response_text   = (
                response_text
                .replace("[END_CALL]", "")
                .replace("[IRRELEVANT]", "")
                .strip()
            )

            if is_irrelevant:
                irrelevant_count += 1
            else:
                irrelevant_count = 0

            if not call_active:
                return

            print(f"{call_tag} [LLM]  ({llm_elapsed:.2f}s) \"{response_text[:120]}{'...' if len(response_text) > 120 else ''}\"")

            # ── Cancel hold, then play real response ──────────────────────────
            if hold_task and not hold_task.done():
                hold_task.cancel()
                try:
                    await hold_task
                except asyncio.CancelledError:
                    pass
                hold_task = None
                if stream_sid:
                    try:
                        await websocket.send_text(
                            json.dumps({"event": "clear", "streamSid": stream_sid})
                        )
                    except Exception:
                        pass
            # Reset flag AFTER hold cancelled, BEFORE main TTS starts
            is_playing_tts = False

            # ── Store + speak ─────────────────────────────────────────────────
            conversation_history.append({"role": "assistant", "content": response_text})
            if len(conversation_history) > MAX_HISTORY_TURNS:
                del conversation_history[:-MAX_HISTORY_TURNS]

            if stream_sid:
                await mongodb.add_turn(stream_sid, "assistant", response_text)
                await broadcaster.broadcast_turn(stream_sid, "assistant", response_text, _now_iso())
            total_turns += 1

            tts_task = asyncio.create_task(send_tts(websocket, stream_sid, response_text, detected_lang))
            turn_total = asr_elapsed + llm_elapsed
            print(f"{call_tag} [TTS]  synthesizing...  |  ASR {asr_elapsed:.2f}s + LLM {llm_elapsed:.2f}s = {turn_total:.2f}s")

            if should_end_call:
                print(f"{call_tag} [CALL] Agent issued END_CALL — finishing TTS then closing")
                try:
                    await asyncio.wait_for(tts_task, timeout=12.0)
                except Exception:
                    pass
                call_active  = False
                user_hung_up = True

        finally:
            is_processing = False
            try:
                proc_lock.release()
            except RuntimeError:
                pass
            # If audio was queued while we were processing, fire it now as the next turn.
            if _pending_audio and call_active and not is_playing_tts:
                queued = bytes(_pending_audio)
                _pending_audio.clear()
                asyncio.create_task(process_speech(queued))

    # ── Main receive loop ─────────────────────────────────────────────────────

    try:
        while call_active:
            message = await websocket.receive_text()
            data    = json.loads(message)
            event   = data.get("event")

            if event == "start":
                stream_sid     = data["start"]["streamSid"]
                call_sid       = data["start"].get("callSid", stream_sid)
                custom         = data["start"].get("customParameters", {})
                neocall_number = custom.get("neocall_number", "")
                caller_number  = custom.get("caller_number",  "")
                call_type      = custom.get("call_type",      "inbound")
                campaign_id    = custom.get("campaign_id",    "")
                contact_id     = custom.get("contact_id",     "")
                contact_name   = custom.get("contact_name",   "")
                agent_notes    = custom.get("agent_notes",    "")
                csv_language   = custom.get("language",       "")   # outbound only

                # Resolve business user from the called number
                user_id = custom.get("user_id", "") or _resolve_user(neocall_number)

                await mongodb.create_call(
                    call_sid, stream_sid, neocall_number, caller_number,
                    call_type=call_type
                )
                await broadcaster.broadcast_call_start(stream_sid, neocall_number, caller_number)

                if not user_id:
                    print(_banner(f"UNKNOWN NUMBER — {neocall_number}"))
                    print(f"[CALL] [WARN] No business registered for {neocall_number} — ending call")
                    sorry_tts = asyncio.create_task(
                        send_tts(websocket, stream_sid, get_unknown_number_message(primary_language))
                    )
                    try:
                        await asyncio.wait_for(sorry_tts, timeout=5.0)
                    except Exception:
                        pass
                    call_active = False
                    break

                # ── Fetch language config + voice URL from aiconfigs ──────────
                ai_cfg           = await asyncio.to_thread(_fetch_ai_config, user_id)
                primary_language   = ai_cfg["primary_language"]
                secondary_language = ai_cfg["secondary_language"]
                auto_detect        = ai_cfg["auto_detect"]
                # audio_url comes from db_tool's real-time config store — always current.
                audio_url          = get_audio_url(user_id) or ""
                ai_config          = ai_cfg.get("preferences", {})

                # ── Outbound: determine greeting language from CSV ────────────
                # The CSV language controls ONLY the greeting TTS voice/text.
                # primary_language / secondary_language are kept as the business
                # configured them — auto-detection across all subsequent turns
                # uses those two values unchanged.
                # Inbound calls are never affected — csv_language is always "".
                greeting_language = primary_language   # default: greet in primary
                if call_type == "outbound" and csv_language:
                    csv_lang_code = _ln(csv_language)
                    pri_code      = _ln(primary_language)
                    sec_code      = _ln(secondary_language)
                    if csv_lang_code == pri_code:
                        greeting_language = primary_language   # no change needed
                    elif csv_lang_code == sec_code:
                        # Contact's CSV language matches the business secondary —
                        # greet in that language, but keep primary/secondary intact
                        # so auto-detect on subsequent turns covers both languages.
                        greeting_language = secondary_language
                        print(f"[CALL] CSV lang '{csv_language}' matched secondary — "
                              f"greeting in {greeting_language} "
                              f"(auto-detect: {pri_code}/{sec_code})")
                    else:
                        # CSV lang not in business config — fall back to primary.
                        greeting_language = primary_language
                        print(f"[CALL] [WARN] CSV lang '{csv_language}' not in business "
                              f"config ({_ln(ai_cfg['primary_language'])}/{sec_code}) "
                              f"— using primary for greeting")

                # ── Write stream_sid to campaign contact if outbound ───────────
                if campaign_id and contact_id:
                    try:
                        from brain.outbound_campaign import update_contact
                        await asyncio.to_thread(
                            update_contact, campaign_id, contact_id,
                            {"stream_sid": stream_sid}
                        )
                    except Exception as e:
                        print(f"[CALL] [WARN] Failed to save stream_sid: {e}")

                # ── Voice clone check (EL IVC → LMNT fallback) ───────────────
                # Clones are pre-warmed at startup and kept current by the poller.
                # On a call start we only need to warm if the cache is empty
                # (new user registered after startup, or startup clone failed).
                if audio_url and user_id:
                    from brain.tts import _voice_clone_cache, _CLONE_PLAN_ERROR, _CLONE_FAILED

                    el_cached = _voice_clone_cache.get(user_id)

                    if el_cached and el_cached not in (_CLONE_PLAN_ERROR, _CLONE_FAILED):
                        # ElevenLabs clone ready
                        print(f"[TTS]  EL clone ready for user {user_id[:8]}")

                    elif el_cached == _CLONE_PLAN_ERROR:
                        # EL plan blocks IVC — check LMNT cache
                        print(f"[TTS]  EL plan blocks IVC for {user_id[:8]} — checking LMNT...")
                        try:
                            from brain.tts_lmnt import (
                                _lmnt_clone_cache, LMNT_CLONE_ERROR, LMNT_CLONE_FAILED,
                                get_or_create_lmnt_voice,
                            )
                            lmnt_cached = _lmnt_clone_cache.get(user_id)
                            if lmnt_cached and lmnt_cached not in (LMNT_CLONE_ERROR, LMNT_CLONE_FAILED):
                                print(f"[TTS]  LMNT clone ready for user {user_id[:8]}")
                            elif lmnt_cached == LMNT_CLONE_ERROR:
                                print(f"[TTS]  LMNT also unavailable for {user_id[:8]} — using EL default")
                                audio_url = ""
                            else:
                                print(f"[TTS]  Warming LMNT clone for user {user_id[:8]}...")
                                try:
                                    lmnt_vid = await asyncio.wait_for(
                                        asyncio.to_thread(get_or_create_lmnt_voice, user_id, audio_url),
                                        timeout=40.0,
                                    )
                                    if not lmnt_vid:
                                        print(f"[TTS]  LMNT clone failed for {user_id[:8]} — using EL default")
                                        audio_url = ""
                                except asyncio.TimeoutError:
                                    print(f"[TTS]  [WARN] LMNT clone timed out (40s) — using EL default")
                                    audio_url = ""
                        except Exception as e:
                            print(f"[TTS]  [WARN] LMNT check error: {e} — using EL default")
                            audio_url = ""

                    else:
                        # EL not cached or transient failure — attempt EL clone first
                        print(f"[TTS]  EL clone not cached — warming for user {user_id[:8]}...")
                        try:
                            from brain.tts import _get_or_create_cloned_voice
                            cloned = await asyncio.wait_for(
                                asyncio.to_thread(_get_or_create_cloned_voice, user_id, audio_url),
                                timeout=40.0,
                            )
                            if not cloned:
                                # EL failed — try LMNT
                                el_blocked = _voice_clone_cache.get(user_id) == _CLONE_PLAN_ERROR
                                if el_blocked:
                                    print(f"[TTS]  EL refused — trying LMNT for user {user_id[:8]}...")
                                    try:
                                        from brain.tts_lmnt import get_or_create_lmnt_voice
                                        lmnt_vid = await asyncio.wait_for(
                                            asyncio.to_thread(get_or_create_lmnt_voice, user_id, audio_url),
                                            timeout=40.0,
                                        )
                                        if not lmnt_vid:
                                            print(f"[TTS]  LMNT also failed — using EL default")
                                            audio_url = ""
                                    except Exception as e2:
                                        print(f"[TTS]  [WARN] LMNT error: {e2} — using EL default")
                                        audio_url = ""
                                else:
                                    audio_url = ""
                        except asyncio.TimeoutError:
                            print(f"[TTS]  [WARN] EL clone timed out (40s) — using default voice")
                            audio_url = ""
                        except Exception as e:
                            print(f"[TTS]  [WARN] EL clone error: {e} — using default voice")
                            audio_url = ""

                # ── Select barge-in threshold based on active TTS engine ──────
                # Check which TTS will be used for this call and set the
                # appropriate energy threshold to avoid false barge-ins.
                if audio_url and user_id:
                    try:
                        from brain.tts_lmnt import (
                            _lmnt_clone_cache, LMNT_CLONE_ERROR,
                            LMNT_CLONE_TRAINING, LMNT_CLONE_FAILED, _SENTINELS as _LMNT_SENTINELS,
                        )
                        from brain.tts import _voice_clone_cache, _CLONE_PLAN_ERROR
                        _el_blocked  = _voice_clone_cache.get(user_id) == _CLONE_PLAN_ERROR
                        _lmnt_cached = _lmnt_clone_cache.get(user_id)
                        _lmnt_ready  = _lmnt_cached and _lmnt_cached not in _LMNT_SENTINELS
                        if _el_blocked and _lmnt_ready:
                            active_barge_threshold = BARGE_ENERGY_THRESHOLD_LMNT
                            print(f"[VAD]  Barge threshold: LMNT ({active_barge_threshold:.0f})")
                        else:
                            active_barge_threshold = BARGE_ENERGY_THRESHOLD_EL
                            print(f"[VAD]  Barge threshold: EL ({active_barge_threshold:.0f})")
                    except Exception:
                        active_barge_threshold = BARGE_ENERGY_THRESHOLD_EL
                else:
                    active_barge_threshold = BARGE_ENERGY_THRESHOLD_EL
                    print(f"[VAD]  Barge threshold: EL default ({active_barge_threshold:.0f})")

                # ── Greeting ──────────────────────────────────────────────────
                # _fetch_company_name was already kicked off before voice clone check;
                # both are now awaited together to avoid sequential blocking.
                company = await asyncio.to_thread(_fetch_company_name, neocall_number)

                if call_type == "outbound" and contact_name:
                    # Use greeting_language (from CSV) — NOT primary_language,
                    # so the greeting is in the contact's expected language.
                    greeting = get_greeting(greeting_language, contact_name, company)
                else:
                    # Inbound: use the business greetingMessage if set (always in
                    # primary language as the business owner configured it).
                    custom_greeting = (ai_config.get("greetingMessage") or "").strip()
                    greeting = custom_greeting if custom_greeting else get_greeting(primary_language, "", company)

                # ── Per-call log tag — makes concurrent call logs distinguishable ─
                # Format: [OUT:Shamoon] or [IN:+92300...]
                if call_type == "outbound":
                    _tag_name = (contact_name or caller_number or "?")[:12]
                    call_tag  = f"[OUT:{_tag_name}]"
                else:
                    _tag_num = (caller_number or "?")[-8:]
                    call_tag = f"[IN:{_tag_num}]"

                # ── Call connected banner ─────────────────────────────────────
                call_label = (
                    f"OUTBOUND CALL — {contact_name or caller_number}"
                    if call_type == "outbound"
                    else f"INBOUND CALL — {caller_number or 'unknown'}"
                )
                print(_banner(call_label))
                print(f"{call_tag} Stream : {stream_sid}")
                if call_type == "outbound":
                    print(f"{call_tag} From   : {neocall_number}  |  To: {caller_number}")
                else:
                    print(f"{call_tag} To     : {neocall_number}  |  From: {caller_number}")
                print(f"{call_tag} Lang   : {primary_language} / {secondary_language}"
                      f"  |  AutoDetect: {auto_detect}"
                      f"  |  Voice: {'cloned' if audio_url else 'default'}")
                if call_type == "outbound" and campaign_id:
                    print(f"{call_tag} Campaign: {campaign_id}  |  Contact: {contact_id}")
                    if agent_notes:
                        print(f"{call_tag} Notes  : {agent_notes[:120]}")
                print(_divider())

                # silence_eligible_since stays None until send_tts() sets it
                # in its finally block — so the window never starts before the
                # greeting audio has actually finished playing.
                silence_eligible_since = None

                # Inject greeting into history so LLM knows it already greeted
                # and the outbound agent won't re-introduce itself on every turn.
                conversation_history.append({"role": "assistant", "content": greeting})

                if stream_sid:
                    await mongodb.add_turn(stream_sid, "assistant", greeting)
                    await broadcaster.broadcast_turn(stream_sid, "assistant", greeting, _now_iso())

                # Small delay so Twilio's audio stream is fully established
                await asyncio.sleep(0.3)
                tts_task = asyncio.create_task(send_tts(websocket, stream_sid, greeting))

                # ── Silence-check background task ─────────────────────────────
                # Polls every 2s. If the user has been silent for CALLER_SILENCE_TIMEOUT
                # seconds AND the agent is not currently speaking, fire an "anything else?"
                # prompt once. If the user stays silent a second time after that prompt,
                # the agent fires goodbye and ends the call.
                async def _silence_checker():
                    nonlocal silence_eligible_since, silence_prompt_fired
                    nonlocal call_active, user_hung_up, tts_task, last_detected_lang

                    while call_active:
                        await asyncio.sleep(2)
                        if not call_active:
                            break

                        # Window is only active when silence_eligible_since is not None.
                        # It is set ONLY in send_tts() finally (TTS just finished).
                        # It is cleared to None when user speaks (in process_speech)
                        # or when TTS/processing starts again.
                        if silence_eligible_since is None:
                            continue
                        if is_playing_tts or is_processing:
                            silence_eligible_since = None
                            continue

                        silence_secs = time.monotonic() - silence_eligible_since
                        if silence_secs < CALLER_SILENCE_TIMEOUT:
                            continue

                        # Use last language the caller spoke — falls back to primary
                        _lang = last_detected_lang or _ln(primary_language)

                        if not silence_prompt_fired:
                            # First timeout: ask "anything else?"
                            # Clear window — send_tts() will re-open it when prompt finishes.
                            silence_eligible_since = None
                            silence_prompt_fired   = True
                            prompt_text = get_silence_prompt(_lang)
                            print(f"{call_tag} [SILENCE] {silence_secs:.0f}s — asking if anything else")
                            if stream_sid:
                                await mongodb.add_turn(stream_sid, "assistant", prompt_text)
                                await broadcaster.broadcast_turn(stream_sid, "assistant", prompt_text, _now_iso())
                            conversation_history.append({"role": "assistant", "content": prompt_text})
                            tts_task = asyncio.create_task(send_tts(websocket, stream_sid, prompt_text, _lang))
                        else:
                            # Second silence after "anything else?" — close the call
                            print(f"{call_tag} [SILENCE] No response after prompt — closing call")
                            call_active  = False
                            user_hung_up = True
                            close_text = get_closing_message(_lang)
                            if stream_sid:
                                await mongodb.add_turn(stream_sid, "assistant", close_text)
                                await broadcaster.broadcast_turn(stream_sid, "assistant", close_text, _now_iso())
                            close_task = asyncio.create_task(send_tts(websocket, stream_sid, close_text, _lang))
                            try:
                                await asyncio.wait_for(close_task, timeout=10.0)
                            except Exception:
                                pass
                            break

                asyncio.create_task(_silence_checker())

            elif event == "media" and stream_sid and call_active:
                mulaw_audio = base64.b64decode(data["media"]["payload"])
                pcm_audio   = audioop.ulaw2lin(mulaw_audio, 2)
                audio_buffer.extend(pcm_audio)

                if len(speech_buffer) > MAX_SPEECH_BYTES:
                    print("[VAD]  [WARN] Buffer overflow — force-processing")
                    captured = bytes(speech_buffer)
                    audio_buffer.clear()
                    reset_vad()
                    speech_task = asyncio.create_task(process_speech(captured))
                    continue

                while len(audio_buffer) >= frame_size:
                    frame = bytes(audio_buffer[:frame_size])
                    del audio_buffer[:frame_size]
                    try:
                        is_speech = vad.is_speech(frame, sample_rate)
                    except Exception:
                        is_speech = False

                    if is_playing_tts:
                        if is_speech:
                            frame_np = np.frombuffer(frame, dtype=np.int16).astype(np.float32)
                            rms      = np.sqrt(np.mean(frame_np ** 2))
                            if rms > active_barge_threshold:
                                barge_frames += 1
                                if barge_frames >= BARGE_THRESHOLD:
                                    print(f"[VAD]  Barge-in (RMS={rms:.0f})")
                                    await cancel_tts()
                                    is_speaking        = True
                                    speech_frame_count = barge_frames
                                    speech_buffer.extend(frame)
                            else:
                                barge_frames = max(0, barge_frames - 1)
                        else:
                            barge_frames = max(0, barge_frames - 2)
                        continue

                    if is_speech:
                        speech_frames  += 1
                        silence_frames  = 0
                        if speech_frames >= SPEECH_THRESHOLD and not is_speaking:
                            is_speaking = True
                            # Prepend any recent carry audio so we don't miss
                            # the leading frames of a multi-burst utterance.
                            if _carry_buffer:
                                speech_buffer[:0] = _carry_buffer
                                speech_frame_count += len(_carry_buffer) // frame_size
                                _carry_buffer.clear()
                        if is_speaking:
                            speech_buffer.extend(frame)
                            speech_frame_count += 1
                    else:
                        _age_carry()
                        speech_frames  = max(0, speech_frames - 2)
                        silence_frames += 1
                        if is_speaking:
                            speech_buffer.extend(frame)
                            if silence_frames >= SILENCE_THRESHOLD:
                                if speech_frame_count >= MIN_SPEECH_FRAMES:
                                    captured = bytes(speech_buffer)
                                    _carry_buffer.clear()   # valid capture — discard carry
                                    print(f"[VAD]  Speech captured — {speech_frame_count} frames ({len(captured)//320*20}ms)")
                                    reset_vad()
                                    speech_task = asyncio.create_task(process_speech(captured))
                                else:
                                    # Too short — stash into carry buffer instead of discarding.
                                    # Next speech burst will prepend it to recover the full phrase.
                                    _carry_buffer[:] = bytes(speech_buffer)
                                    _carry_age_frames = 0
                                    print(f"[VAD]  Short burst ({speech_frame_count} frames) — carried forward")
                                    reset_vad()
                        else:
                            if silence_frames > 50:
                                speech_frames = 0

            elif event == "stop":
                print("[CALL] Twilio stop event — call ended normally")
                call_active = False
                if speech_task and not speech_task.done():
                    try:
                        await asyncio.wait_for(speech_task, timeout=2.0)
                    except (asyncio.TimeoutError, asyncio.CancelledError, Exception):
                        pass
                break

    except (asyncio.CancelledError, RuntimeError):
        call_active = False
    except Exception as e:
        print(f"[CALL] [ERR] Unexpected error: {e}")
        call_active = False

    finally:
        if speech_task and not speech_task.done():
            try:
                await asyncio.wait_for(speech_task, timeout=3.0)
            except Exception:
                speech_task.cancel()

        await cancel_tts()

        if stream_sid:
            avg      = lambda lst: round(sum(lst) / len(lst), 3) if lst else None
            duration = time.monotonic() - call_start

            analysis = {"caller_intent": None, "resolution_rate": None}
            if total_turns >= 2:
                try:
                    call_doc = await mongodb.get_call(stream_sid)
                    turns    = call_doc.get("turns", []) if call_doc else []
                    if turns:
                        print("[CALL] Analyzing conversation...")
                        analysis = await asyncio.to_thread(analyze_call, turns, call_type)
                except Exception as e:
                    print(f"[CALL] [WARN] Analysis error: {e}")

            await mongodb.finish_call(
                stream_sid=stream_sid,
                interrupt_count=interrupt_count,
                asr_avg=avg(asr_times) or 0,
                llm_avg=avg(llm_times) or 0,
                tts_avg=avg(tts_times) or 0,
                total_turns=total_turns,
                call_status="completed",
                resolution_status="unknown",
                caller_intent=analysis.get("caller_intent"),
                resolution_rate=analysis.get("resolution_rate"),
            )

            final_resolution = (
                "resolved"
                if (analysis.get("resolution_rate") or 0) >= 50
                else "unresolved"
            )

            await broadcaster.broadcast_call_end(
                stream_sid, round(duration, 1), final_resolution
            )

            res_label = "RESOLVED" if final_resolution == "resolved" else "UNRESOLVED"
            print(_banner(f"CALL ENDED — {res_label}"))
            print(f"[CALL] Duration  : {duration:.1f}s")
            print(f"[CALL] Turns     : {total_turns}  |  Interrupts: {interrupt_count}")
            print(f"[CALL] Avg ASR   : {avg(asr_times) or 'n/a'}s"
                  f"  |  Avg LLM: {avg(llm_times) or 'n/a'}s"
                  f"  |  Avg TTS: {avg(tts_times) or 'n/a'}s")
            print(f"[CALL] Intent    : {analysis.get('caller_intent') or 'unknown'}")
            print(f"[CALL] Resolution: {analysis.get('resolution_rate') or 0}%  ({final_resolution})")
            print(_divider())

        try:
            await websocket.close()
        except RuntimeError:
            pass
