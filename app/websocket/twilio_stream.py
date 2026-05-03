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
from brain.db_tool import get_company_db_url, needs_db_lookup
from brain.localization import (
    get_hold_messages,
    get_greeting,
    get_unknown_number_message,
    _normalize as _ln,
)

# Cached at module load — read on every 50fps audio frame otherwise.
BARGE_ENERGY_THRESHOLD = float(os.getenv("BARGE_ENERGY_THRESHOLD", "800"))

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
        from langchain_groq import ChatGroq
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_core.output_parsers import StrOutputParser
        from brain.config import LLM_MODEL

        recent = history[-4:]   # last 4 turns is enough context
        ctx    = "\n".join(
            f"{'User' if t['role']=='user' else 'Agent'}: {t['content']}"
            for t in recent
        )
        prompt = ChatPromptTemplate.from_template(
            "Conversation so far:\n{ctx}\n\nUser's latest message: \"{msg}\"\n\n"
            "Is the user clearly trying to END the call (saying goodbye, done, "
            "no more questions, hanging up)?\n"
            "Reply with exactly one word: YES or NO."
        )
        llm = ChatGroq(model=LLM_MODEL, temperature=0)
        result = (prompt | llm | StrOutputParser()).invoke({"ctx": ctx, "msg": text})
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
    MAX_HISTORY_TURNS = 10
    irrelevant_count  = 0

    vad           = webrtcvad.Vad(settings.VAD_AGGRESSIVENESS)
    sample_rate   = 8000
    frame_size    = int(sample_rate * 20 / 1000) * 2  # 320 bytes = 20ms

    SPEECH_THRESHOLD  = settings.SPEECH_THRESHOLD
    SILENCE_THRESHOLD = settings.SILENCE_THRESHOLD
    MIN_SPEECH_FRAMES = settings.MIN_SPEECH_FRAMES
    BARGE_THRESHOLD   = SPEECH_THRESHOLD * 2
    MAX_SPEECH_BYTES  = 8000 * settings.MAX_SPEECH_SECONDS

    speech_frames      = 0
    silence_frames     = 0
    is_speaking        = False
    speech_frame_count = 0
    barge_frames       = 0

    tts_task                       = None
    speech_task: asyncio.Task | None = None
    is_playing_tts                 = False
    is_processing                  = False
    proc_lock                      = asyncio.Lock()

    call_start      = time.monotonic()
    interrupt_count = 0
    total_turns     = 0
    asr_times: list = []
    llm_times: list = []
    tts_times: list = []

    # ── send_tts ──────────────────────────────────────────────────────────────

    async def send_tts(ws: WebSocket, sid: str, text: str):
        nonlocal is_playing_tts
        if not text or not text.strip():
            return

        t0             = time.monotonic()
        is_playing_tts = True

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
                        text, primary_language, user_id, audio_url
                    ):
                        if not is_playing_tts:
                            break
                        loop.call_soon_threadsafe(_ts_put, frame)
                except Exception as e:
                    print(f"[TTS]  [WARN] Producer error: {e}")
                finally:
                    loop.call_soon_threadsafe(_ts_put, None)

            threading.Thread(target=_produce, daemon=True).start()

            first_frame    = True
            next_send_time = time.monotonic()
            sent           = 0

            while True:
                try:
                    frame = await asyncio.wait_for(frame_q.get(), timeout=5.0)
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
                    first_frame    = False
                    next_send_time = time.monotonic()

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

                sent           += 1
                next_send_time += 0.020
                sleep_s = next_send_time - time.monotonic()
                if sleep_s > 0:
                    await asyncio.sleep(sleep_s)

            if sent == 0:
                print("[TTS]  [WARN] No audio frames produced — check ElevenLabs API")

        finally:
            is_playing_tts = False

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

    # ── process_speech ────────────────────────────────────────────────────────

    async def process_speech(captured: bytes):
        nonlocal tts_task, is_processing, total_turns, user_hung_up, call_active, irrelevant_count, is_playing_tts
        if not call_active or proc_lock.locked():
            return
        await proc_lock.acquire()
        is_processing = True
        hold_task     = None

        try:
            # ── ASR ───────────────────────────────────────────────────────────
            t0       = time.monotonic()
            audio_np = np.frombuffer(captured, dtype=np.int16).astype(np.float32) / 32768.0
            # Pass None when auto_detect is on so Deepgram picks the language
            # automatically — required for Urdu and other nova-2 limited codes.
            asr_lang = None if auto_detect else primary_language
            try:
                user_text = await asyncio.wait_for(
                    asyncio.to_thread(
                        transcribe_audio, audio_np, asr_lang, 8000, False
                    ),
                    timeout=10.0,
                )
            except asyncio.TimeoutError:
                print(f"[ASR]  TIMEOUT (10s) — skipping turn")
                return
            asr_elapsed = time.monotonic() - t0

            # If auto-detect returned empty and we have a non-English secondary
            # language, retry once with the secondary language code explicitly.
            # Deepgram auto-detect can miss non-Latin scripts on short utterances.
            if not user_text.strip() and auto_detect:
                sec_code = _ln(secondary_language)
                pri_code = _ln(primary_language)
                retry_lang = sec_code if sec_code not in ("en", pri_code) else pri_code
                if retry_lang != "en":
                    try:
                        user_text = await asyncio.wait_for(
                            asyncio.to_thread(
                                transcribe_audio, audio_np, retry_lang, 8000, False
                            ),
                            timeout=10.0,
                        )
                        if user_text.strip():
                            print(f"[ASR]  retry with lang={retry_lang} succeeded")
                    except Exception:
                        pass

            asr_times.append(asr_elapsed)

            if not call_active or not user_text.strip():
                print(f"[ASR]  ({asr_elapsed:.2f}s) — empty transcription, skipping")
                return

            print(f"\n[ASR]  ({asr_elapsed:.2f}s) \"{user_text.strip()}\"")

            # ── History ───────────────────────────────────────────────────────
            conversation_history.append({"role": "user", "content": user_text.strip()})
            if len(conversation_history) > MAX_HISTORY_TURNS:
                del conversation_history[:-MAX_HISTORY_TURNS]

            if stream_sid:
                await mongodb.add_turn(stream_sid, "user", user_text.strip())
                await broadcaster.broadcast_turn(stream_sid, "user", user_text.strip(), _now_iso())
            total_turns += 1

            # ── Hang-up detection (keyword + LLM-backed) ─────────────────────
            if await asyncio.to_thread(_is_hangup, user_text, conversation_history):
                print("[CALL] Hang-up intent detected — saying goodbye")
                user_hung_up = True
                call_active  = False
                # Say a polite goodbye before closing
                _goodbye_map = {
                    "en": "Thank you for your time! Goodbye.",
                    "ur": "آپ کا شکریہ! خدا حافظ۔",
                    "hi": "आपका समय देने के लिए धन्यवाद! अलविदा।",
                    "ar": "شكراً لوقتك! مع السلامة.",
                    "fr": "Merci pour votre temps ! Au revoir.",
                    "es": "¡Gracias por su tiempo! Adiós.",
                    "de": "Danke für Ihre Zeit! Auf Wiedersehen.",
                }
                goodbye_text = _goodbye_map.get(_ln(primary_language), _goodbye_map["en"])
                if stream_sid:
                    await mongodb.add_turn(stream_sid, "assistant", goodbye_text)
                goodbye_task = asyncio.create_task(send_tts(websocket, stream_sid, goodbye_text))
                try:
                    await asyncio.wait_for(goodbye_task, timeout=8.0)
                except Exception:
                    pass
                return

            await cancel_tts()
            if not call_active:
                return

            # ── Hold message (fires while LLM+DB runs concurrently) ───────────
            db_url = get_company_db_url(user_id) if user_id else None
            if db_url and needs_db_lookup(user_text):
                hold_msg  = random.choice(get_hold_messages(primary_language))
                hold_task = asyncio.create_task(send_tts(websocket, stream_sid, hold_msg))
                if stream_sid:
                    await mongodb.add_turn(stream_sid, "assistant", hold_msg)
                    await broadcaster.broadcast_turn(stream_sid, "assistant", hold_msg, _now_iso())

            # ── Language detection (same heuristic as graph.py route node) ─────
            from brain.graph import _detect_active_language
            detected_lang = _detect_active_language(
                user_text, primary_language, secondary_language
            )

            # ── History + language context log ────────────────────────────────
            hist_turns = len(conversation_history)
            print(f"[CTX]  History: {hist_turns} turn(s)  |  "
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
                    ),
                    timeout=12.0,
                )
            except asyncio.TimeoutError:
                print("⏱  LLM timeout (12s) — using fallback")
                _fallbacks = {
                    "ur": "معاف کریں، مجھے تھوڑی دشواری ہو رہی ہے۔ کیا آپ دوبارہ بول سکتے ہیں؟",
                    "hi": "माफ़ कीजिए, मुझे थोड़ी दिक्कत हो रही है। क्या आप दोबारा बोल सकते हैं?",
                    "ar": "آسف، أواجه بعض الصعوبة. هل يمكنك التكرار من فضلك؟",
                    "fr": "Désolé, j'ai un petit problème. Pouvez-vous répéter s'il vous plaît ?",
                    "es": "Lo siento, tengo un pequeño problema. ¿Puede repetir, por favor?",
                    "pt": "Desculpe, estou com um pequeno problema. Pode repetir, por favor?",
                    "it": "Mi dispiace, ho un piccolo problema. Può ripetere, per favore?",
                    "de": "Entschuldigung, ich habe ein kleines Problem. Können Sie das bitte wiederholen?",
                }
                from brain.localization import _normalize as _lang_norm
                response_text = _fallbacks.get(
                    _lang_norm(primary_language),
                    "I'm sorry, I'm having a bit of trouble on my end. Could you repeat that?"
                )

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

            print(f"[LLM]  ({llm_elapsed:.2f}s) \"{response_text[:120]}{'...' if len(response_text) > 120 else ''}\"")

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

            tts_task = asyncio.create_task(send_tts(websocket, stream_sid, response_text))
            # Turn summary printed after TTS first-frame lands (inside send_tts),
            # so we log what we know now and TTS latency will appear on next line.
            turn_total = asr_elapsed + llm_elapsed
            print(f"[TTS]  synthesizing...  |  turn so far: ASR {asr_elapsed:.2f}s + LLM {llm_elapsed:.2f}s = {turn_total:.2f}s")

            if should_end_call:
                print("[CALL] Agent issued END_CALL — finishing TTS then closing")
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
                audio_url          = ai_cfg["audio_url"]
                ai_config          = ai_cfg.get("preferences", {})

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

                # ── Greeting ──────────────────────────────────────────────────
                company = await asyncio.to_thread(_fetch_company_name, neocall_number)

                if call_type == "outbound" and contact_name:
                    greeting = get_greeting(primary_language, contact_name, company)
                else:
                    custom_greeting = (ai_config.get("greetingMessage") or "").strip()
                    greeting = custom_greeting if custom_greeting else get_greeting(primary_language, "", company)

                # ── Call connected banner ─────────────────────────────────────
                call_label = (
                    f"OUTBOUND CALL — {contact_name or caller_number}"
                    if call_type == "outbound"
                    else f"INBOUND CALL — {caller_number or 'unknown'}"
                )
                print(_banner(call_label))
                print(f"[CALL] Stream : {stream_sid}")
                if call_type == "outbound":
                    print(f"[CALL] From   : {neocall_number}  |  To: {caller_number}")
                else:
                    print(f"[CALL] To     : {neocall_number}  |  From: {caller_number}")
                print(f"[CALL] Lang   : {primary_language} / {secondary_language}"
                      f"  |  AutoDetect: {auto_detect}"
                      f"  |  Voice: {'cloned' if audio_url else 'default'}")
                if call_type == "outbound" and campaign_id:
                    print(f"[CALL] Campaign: {campaign_id}  |  Contact: {contact_id}")
                    if agent_notes:
                        print(f"[CALL] Notes  : {agent_notes[:120]}")
                print(_divider())

                # Inject greeting into history so LLM knows it already greeted
                # and the outbound agent won't re-introduce itself on every turn.
                conversation_history.append({"role": "assistant", "content": greeting})

                if stream_sid:
                    await mongodb.add_turn(stream_sid, "assistant", greeting)
                    await broadcaster.broadcast_turn(stream_sid, "assistant", greeting, _now_iso())

                # Small delay so Twilio's audio stream is fully established
                await asyncio.sleep(0.3)
                tts_task = asyncio.create_task(send_tts(websocket, stream_sid, greeting))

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
                            if rms > BARGE_ENERGY_THRESHOLD:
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
                        if is_speaking:
                            speech_buffer.extend(frame)
                            speech_frame_count += 1
                    else:
                        speech_frames  = max(0, speech_frames - 2)
                        silence_frames += 1
                        if is_speaking:
                            speech_buffer.extend(frame)
                            if silence_frames >= SILENCE_THRESHOLD:
                                if speech_frame_count >= MIN_SPEECH_FRAMES:
                                    captured = bytes(speech_buffer)
                                    print(f"[VAD]  Speech captured — {speech_frame_count} frames ({len(captured)//160*20}ms)")
                                    reset_vad()
                                    speech_task = asyncio.create_task(process_speech(captured))
                                else:
                                    print(f"[VAD]  Noise discarded ({speech_frame_count} frames < min {MIN_SPEECH_FRAMES})")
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
