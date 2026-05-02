# app/websocket/twilio_stream.py
import base64
import json
import time
import asyncio
import audioop
import os
import threading
from datetime import datetime, timezone

import numpy as np
import webrtcvad

from fastapi import WebSocket

# ADD this import at the very top with the other imports:
from brain.call_analyzer import analyze_call
# Add to imports at top of twilio_stream.py:
from brain.vectorstore import resolve_user_id
from app.core.config import settings
from app.core.database import mongodb
from app.core.broadcaster import broadcaster
from app.services.model_manager import model_manager
from brain.asr import transcribe_audio
from brain.live_voice_loop import ask_brain


# Add this tiny helper right after the imports:
def _resolve_user(neocall_number: str) -> str:
    """Sync wrapper — resolve_user_id is sync, safe to call directly."""
    if not neocall_number:
        return ""
    uid = resolve_user_id(neocall_number)
    return uid or ""

def _now_iso():
    return datetime.now(timezone.utc).isoformat()


async def handle_media_stream(websocket: WebSocket):
    await websocket.accept()
    print("📞 Call connected")
    
    audio_buffer   = bytearray()
    speech_buffer  = bytearray()
    stream_sid     = None
    call_sid       = None
    neocall_number = ""
    caller_number  = ""
    user_id        = ""
    call_active    = True
    user_hung_up   = False
    custom         = {}
    call_type      = "inbound"
    campaign_id    = ""
    contact_id     = ""
    contact_name   = ""
    agent_notes    = ""
    language  = "en"
    audio_url = ""
    # At the top of handle_media_stream(), add:
    conversation_history: list[dict] = []   # per-call history, cleared on hangup
    MAX_HISTORY_TURNS = 10                   # keep last 10 turns (5 exchanges)
    irrelevant_count: int = 0     # consecutive irrelevant turns
    MAX_IRRELEVANT   = 4          # end call on 4th consecutive irrelevant
    # db_validated: bool = False   # flips True after customer provides ID


    vad            = webrtcvad.Vad(settings.VAD_AGGRESSIVENESS)
    sample_rate    = 8000
    frame_size     = int(sample_rate * 20 / 1000) * 2
    ULAW_CHUNK     = 160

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

    tts_task       = None
    is_playing_tts = False
    is_processing  = False

    call_start      = time.monotonic()
    interrupt_count = 0
    total_turns     = 0
    asr_times: list = []
    llm_times: list = []
    tts_times: list = []

    # ── Helpers ────


    
    async def send_tts(ws: WebSocket, sid: str, text: str):
        nonlocal is_playing_tts
        if not text or not text.strip():
            return

        t0             = time.monotonic()
        is_playing_tts = True

        try:
            loop    = asyncio.get_running_loop()
            frame_q: asyncio.Queue = asyncio.Queue(maxsize=500)

            # _ts_put runs on the event loop (via call_soon_threadsafe).
            # Catches QueueFull silently — queue is 10s deep so this never fires
            # in practice, but guards against a stalled consumer.
            def _ts_put(item):
                try:
                    frame_q.put_nowait(item)
                except Exception:
                    pass

            def _produce():
                # Runs in a daemon thread. Feeds PCM frames into frame_q as each
                # sentence is synthesised — first frame arrives after ~first-sentence
                # time (~150-300ms on GPU) instead of waiting for full response.
                try:
                    for frame in model_manager.tts.stream_8k_pcm(
                        text, language, user_id, audio_url
                    ):
                        if not is_playing_tts:   # cancelled — stop early
                            break
                        loop.call_soon_threadsafe(_ts_put, frame)
                except Exception as e:
                    print(f"⚠️  TTS producer error: {e}")
                finally:
                    loop.call_soon_threadsafe(_ts_put, None)   # sentinel

            threading.Thread(target=_produce, daemon=True).start()

            first_frame    = True
            next_send_time = time.monotonic()
            sent           = 0

            while True:
                try:
                    frame = await asyncio.wait_for(frame_q.get(), timeout=5.0)
                except asyncio.TimeoutError:
                    print("⚠️  TTS stream timeout — synthesis stalled")
                    break

                if frame is None:        # sentinel — generator finished
                    break
                if not is_playing_tts:   # cancelled mid-stream
                    break

                if first_frame:
                    tts_times.append(time.monotonic() - t0)
                    print(f"⏱  TTS first frame: {tts_times[-1]:.3f}s")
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
                next_send_time += 0.02
                await asyncio.sleep(max(0.0, next_send_time - time.monotonic()))

            if sent == 0:
                print("⚠️  TTS produced no audio — check Kokoro model files "
                      "(kokoro-v1.0.onnx / voices-v1.0.bin)")

        finally:
            is_playing_tts = False

        

    async def cancel_tts():
        nonlocal tts_task, is_playing_tts, barge_frames, interrupt_count
        if tts_task and not tts_task.done():
            is_playing_tts = False   # signal producer thread to stop immediately
            tts_task.cancel()
            try:
                await tts_task
            except asyncio.CancelledError:
                pass
            barge_frames    = 0
            interrupt_count += 1
            # Flush Twilio's playout buffer so the caller stops hearing old audio
            if stream_sid:
                try:
                    await websocket.send_text(
                        json.dumps({"event": "clear", "streamSid": stream_sid})
                    )
                except Exception:
                    pass
            print(f"⚡ TTS cancelled (interrupt #{interrupt_count})")

    def reset_vad():
        nonlocal speech_frames, silence_frames, is_speaking, speech_frame_count, barge_frames
        speech_buffer.clear()
        speech_frames = silence_frames = speech_frame_count = barge_frames = 0
        is_speaking   = False

    # async def process_speech(captured: bytes):
    #     # nonlocal tts_task, is_processing, total_turns, user_hung_up
    #     nonlocal tts_task, is_processing, total_turns, user_hung_up, call_active,irrelevant_count
    #     if not call_active or is_processing:
    #         return
    #     is_processing = True
    #     try:
    #         # ASR
    #         t0          = time.monotonic()
    #         audio_np    = np.frombuffer(captured, dtype=np.int16).astype(np.float32) / 32768.0
    #         # OLD (wrong):
    #         # user_text = await asyncio.to_thread(transcribe_audio, audio_np, 8000)

    #         # NEW (correct):
    #         user_text = await asyncio.to_thread(
    #             transcribe_audio,
    #             audio_np,        # audio input
    #             language,        # language code ("en", "ar", etc.)
    #             8000,            # input_sr
    #             False,           # is_mulaw
    #         )
    #         asr_elapsed = time.monotonic() - t0
    #         asr_times.append(asr_elapsed)
    #         print(f"⏱  ASR: {asr_elapsed:.3f}s | '{user_text.strip()}'")

    #         if not call_active or not user_text.strip():
    #             if not user_text.strip():
    #                 print("⚠️  Empty transcription, skipping")
    #             return

    #         print("📝 User:", user_text)


    #         conversation_history.append({"role": "user", "content": user_text.strip()})
            
    #         # SAFE trim (no reassignment → no scope bug)
    #         if len(conversation_history) > MAX_HISTORY_TURNS:
    #             del conversation_history[:-MAX_HISTORY_TURNS]


    #         if stream_sid:
    #             await mongodb.add_turn(stream_sid, "user", user_text.strip())
    #             await broadcaster.broadcast_turn(stream_sid, "user", user_text.strip(), _now_iso())
    #         total_turns += 1

    #         if any(kw in user_text.lower() for kw in ("hang up", "goodbye", "bye bye")):
    #             print("🛑 User requested hang up")
    #             user_hung_up = True
    #             raise asyncio.CancelledError

    #         # In process_speech(), replace the LLM block with this:

    #         await cancel_tts()
    #         if not call_active:
    #             return
            
    #         # ── Check if DB lookup likely needed → say "please hold" first ────────────
    #         from brain.db_tool import get_company_db_url, needs_db_lookup
    #         db_url = get_company_db_url(user_id) if user_id else None
    #         if db_url and needs_db_lookup(user_text):
    #             hold_messages = [
    #                 "Sure, let me check that for you — just a moment.",
    #                 "Of course, please hold on while I look that up.",
    #                 "Let me pull that up for you right now.",
    #                 "One moment while I check our records for you.",
    #             ]
    #             import random
    #             hold_msg  = random.choice(hold_messages)
    #             hold_task = asyncio.create_task(send_tts(websocket, stream_sid, hold_msg))
            
    #             # Store hold message in DB too
    #             if stream_sid:
    #                 await mongodb.add_turn(stream_sid, "assistant", hold_msg)
    #                 await broadcaster.broadcast_turn(stream_sid, "assistant", hold_msg, _now_iso())
            
    #             # Don't wait for TTS to finish — let it play while LLM+DB runs
    #             # (they run concurrently — user hears hold message while we query)
            
    #         # ── LLM + DB (runs while hold message plays) ──────────────────────────────
    #         t0 = time.monotonic()
            
    #         # NEW: pass history, language, and irrelevant_count
    #         response_text = await asyncio.to_thread(
    #             ask_brain,
    #             user_text,
    #             user_id,
    #             agent_notes,
    #             conversation_history,
    #             language,
    #             irrelevant_count,
    #         )

    #         should_end_call = "[END_CALL]" in response_text
    #         response_text = response_text.replace("[END_CALL]", "").strip()

    #         # Track irrelevant turns
    #         # Simple heuristic: if response contains "off-topic" or "warn" signals
    #         # A better way is to check if LLM issued a warning
    #         # if irrelevant_count >= 3:
    #         #     irrelevant_count += 1
    #         # else:
    #         #     irrelevant_count = 0   # reset on normal turn
            
    #         # After getting response_text, check if LLM flagged it
    #         if "[IRRELEVANT]" in response_text:
    #             response_text = response_text.replace("[IRRELEVANT]", "").strip()
    #             irrelevant_count += 1
    #         else:
    #             irrelevant_count = 0  # reset on relevant turn

    #         llm_elapsed = time.monotonic() - t0
    #         llm_times.append(llm_elapsed)
    #         print(f"⏱  LLM: {llm_elapsed:.3f}s")

    #         if not call_active:
    #             return

    #         print("🤖 AI:", response_text)
    #         # After: print("🤖 AI:", response_text)
    #         # Add:
            
    #         conversation_history.append({"role": "assistant", "content": response_text})

    #         if len(conversation_history) > MAX_HISTORY_TURNS:
    #             del conversation_history[:-MAX_HISTORY_TURNS]

    #         if stream_sid:
    #             await mongodb.add_turn(stream_sid, "assistant", response_text)
    #             await broadcaster.broadcast_turn(stream_sid, "assistant", response_text, _now_iso())
    #         total_turns += 1

    #         # Cancel hold message before playing real response
    #         if hold_task and not hold_task.done():
    #             hold_task.cancel()
    #             try:
    #                 await hold_task
    #             except asyncio.CancelledError:
    #                 pass

    #         tts_task = asyncio.create_task(send_tts(websocket, stream_sid, response_text))

    #         # After TTS task is created, if END_CALL:
    #         if should_end_call:
    #             # Wait for goodbye TTS to finish, then close
    #             if tts_task:
    #                 try:
    #                     await asyncio.wait_for(tts_task, timeout=10.0)
    #                 except Exception:
    #                     pass
    #             call_active = False
    #             user_hung_up = True
            

    #     finally:
    #         is_processing = False

    async def process_speech(captured: bytes):
        nonlocal tts_task, is_processing, total_turns, user_hung_up, call_active, irrelevant_count, is_playing_tts
        if not call_active or is_processing:
            return
        is_processing = True
        hold_task     = None   # always initialize here — prevents UnboundLocalError

        try:
            # ── ASR ───────────────────────────────────────────────────────────────
            t0        = time.monotonic()
            audio_np  = np.frombuffer(captured, dtype=np.int16).astype(np.float32) /32768.0
            user_text = await asyncio.to_thread(
                transcribe_audio, audio_np, language, 8000, False
            )
            asr_elapsed = time.monotonic() - t0
            asr_times.append(asr_elapsed)
            print(f"⏱  ASR: {asr_elapsed:.3f}s | '{user_text.strip()}'")

            if not call_active or not user_text.strip():
                print("⚠️  Empty transcription, skipping")
                return

            print("📝 User:", user_text)

            # ── History tracking ──────────────────────────────────────────────────
            conversation_history.append({"role": "user", "content": user_text.strip()})
            if len(conversation_history) > MAX_HISTORY_TURNS:
                del conversation_history[:-MAX_HISTORY_TURNS]

            if stream_sid:
                await mongodb.add_turn(stream_sid, "user", user_text.strip())
                await broadcaster.broadcast_turn(stream_sid, "user", user_text.strip(),     _now_iso())
            total_turns += 1

            # ── Hang-up keywords ──────────────────────────────────────────────────
            if any(kw in user_text.lower() for kw in ("hang up", "goodbye", "bye bye")):
                print("🛑 User requested hang up")
                user_hung_up = True
                raise asyncio.CancelledError

            await cancel_tts()
            if not call_active:
                return

            # ── Hold message (plays while LLM + DB runs) ──────────────────────────
            from brain.db_tool import get_company_db_url, needs_db_lookup
            import random

            db_url = get_company_db_url(user_id) if user_id else None
            if db_url and needs_db_lookup(user_text):
                hold_messages = [
                    "Sure, let me check that for you — just a moment.",
                    "Of course, please hold on while I look that up.",
                    "Let me pull that up for you right now.",
                    "One moment while I check our records for you.",
                ]
                hold_msg  = random.choice(hold_messages)
                hold_task = asyncio.create_task(send_tts(websocket, stream_sid, hold_msg))

                if stream_sid:
                    await mongodb.add_turn(stream_sid, "assistant", hold_msg)
                    await broadcaster.broadcast_turn(stream_sid, "assistant", hold_msg,     _now_iso())

            # ── LLM + DB (concurrent with hold TTS) ───────────────────────────────
            t0            = time.monotonic()
            response_text = await asyncio.to_thread(
                ask_brain,
                user_text,
                user_id,
                agent_notes,
                conversation_history,
                language,
                irrelevant_count,
            )
            llm_elapsed = time.monotonic() - t0
            llm_times.append(llm_elapsed)
            print(f"⏱  LLM: {llm_elapsed:.3f}s")

            # ── Parse control markers from LLM response ────────────────────────────
            should_end_call = "[END_CALL]" in response_text
            is_irrelevant   = "[IRRELEVANT]" in response_text

            response_text = (
                response_text
                .replace("[END_CALL]", "")
                .replace("[IRRELEVANT]", "")
                .strip()
            )

            # Update irrelevant counter
            if is_irrelevant:
                irrelevant_count += 1
            else:
                irrelevant_count = 0   # reset on relevant turn

            if not call_active:
                return

            print("🤖 AI:", response_text)

            # ── Cancel hold message BEFORE playing real response ──────────────────
            if hold_task and not hold_task.done():
                is_playing_tts = False   # stop hold-message producer thread early
                hold_task.cancel()
                try:
                    await hold_task
                except asyncio.CancelledError:
                    pass
                hold_task = None
                # Flush Twilio's buffer so hold audio stops instantly
                if stream_sid:
                    try:
                        await websocket.send_text(
                            json.dumps({"event": "clear", "streamSid": stream_sid})
                        )
                    except Exception:
                        pass

            # ── Store response ────────────────────────────────────────────────────
            conversation_history.append({"role": "assistant", "content": response_text})
            if len(conversation_history) > MAX_HISTORY_TURNS:
                del conversation_history[:-MAX_HISTORY_TURNS]

            if stream_sid:
                await mongodb.add_turn(stream_sid, "assistant", response_text)
                await broadcaster.broadcast_turn(stream_sid, "assistant", response_text,    _now_iso())
            total_turns += 1

            # ── Speak response ────────────────────────────────────────────────────
            tts_task = asyncio.create_task(send_tts(websocket, stream_sid, response_text))

            # ── End call after goodbye TTS completes ──────────────────────────────
            if should_end_call:
                print("📴 Agent ending call (purpose met or irrelevant limit reached)")
                try:
                    await asyncio.wait_for(tts_task, timeout=12.0)
                except Exception:
                    pass
                call_active  = False
                user_hung_up = True

        finally:
            is_processing = False

    # ── Main receive loop ─────────────────────────────────────────────────────

    try:
        while True:
            message = await websocket.receive_text()
            data    = json.loads(message)
            event   = data.get("event")

            


            # Replace your entire event == "start" block with this:
            if event == "start":
                stream_sid     = data["start"]["streamSid"]
                call_sid       = data["start"].get("callSid", stream_sid)
                custom         = data["start"].get("customParameters", {})
                neocall_number = custom.get("neocall_number", "")
                caller_number  = custom.get("caller_number",  "")
                call_type      = custom.get("call_type",      "inbound")
                campaign_id    = custom.get("campaign_id",    "")
                contact_id     = custom.get("contact_id",     "")   # ← critical
                contact_name   = custom.get("contact_name",   "")
                agent_notes    = custom.get("agent_notes",    "")
                user_id        = custom.get("user_id", "") or _resolve_user(neocall_number)
                # After: user_id = custom.get("user_id", "") or _resolve_user(neocall_number)
                # Add:
                # from brain.vectorstore import _phone_map,_normalize_phone
                # _norm = _normalize_phone(neocall_number)
                # language = _phone_map.get(f"{_norm}:lang", "en")

                await mongodb.create_call(
                    call_sid, stream_sid, neocall_number, caller_number,
                    call_type=call_type
                )
                await broadcaster.broadcast_call_start(stream_sid, neocall_number, caller_number)

                if not user_id:
                    print(f"⚠️  Unknown number {neocall_number} — ending call")
                    sorry_tts = asyncio.create_task(
                        send_tts(websocket, stream_sid,
                                 "Sorry, this number is not configured. Goodbye.")
                    )
                    try:
                        await asyncio.wait_for(sorry_tts, timeout=5.0)
                    except Exception:
                        pass
                    call_active = False
                    break

                # In event == "start" block, after user_id is resolved, add:
                # Fetch language preference and voice clone URL for this business
                if user_id:
                    try:
                        from brain.vectorstore import _get_db
                        from bson import ObjectId
                        db     = _get_db()
                        u_doc  = db["users"].find_one(
                            # {"_id": __import__("bson").ObjectId(user_id)},
                            {"_id": ObjectId(user_id)}, # fixed — no __import__
                            {"audioFileUrl": 1, "preferredLanguage": 1}
                        )
                        if u_doc:
                            audio_url = u_doc.get("audioFileUrl", "") or ""
                            language  = u_doc.get("preferredLanguage", "en") or "en"
                    except Exception:
                        pass

                # ── Write stream_sid back to campaign contact ──────────────────────────
                if campaign_id and contact_id:
                    from brain.outbound_campaign import update_contact
                    try:
                        await asyncio.to_thread(
                            update_contact,
                            campaign_id,
                            contact_id,
                            {"stream_sid": stream_sid}
                        )
                        print(f"📝 stream_sid saved → campaign {campaign_id} contact {contact_id}")
                    except Exception as e:
                        print(f"⚠️  Failed to save stream_sid: {e}")

                print(f"▶  Stream: {stream_sid} | {call_type.upper()} | "
                      f"To: {neocall_number} | From: {caller_number}")

                # ── Outbound greeting (after stream is confirmed ready) ────────────────
                if call_type == "outbound" and contact_name:
                    # Small delay to let Twilio fully establish the stream
                    await asyncio.sleep(0.5)
                    
                    # Fetch company name from DB
                    from brain.vectorstore import _get_db as _get_vstore_db
                    try:
                        db        = _get_vstore_db()
                        user_doc  = db["users"].find_one({"neoCallPhoneNumber": neocall_number}, {"company": 1})
                        company   = user_doc.get("company", "our company") if user_doc else "our company"
                    except Exception:
                        company = "our company"

                    greeting = (
                        f"Hello {contact_name}, I'm calling on behalf of {company}. "
                        f"How are you doing today?"
                    )

                    # Store greeting in DB BEFORE speaking
                    if stream_sid:
                        await mongodb.add_turn(stream_sid, "assistant", greeting)
                        await broadcaster.broadcast_turn(stream_sid, "assistant", greeting, _now_iso())

                    tts_task = asyncio.create_task(send_tts(websocket, stream_sid, greeting))
                    print(f"🗣  Outbound greeting → {contact_name} | company: {company}")



            elif event == "media" and stream_sid and call_active:
                mulaw_audio = base64.b64decode(data["media"]["payload"])
                pcm_audio   = audioop.ulaw2lin(mulaw_audio, 2)
                audio_buffer.extend(pcm_audio)

                if len(speech_buffer) > MAX_SPEECH_BYTES:
                    print("⚠️  Buffer overflow, force-processing")
                    captured = bytes(speech_buffer)
                    audio_buffer.clear()
                    reset_vad()
                    await process_speech(captured)
                    continue

                while len(audio_buffer) >= frame_size:
                    frame = bytes(audio_buffer[:frame_size])
                    del audio_buffer[:frame_size]
                    try:
                        is_speech = vad.is_speech(frame, sample_rate)
                    except Exception:
                        is_speech = False

                    # if is_playing_tts:
                    #     if is_speech:
                    #         barge_frames += 1
                    #         if barge_frames >= BARGE_THRESHOLD:
                    #             print("🎤 Barge-in detected")
                    #             await cancel_tts()
                    #             is_speaking        = True
                    #             speech_frame_count = barge_frames
                    #             speech_buffer.extend(frame)
                    #     else:
                    #         barge_frames = max(0, barge_frames - 2)
                    #     continue

                    # Replace the barge-in section inside the media loop:
                    # Find: if is_playing_tts:
                    # Replace the entire if is_playing_tts block with:

                    if is_playing_tts:
                        if is_speech:
                            # Calculate RMS energy of this frame to distinguish real speech
                            # from background noise
                            frame_np  = np.frombuffer(frame, dtype=np.int16).astype(np.float32)
                            rms       = np.sqrt(np.mean(frame_np ** 2))
                            # Only count as barge-in if energy is above noise floor
                            # 500 RMS ≈ -36dBFS — adjustable via env
                            BARGE_ENERGY_THRESHOLD = float(os.getenv("BARGE_ENERGY_THRESHOLD", "800"))
                            if rms > BARGE_ENERGY_THRESHOLD:
                                barge_frames += 1
                                if barge_frames >= BARGE_THRESHOLD:
                                    print(f"🎤 Barge-in detected (RMS={rms:.0f})")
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
                                    print(f"🎙  Captured {len(captured)} bytes ({speech_frame_count} frames)")
                                    reset_vad()
                                    await process_speech(captured)
                                else:
                                    print(f"⚠️  Too few frames ({speech_frame_count}), discarding")
                                    reset_vad()
                        else:
                            if silence_frames > 50:
                                speech_frames = 0

            elif event == "stop":
                print("📴 Call ended normally")
                call_active = False
                if speech_frame_count >= MIN_SPEECH_FRAMES and len(speech_buffer) > 0:
                    print("🎙  Processing final utterance")
                    await process_speech(bytes(speech_buffer))
                break

    except (asyncio.CancelledError, RuntimeError):
        call_active = False
    except Exception as e:
        print("❌ Error:", e)
        call_active = False
    
    finally:
        await cancel_tts()

        if stream_sid:
            avg      = lambda lst: round(sum(lst) / len(lst), 3) if lst else None
            duration = time.monotonic() - call_start

            # ── Post-call analysis: intent + resolution rate ───────────────
            analysis = {"caller_intent": None, "resolution_rate": None}
            if total_turns >= 2:
                try:
                    call_doc = await mongodb.get_call(stream_sid)
                    turns    = call_doc.get("turns", []) if call_doc else []
                    if turns:
                        print("🔍 Analyzing call...")
                        analysis = await asyncio.to_thread(analyze_call, turns)
                        print(f"📊 Intent: {analysis['caller_intent']} | "
                              f"Rate: {analysis['resolution_rate']}%")
                except Exception as e:
                    print(f"⚠️  Analysis error: {e}")
            # ─────────────────────────────────────────────────────────────

            await mongodb.finish_call(
                stream_sid=stream_sid,
                interrupt_count=interrupt_count,
                asr_avg=avg(asr_times) or 0,
                llm_avg=avg(llm_times) or 0,
                tts_avg=avg(tts_times) or 0,
                total_turns=total_turns,
                call_status="completed",
                resolution_status="unknown",       # finish_call derives this from resolution_rate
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

            print(
                f"📊 Duration: {duration:.1f}s | Turns: {total_turns} | "
                f"Interrupts: {interrupt_count} | "
                f"Intent: {analysis.get('caller_intent')} | "
                f"Resolution: {analysis.get('resolution_rate')}%"
            )

        try:
            await websocket.close()
        except RuntimeError:
            pass
        print("Connection closed")