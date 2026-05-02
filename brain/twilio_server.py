# brain/twilio_server.py

import base64
import json
import time
import numpy as np
import audioop
import asyncio
import webrtcvad

from fastapi import FastAPI, WebSocket
from fastapi.responses import Response
from twilio.twiml.voice_response import VoiceResponse

from brain.asr import transcribe_audio
from brain.live_voice_loop import ask_brain
from brain.tts_piper_stream import LivePiperTTSStream
# 1. Add to imports
from brain.vectorstore import resolve_user_id, warmup


app = FastAPI()

NGROK_URL = "wss://prejudicial-carley-amenably.ngrok-free.dev/media"

tts = None


@app.on_event("startup")
async def startup_event():
    global tts
    print("🔄 Loading Piper TTS model...")
    tts = LivePiperTTSStream()
    warmup()                          # ← preloads all FAISS indexes
    # print("🚀 Server fully ready.")
    print("🚀 Server fully ready. All models loaded.")


# =====================================
# Twilio Webhook
# =====================================
@app.api_route("/voice/", methods=["GET", "POST"])
@app.api_route("/voice", methods=["GET", "POST"])
async def voice():
    print("📞 Voice webhook hit")
    response = VoiceResponse()
    response.say("Hello. You are connected to NeoCall AI assistant.")
    response.pause(length=1)
    connect = response.connect()
    connect.stream(url=NGROK_URL)
    return Response(content=str(response), media_type="application/xml")


# =========================================
# WebSocket Media Stream – Full Duplex with VAD
# =========================================

@app.websocket("/media")
async def media_stream(websocket: WebSocket):
    await websocket.accept()
    print("📞 Call connected")

    audio_buffer    = bytearray()   # raw incoming PCM (consumed frame-by-frame)
    speech_buffer   = bytearray()   # only confirmed speech frames
    stream_sid      = None
    call_active     = True
    # 3. In media_stream(), add near top with other variables:
    user_id = None

    # VAD: aggressiveness 1 — least aggressive, best for noisy phone lines
    vad             = webrtcvad.Vad(1)
    sample_rate     = 8000
    frame_size      = int(sample_rate * 20 / 1000) * 2   # 320 bytes = 20ms at 8kHz 16-bit
    ULAW_FRAME_SIZE = 160                                  # bytes per 20ms mu-law chunk

    # VAD thresholds — tuned for real telephony
    SPEECH_THRESHOLD  = 6    # ~120ms sustained speech to confirm utterance start
    SILENCE_THRESHOLD = 20   # ~400ms silence to confirm utterance end
    MIN_SPEECH_FRAMES = 8    # ~160ms minimum real speech (rejects noise clicks)
    MAX_SPEECH_BYTES  = 8000 * 15   # 15s hard cap on speech buffer

    # Barge-in: separate counter so echo suppression doesn't pollute speech detection
    BARGE_THRESHOLD   = SPEECH_THRESHOLD * 2   # ~240ms — stronger signal needed during TTS

    # VAD state
    speech_frames       = 0
    silence_frames      = 0
    is_speaking         = False
    speech_frame_count  = 0

    # Barge-in state — kept separate from speech_frames intentionally
    barge_frames        = 0

    # TTS state
    tts_task            = None
    is_playing_tts      = False

    # Metrics
    call_start          = time.monotonic()
    interrupt_count     = 0

    async def send_tts(ws, sid, text):
        """Synthesize and stream AI response as 8kHz mu-law to Twilio."""
        nonlocal is_playing_tts

        if not text or not text.strip():
            return

        # FIX #1/#2: Move TTS synthesis off the event loop so it is:
        # - Non-blocking (other calls / tasks stay responsive)
        # - Interruptible (CancelledError can fire during synthesis)
        t0        = time.monotonic()
        pcm_bytes = await asyncio.to_thread(tts.generate_8k_pcm, text)
        print(f"⏱ TTS synthesis: {time.monotonic() - t0:.3f}s")

        if not pcm_bytes:
            return

        pcm_8k = np.frombuffer(pcm_bytes, dtype=np.int16)
        pcm_8k = np.clip(pcm_8k, -32768, 32767).astype(np.int16)
        mulaw  = audioop.lin2ulaw(pcm_8k.tobytes(), 2)

        is_playing_tts  = True
        # FIX #6: Drift-compensated pacing — tracks wall clock to correct sleep drift
        next_send_time  = time.monotonic()

        try:
            for i in range(0, len(mulaw), ULAW_FRAME_SIZE):
                chunk = mulaw[i:i + ULAW_FRAME_SIZE]
                try:
                    # FIX #5: WebSocket send timeout prevents infinite blocking
                    # on slow/stalled Twilio connections
                    await asyncio.wait_for(
                        ws.send_text(json.dumps({
                            "event": "media",
                            "streamSid": sid,
                            "media": {"payload": base64.b64encode(chunk).decode()}
                        })),
                        timeout=1.0
                    )
                except asyncio.TimeoutError:
                    print("⚠️ WebSocket send timed out, dropping chunk")
                    continue
                except asyncio.CancelledError:
                    raise
                except Exception:
                    break

                # FIX #6: Compensate for event loop jitter — sleep only the
                # remaining time until the next scheduled send
                next_send_time += 0.02
                drift_sleep = max(0.0, next_send_time - time.monotonic())
                await asyncio.sleep(drift_sleep)

        finally:
            is_playing_tts = False

    async def cancel_tts():
        """Cancel in-flight TTS and wait for clean teardown."""
        nonlocal tts_task, is_playing_tts, barge_frames, interrupt_count
        if tts_task and not tts_task.done():
            tts_task.cancel()
            try:
                await tts_task
            except asyncio.CancelledError:
                pass
            is_playing_tts = False
            barge_frames   = 0     # reset barge counter after confirmed interrupt
            interrupt_count += 1
            print(f"⚡ TTS cancelled (interrupt #{interrupt_count})")

    def reset_vad():
        """Reset all VAD state cleanly between utterances."""
        nonlocal speech_frames, silence_frames, is_speaking, speech_frame_count, barge_frames
        speech_buffer.clear()
        speech_frames      = 0
        silence_frames     = 0
        is_speaking        = False
        speech_frame_count = 0
        barge_frames       = 0

    async def process_speech(captured: bytes):
        """Transcribe → LLM → TTS pipeline, fully non-blocking."""
        nonlocal tts_task

        if not call_active:
            return

        # ASR — offloaded to thread
        t0        = time.monotonic()
        audio_np  = np.frombuffer(captured, dtype=np.int16).astype(np.float32) / 32768.0
        user_text = await asyncio.to_thread(transcribe_audio, audio_np, 8000)
        print(f"⏱ ASR: {time.monotonic() - t0:.3f}s | Result: '{user_text.strip()}'")

        if not call_active or not user_text.strip():
            if not user_text.strip():
                print("⚠️ Empty transcription, skipping")
            return

        print("📝 User:", user_text)

        if any(kw in user_text.lower() for kw in ("hang up", "goodbye", "bye bye")):
            print("🛑 User requested hang up")
            raise asyncio.CancelledError

        await cancel_tts()

        if not call_active:
            return

        # LLM — offloaded to thread
        t0            = time.monotonic()
        # 5. In process_speech(), update ask_brain call:
        response_text = await asyncio.to_thread(ask_brain, user_text, user_id or "")
        # response_text = await asyncio.to_thread(ask_brain, user_text)
        print(f"⏱ LLM: {time.monotonic() - t0:.3f}s | Response: '{response_text[:80]}...'")

        if not call_active:
            return

        print("🤖 AI:", response_text)
        tts_task = asyncio.create_task(send_tts(websocket, stream_sid, response_text))

    try:
        while True:
            message = await websocket.receive_text()
            data    = json.loads(message)
            event   = data.get("event")

            # if event == "start":
            #     stream_sid = data["start"]["streamSid"]
            #     print("▶ Stream started:", stream_sid)
            
            # 4. In event == "start" block:
            if event == "start":
                stream_sid   = data["start"]["streamSid"]
                twilio_to    = data["start"].get("customParameters", {}).get("to", "") \
                   or data["start"].get("to", "")
                user_id      = resolve_user_id(twilio_to)
                print(f"▶ Stream: {stream_sid} | userId: {user_id}")

            elif event == "media" and stream_sid and call_active:
                mulaw_audio = base64.b64decode(data["media"]["payload"])
                pcm_audio   = audioop.ulaw2lin(mulaw_audio, 2)
                audio_buffer.extend(pcm_audio)

                # Hard cap — force-process if speech buffer grows beyond 15s
                if len(speech_buffer) > MAX_SPEECH_BYTES:
                    print("⚠️ Speech buffer overflow, force-processing")
                    captured = bytes(speech_buffer)
                    audio_buffer.clear()
                    reset_vad()
                    await process_speech(captured)
                    continue

                # Classify every complete 20ms frame
                while len(audio_buffer) >= frame_size:
                    frame = bytes(audio_buffer[:frame_size])
                    del audio_buffer[:frame_size]

                    try:
                        is_speech = vad.is_speech(frame, sample_rate)
                    except Exception:
                        is_speech = False

                    if is_playing_tts:
                        # FIX #3: Separate barge-in counter — does not pollute
                        # the main speech_frames used for normal detection
                        if is_speech:
                            barge_frames += 1
                            if barge_frames >= BARGE_THRESHOLD:
                                print("🎤 Barge-in detected, cancelling TTS")
                                await cancel_tts()
                                # Treat this as start of new utterance
                                is_speaking        = True
                                speech_frame_count = barge_frames
                                speech_buffer.extend(frame)
                        else:
                            # FIX #9: Decay by 2 during silence for noisy lines
                            barge_frames = max(0, barge_frames - 2)
                        continue   # skip normal VAD path while TTS is playing

                    # Normal VAD path (TTS not playing)
                    if is_speech:
                        speech_frames  += 1
                        silence_frames  = 0

                        if speech_frames >= SPEECH_THRESHOLD:
                            if not is_speaking:
                                is_speaking = True

                        if is_speaking:
                            speech_buffer.extend(frame)
                            speech_frame_count += 1

                    else:
                        # FIX #9: Decay by 2 on continued silence — better noise rejection
                        speech_frames  = max(0, speech_frames - 2)
                        silence_frames += 1

                        if is_speaking:
                            # Include trailing silence for natural phrase endings
                            speech_buffer.extend(frame)

                            if silence_frames >= SILENCE_THRESHOLD:
                                if speech_frame_count >= MIN_SPEECH_FRAMES:
                                    captured = bytes(speech_buffer)
                                    print(f"🎙 Captured {len(captured)} bytes ({speech_frame_count} speech frames)")
                                    reset_vad()
                                    await process_speech(captured)
                                else:
                                    print(f"⚠️ Too few speech frames ({speech_frame_count}), discarding")
                                    reset_vad()
                        else:
                            # Pure leading silence — reset counters to avoid drift
                            if silence_frames > 50:   # ~1s of pure silence
                                speech_frames = 0

            elif event == "stop":
                print("📴 Call ended")
                call_active = False

                # FIX #7: Print call-level metrics on hang-up
                duration = time.monotonic() - call_start
                print(f"📊 Call duration: {duration:.1f}s | Interrupts: {interrupt_count}")

                # Process any remaining speech captured before hang-up
                if speech_frame_count >= MIN_SPEECH_FRAMES and len(speech_buffer) > 0:
                    print("🎙 Processing final utterance before hang-up")
                    await process_speech(bytes(speech_buffer))
                break

    except (asyncio.CancelledError, RuntimeError):
        pass
    except Exception as e:
        print("❌ Error:", e)
    finally:
        call_active = False
        await cancel_tts()
        duration = time.monotonic() - call_start
        print(f"📊 Final — Call duration: {duration:.1f}s | Interrupts: {interrupt_count}")
        try:
            await websocket.close()
        except RuntimeError:
            pass
        print("Connection closed")



#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

# Sensitivity / false barge-in fix (the main complaint):

# vad = webrtcvad.Vad(1) — dropped from 2 to 1. Level 1 is much less aggressive about classifying noise as speech, which is the right setting when the mic is picking up background voices or room echo
# SPEECH_THRESHOLD = 6 (~120ms) — raised from 3. Background noise bursts are usually short; real speech is sustained
# MIN_SPEECH_FRAMES = 8 (~160ms) — raised from 4. Filters out noise clicks and brief background voices before they ever hit Whisper
# SILENCE_THRESHOLD = 20 (~400ms) — raised from 15 to avoid cutting mid-sentence pauses as "end of utterance"
# is_playing_tts flag with doubled threshold — while AI is speaking, incoming audio requires SPEECH_THRESHOLD * 2 sustained frames before accepting it as a real barge-in. This stops AI audio echo from cancelling itself




# uvicorn brain.twilio_server:app --host 0.0.0.0 --port 8000
# ngrok http 8000