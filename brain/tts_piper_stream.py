# brain/tts_piper_stream.py

import logging
import os
import queue
import re
import threading
import time
from typing import Generator, Optional

import numpy as np
import soxr

log = logging.getLogger("neocall.tts")

TWILIO_SR            = 8_000
TWILIO_FRAME_SAMPLES = 160
TWILIO_FRAME_BYTES   = TWILIO_FRAME_SAMPLES * 2   # 320 bytes = 20ms @ 8kHz int16
KOKORO_SPEED         = float(os.getenv("KOKORO_SPEED", "1.3"))

_SILENCE_FRAME = b"\x00" * TWILIO_FRAME_BYTES
_STREAM_DONE   = object()  # sentinel


# ── Audio utils ────────────────────────────────────────────────────────────────

def _normalize(audio: np.ndarray) -> np.ndarray:
    if audio.size == 0:
        return audio
    peak = np.max(np.abs(audio))
    return audio / peak if peak > 1e-6 else audio


def _to_pcm_frames(audio: np.ndarray, from_sr: int) -> Generator[bytes, None, None]:
    """
    Resample float32 audio → 8kHz PCM16, yield fixed 20ms Twilio frames.
    soxr HQ resampling — fast and clean.
    """
    if audio.size == 0:
        return

    audio = np.nan_to_num(audio, nan=0.0, posinf=1.0, neginf=-1.0)
    audio = _normalize(audio).astype(np.float32)

    if from_sr != TWILIO_SR:
        audio = soxr.resample(audio, from_sr, TWILIO_SR, quality="HQ")

    pcm = (audio * 32767).clip(-32767, 32767).astype(np.int16).tobytes()

    # Yield complete frames
    n_complete = (len(pcm) // TWILIO_FRAME_BYTES) * TWILIO_FRAME_BYTES
    for i in range(0, n_complete, TWILIO_FRAME_BYTES):
        yield pcm[i:i + TWILIO_FRAME_BYTES]

    # Pad and yield tail frame
    tail = pcm[n_complete:]
    if tail:
        yield tail + b"\x00" * (TWILIO_FRAME_BYTES - len(tail))


def _chunk_pcm(pcm: bytes) -> Generator[bytes, None, None]:
    """Yield 20ms frames from raw PCM bytes."""
    for i in range(0, len(pcm), TWILIO_FRAME_BYTES):
        frame = pcm[i:i + TWILIO_FRAME_BYTES]
        if len(frame) < TWILIO_FRAME_BYTES:
            frame = frame + b"\x00" * (TWILIO_FRAME_BYTES - len(frame))
        yield frame


# ── Sentence splitter ──────────────────────────────────────────────────────────

def _split_sentences(text: str) -> list[str]:
    """
    Split text into sentences for pipeline streaming.
    Split on sentence-ending punctuation only (not commas — they break prosody).
    Merge very short chunks to avoid Kokoro quality degradation.
    """
    text = text.strip()
    if not text:
        return []

    # Split on . ! ? ; only — NOT commas
    parts = re.split(r'(?<=[.!?;])\s+', text)

    sentences = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        # Merge chunks under 4 words into previous to avoid robotic short utterances
        if sentences and len(sentences[-1].split()) < 4:
            sentences[-1] = sentences[-1] + " " + part
        else:
            sentences.append(part)

    return sentences if sentences else [text]


# ── Kokoro ─────────────────────────────────────────────────────────────────────

_kokoro      = None
_kokoro_lock = threading.Lock()

KOKORO_VOICES = {
    "en-us": ("en-us", "af_heart"),
    "en-gb": ("en-gb", "bf_emma"),
    "ja":    ("ja",    "jf_alpha"),
    "cmn":   ("cmn",   "zf_xiaoxiao"),
    "es":    ("es",    "ef_dora"),
    "fr-fr": ("fr-fr", "ff_siwis"),
    "hi":    ("hi",    "hf_alpha"),
    "it":    ("it",    "if_sara"),
    "pt-br": ("pt-br", "pf_dora"),
}

KOKORO_ALIASES = {
    "en": "en-us", "eng": "en-us", "english": "en-us",
    "en-us": "en-us", "en_us": "en-us", "american": "en-us",
    "en-gb": "en-gb", "en_gb": "en-gb", "british": "en-gb", "uk": "en-gb",
    "fr": "fr-fr", "fr-fr": "fr-fr", "french": "fr-fr",
    "ja": "ja", "japanese": "ja", "jp": "ja",
    "zh": "cmn", "cmn": "cmn", "chinese": "cmn", "mandarin": "cmn",
    "es": "es", "spanish": "es",
    "hi": "hi", "hindi": "hi",
    # Urdu has no Kokoro voice — route to Hindi voice. The LLM is told to
    # produce Urdu vocabulary in Devanagari script so the Hindi voice
    # speaks it intelligibly to both Urdu and Hindi listeners.
    "ur": "hi", "urdu": "hi",
    "it": "it", "italian": "it",
    "pt": "pt-br", "pt-br": "pt-br", "portuguese": "pt-br",
}


def _resolve_language(language: str) -> tuple[str, str]:
    key = (language or "en").strip().lower().replace("_", "-")
    key = " ".join(key.split())
    lang_code = KOKORO_ALIASES.get(key, "en-us")
    return KOKORO_VOICES.get(lang_code, KOKORO_VOICES["en-us"])


def _get_kokoro():
    global _kokoro
    if _kokoro:
        return _kokoro

    with _kokoro_lock:
        if _kokoro:
            return _kokoro

        from kokoro_onnx import Kokoro

        _kokoro = Kokoro(
            os.getenv("KOKORO_MODEL_PATH", "kokoro-v1.0.onnx"),
            os.getenv("KOKORO_VOICE_PATH",  "voices-v1.0.bin"),
        )

        tts_device = os.getenv("TTS_DEVICE", "cpu").lower()
        if tts_device == "cuda":
            try:
                if hasattr(_kokoro, "sess") and hasattr(_kokoro.sess, "set_providers"):
                    _kokoro.sess.set_providers(
                        ["CUDAExecutionProvider", "CPUExecutionProvider"]
                    )
                providers = _kokoro.sess.get_providers()
                if "CUDAExecutionProvider" in providers:
                    log.info("✅ Kokoro ready (GPU: %s)", providers)
                else:
                    log.warning("⚠️  Kokoro GPU requested but using CPU fallback")
            except Exception as e:
                log.warning("Kokoro GPU init failed: %s — using CPU", e)
        else:
            log.info("✅ Kokoro ready (CPU)")

    return _kokoro


def _synth_sentence(sentence: str, lang_code: str, voice: str) -> tuple[Optional[np.ndarray], int]:
    """Synthesize one sentence. Returns (float32 array, sample_rate) or (None, 0) on error."""
    try:
        samples, sr = _get_kokoro().create(
            sentence,
            voice=voice,
            lang=lang_code,
            speed=KOKORO_SPEED,
        )
        return np.asarray(samples, dtype=np.float32), sr
    except Exception as e:
        log.error("Kokoro synthesis failed for '%s': %s", sentence[:40], e)
        return None, 0


# ── Public class ───────────────────────────────────────────────────────────────

class LivePiperTTSStream:
    """
    Low-latency streaming TTS for Twilio using Kokoro ONNX.

    Pipeline design:
      - Text split into sentences
      - Producer thread synthesizes sentences sequentially, pushes PCM frames to queue
      - Consumer (stream_8k_pcm generator) yields frames as they arrive
      - First audio reaches caller after ~first_sentence_synthesis_time (~150-300ms on GPU)
      - Remaining sentences synthesized while first is already playing → pipeline effect

    This is the correct architecture for real-time streaming TTS:
      ❌ Wrong:  synthesize ALL → yield all frames  (high latency)
      ❌ Wrong:  synthesize in async loop           (blocks event loop)
      ✅ Right:  producer thread + queue + consumer generator
    """

    def __init__(self, model_name: str = "", speaker: str = ""):
        try:
            t0 = time.monotonic()
            _get_kokoro()
            log.info("Kokoro warm-up: %.3fs", time.monotonic() - t0)
        except Exception as e:
            log.warning("Kokoro warm-up failed: %s", e)

    def stream_8k_pcm(
        self,
        text:      str,
        language:  str = "en",
        user_id:   str = "",
        audio_url: str = "",
    ) -> Generator[bytes, None, None]:
        """
        TRUE PIPELINE STREAMING:

        Timeline with 3-sentence text:
          t=0ms     text received, producer thread starts
          t~200ms   sentence 1 synthesized → frames start flowing to caller
          t~350ms   sentence 2 synthesized → queued while sentence 1 still playing
          t~500ms   sentence 3 synthesized → queued
          [caller hears continuous uninterrupted audio from t=200ms]

        vs naive buffered approach:
          t=0ms     text received
          t~600ms   ALL sentences synthesized → first frame sent
          [caller waits 600ms in silence]

        The queue has maxsize=200 frames (~4 seconds buffer).
        If synthesis is faster than playback (it usually is on GPU),
        frames accumulate in queue — no gaps, no jitter.
        """
        if not text or not text.strip():
            return

        lang_code, voice = _resolve_language(language)
        sentences   = _split_sentences(text)
        frame_q     = queue.Queue(maxsize=200)
        stop_event  = threading.Event()   # signals _producer to exit early

        def _producer():
            try:
                for sentence in sentences:
                    if stop_event.is_set():
                        break
                    if not sentence.strip():
                        continue
                    audio, sr = _synth_sentence(sentence, lang_code, voice)
                    if audio is None or audio.size == 0:
                        continue
                    for frame in _to_pcm_frames(audio, sr):
                        if stop_event.is_set():
                            return   # bail immediately — consumer gone
                        try:
                            frame_q.put(frame, timeout=0.1)
                        except queue.Full:
                            if stop_event.is_set():
                                return
            except Exception as e:
                log.error("TTS producer error: %s", e)
            finally:
                # Only send sentinel if consumer might still be waiting
                if not stop_event.is_set():
                    try:
                        frame_q.put_nowait(_STREAM_DONE)
                    except queue.Full:
                        pass

        t = threading.Thread(target=_producer, daemon=True)
        t.start()

        # Wrap in try/finally so GeneratorExit (thrown when the generator is
        # closed early on barge-in) always signals the producer to stop.
        # Without this, the producer thread keeps running and then blocks
        # forever on frame_q.put() — one leaked thread per interrupt.
        try:
            while True:
                try:
                    frame = frame_q.get(timeout=5.0)
                except queue.Empty:
                    log.warning("TTS queue timeout — synthesis stalled")
                    break

                if frame is _STREAM_DONE:
                    break

                yield frame
        finally:
            stop_event.set()       # tell producer to exit its loop
            t.join(timeout=2.0)    # wait up to 2s for clean exit

    def generate_8k_pcm(
        self,
        text:      str,
        language:  str = "en",
        user_id:   str = "",
        audio_url: str = "",
    ) -> bytes:
        """
        Buffered version — collects all frames into bytes.
        Used when you need the complete audio blob at once.
        """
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