# brain/asr.py
"""
ASR: faster-whisper distil-large-v3
- 6x faster than standard whisper
- Supports EN, AR, FR, UR natively
- Pool of N instances for concurrent calls
"""

import audioop
import logging
import os
import queue
import threading
from contextlib import contextmanager
from typing import Optional

import numpy as np
import torch
from faster_whisper import WhisperModel

log = logging.getLogger("neocall.asr")

ASR_MODEL     = os.getenv("ASR_MODEL", "distil-large-v3")
POOL_SIZE     = int(os.getenv("ASR_POOL_SIZE", "3"))
# DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"
# COMPUTE_TYPE  = "float16" if DEVICE == "cuda" else "int8"
WHISPER_SR    = 16_000
TWILIO_SR     = 8_000

def _get_device() -> str:
    return os.getenv("ASR_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")

def _get_compute_type() -> str:
    return "float16" if _get_device() == "cuda" else "int8"

class _WhisperPool:
    def __init__(self, size: int):
        self._q    = queue.Queue(maxsize=size)
        self._lock = threading.Lock()
        self._ready = False

    def warmup(self):
        with self._lock:
            if self._ready:
                return
            print(f"🔄 Loading ASR model ({ASR_MODEL} x{POOL_SIZE})...")
            for _ in range(POOL_SIZE):
                device       = _get_device()
                compute_type = _get_compute_type()
                print(f"🔄 Loading ASR model ({ASR_MODEL} x{POOL_SIZE}) on {device.upper()}...              ")
                m = WhisperModel(
                    ASR_MODEL, device=device,
                    compute_type=compute_type, num_workers=1
                )
                
                # m = WhisperModel(
                #     ASR_MODEL, device=DEVICE,
                #     compute_type=COMPUTE_TYPE, num_workers=1
                # )
                self._q.put(m)
            self._ready = True
            print("✅ ASR model loaded")

    @contextmanager
    def checkout(self):
        inst = self._q.get()
        try:
            yield inst
        finally:
            self._q.put(inst)


_pool = _WhisperPool(POOL_SIZE)


def warmup():
    _pool.warmup()


def transcribe_audio(
    audio_input,
    language: Optional[str] = None,
    input_sr: int = TWILIO_SR,
    is_mulaw: bool = False,
) -> str:
    """
    Accepts:
      - np.ndarray float32 (legacy — your existing twilio_stream.py passes this)
      - bytes (raw PCM int16 or mulaw)
    Returns transcribed text string.
    """
    _pool.warmup()   # no-op if already loaded

    # ── Normalise to float32 at 16kHz ─────────────────────────────────────────
    if isinstance(audio_input, (bytes, bytearray)):
        if is_mulaw:
            audio_input = audioop.ulaw2lin(audio_input, 2)
        arr = np.frombuffer(audio_input, dtype=np.int16)
        audio_f32 = arr.astype(np.float32) / 32768.0
    else:
        audio_f32 = np.asarray(audio_input, dtype=np.float32)
        if audio_f32.dtype != np.float32:
            audio_f32 = audio_f32.astype(np.float32) / 32768.0

    # Resample to 16kHz if needed
    if input_sr != WHISPER_SR:
        int16_bytes = (audio_f32 * 32767).astype(np.int16).tobytes()
        resampled, _ = audioop.ratecv(int16_bytes, 2, 1, input_sr, WHISPER_SR, None)
        audio_f32 = np.frombuffer(resampled, dtype=np.int16).astype(np.float32) / 32768.0

    if len(audio_f32) == 0 or np.max(np.abs(audio_f32)) < 1e-4:
        return ""

    with _pool.checkout() as model:
        segments, _ = model.transcribe(
            audio_f32,
            language=language,
            beam_size=1, # ← change from 5 to 1 — much faster, minimal accuracy loss
            vad_filter=True,
            vad_parameters=dict(
                min_silence_duration_ms=300,
                speech_pad_ms=200,
            ),
            condition_on_previous_text=False,
            without_timestamps=True,
        )
        return " ".join(s.text.strip() for s in segments).strip()