# brain/asr.py
"""
ASR: Deepgram nova-2 (batch / pre-recorded endpoint)
- SDK: deepgram-sdk v7+
- Stateless HTTP — thread-safe for concurrent calls, no pool needed
- warmup() kept for startup compatibility
- Same external call signature as the previous faster-whisper implementation
"""

import io
import logging
import os
import struct
import wave
from typing import Optional

import numpy as np

log = logging.getLogger("neocall.asr")


def _env(key: str, default: str = "") -> str:
    raw = os.getenv(key, default)
    return raw.split("#")[0].strip()


TWILIO_SR  = 8_000
TARGET_SR  = 16_000   # Deepgram nova-2 works best at 16 kHz

_DG_LANG_CODES = frozenset({
    "af", "ar", "bg", "ca", "cs", "cy", "da", "de", "el", "en", "eo", "es",
    "et", "eu", "fa", "fi", "fr", "gl", "gu", "he", "hi", "hr", "hu", "hy",
    "id", "it", "ja", "ka", "kk", "km", "kn", "ko", "lb", "lt", "lv", "mk",
    "ml", "mn", "mr", "ms", "mt", "my", "ne", "nl", "no", "oc", "pa", "pl",
    "ps", "pt", "ro", "ru", "sk", "sl", "sq", "sr", "su", "sv", "sw", "ta",
    "te", "tg", "th", "tl", "tr", "uk", "ur", "uz", "vi", "yi", "zh",
})

# nova-2 rejects these language codes on lower tiers — pass None for auto-detect instead
_NOVA2_UNSUPPORTED_LANGS = frozenset({"ur"})

_LANG_NAME_TO_CODE = {
    "english": "en", "french": "fr", "arabic": "ar", "urdu": "ur",
    "hindi": "hi", "spanish": "es", "german": "de", "chinese": "zh",
    "mandarin": "zh", "japanese": "ja", "portuguese": "pt", "italian": "it",
}


def _normalize_language(lang: Optional[str]) -> Optional[str]:
    if not lang:
        return None
    s = str(lang).strip().lower()
    if not s:
        return None
    if "-" in s:
        s = s.split("-", 1)[0]
    if s in _DG_LANG_CODES:
        return s
    return _LANG_NAME_TO_CODE.get(s)   # None → Deepgram auto-detects


def _resample_to_16k(audio_f32: np.ndarray, input_sr: int) -> np.ndarray:
    if input_sr == TARGET_SR:
        return audio_f32
    try:
        import soxr
        return soxr.resample(audio_f32, input_sr, TARGET_SR, quality="HQ").astype(np.float32)
    except ImportError:
        ratio = TARGET_SR / input_sr
        n_out = int(len(audio_f32) * ratio)
        x_old = np.linspace(0, 1, len(audio_f32))
        x_new = np.linspace(0, 1, n_out)
        return np.interp(x_new, x_old, audio_f32).astype(np.float32)


def _to_wav_bytes(audio_f32: np.ndarray, sr: int) -> bytes:
    """Pack float32 audio into a WAV buffer (16-bit mono)."""
    pcm = (audio_f32 * 32767).clip(-32767, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


_warmup_done = False


def warmup():
    """Validate Deepgram SDK + API key. No-op after first call."""
    global _warmup_done
    if _warmup_done:
        return
    api_key = _env("DEEPGRAM_API_KEY")
    if not api_key:
        print("[WARN]  ASR | DEEPGRAM_API_KEY not set — ASR will fail on calls")
    else:
        try:
            from deepgram import DeepgramClient  # noqa: F401
            # already logged with timing by model_manager
        except ImportError:
            print("[FAIL]  ASR | deepgram-sdk not installed — run: pip install deepgram-sdk")
    _warmup_done = True


def transcribe_audio(
    audio_input,
    language: Optional[str] = None,
    input_sr: int = TWILIO_SR,
    is_mulaw: bool = False,
) -> str:
    """
    Transcribe audio using Deepgram nova-2.

    Accepts:
      - np.ndarray float32   (twilio_stream.py passes this after ulaw2lin)
      - bytes                (raw PCM int16 or mulaw)

    Returns transcribed text string. Empty string on silence or any failure.
    Must be sync — called via asyncio.to_thread().
    Thread-safe: no shared mutable state.
    """
    api_key = _env("DEEPGRAM_API_KEY")
    if not api_key:
        log.error("DEEPGRAM_API_KEY not set")
        return ""

    # ── Normalise to float32 ───────────────────────────────────────────────────
    if isinstance(audio_input, (bytes, bytearray)):
        if is_mulaw:
            try:
                import audioop
                audio_input = audioop.ulaw2lin(audio_input, 2)
            except ImportError:
                audio_input = _ulaw_to_linear(bytes(audio_input))
        arr = np.frombuffer(audio_input, dtype=np.int16)
        audio_f32 = arr.astype(np.float32) / 32768.0
    else:
        audio_f32 = np.asarray(audio_input, dtype=np.float32)
        if audio_f32.size > 0 and (audio_f32.max() > 1.5 or audio_f32.min() < -1.5):
            audio_f32 = audio_f32 / 32768.0

    if audio_f32.size == 0 or np.max(np.abs(audio_f32)) < 1e-4:
        return ""

    # ── Resample to 16 kHz ────────────────────────────────────────────────────
    audio_f32 = _resample_to_16k(audio_f32, input_sr)
    wav_bytes  = _to_wav_bytes(audio_f32, TARGET_SR)

    # ── Deepgram v7 batch transcription ───────────────────────────────────────
    # API path: client.listen.v1.media.transcribe_file(request=<bytes>, ...)
    try:
        from deepgram import DeepgramClient

        client = DeepgramClient(api_key=api_key)
        lang   = _normalize_language(language)
        if lang in _NOVA2_UNSUPPORTED_LANGS:
            lang = None   # nova-2 rejects "ur" on lower tiers — fall back to auto-detect

        response = client.listen.v1.media.transcribe_file(
            request=wav_bytes,
            model="nova-2",
            smart_format=True,
            punctuate=True,
            language=lang,        # None → Deepgram auto-detects
        )

        results = response.results
        if not results:
            return ""
        channels = results.channels
        if not channels:
            return ""
        alts = channels[0].alternatives
        if not alts:
            return ""
        return (alts[0].transcript or "").strip()

    except Exception as e:
        log.error("Deepgram transcription failed: %s", e)
        return ""


def _ulaw_to_linear(data: bytes) -> bytes:
    """Pure-Python μ-law → PCM16 fallback (Python 3.13+ where audioop removed)."""
    ULAW_BIAS = 0x84
    out = []
    for byte in data:
        byte = ~byte & 0xFF
        sign     = byte & 0x80
        exponent = (byte >> 4) & 0x07
        mantissa = byte & 0x0F
        sample   = ((mantissa << 1) + 33) << exponent
        sample  -= ULAW_BIAS
        if sign:
            sample = -sample
        out.append(struct.pack("<h", max(-32768, min(32767, sample))))
    return b"".join(out)
