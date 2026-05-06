# brain/asr.py
"""
ASR: Deepgram nova-2 / nova-3 (batch / pre-recorded endpoint)
- SDK: deepgram-sdk v7 (Fern-generated client)
- Model selected automatically per language:
    nova-3: languages not supported by nova-2 (Urdu, Bengali, Tamil, etc.)
    nova-2: all other supported languages (English, Hindi, Arabic, French, etc.)
- Stateless HTTP — thread-safe for concurrent calls, no pool needed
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


TWILIO_SR = 8_000
TARGET_SR  = 16_000   # Deepgram works best at 16 kHz

# Languages that require nova-3 (nova-2 returns 400 "no such model/language/tier" for these).
# Arabic (ar) is listed as nova-2 capable in Deepgram docs but the paid nova-2 tier is
# required — on free/basic plans Deepgram returns 400 and recommends nova-3 instead.
# Using nova-3 for ar is safe: nova-3 supports Arabic and is our current plan's tier.
# Source: https://developers.deepgram.com/docs/models-languages-overview
_NOVA3_ONLY_LANGS = frozenset({
    "ar",   # Arabic  — nova-2 requires paid tier; nova-3 works on all plans
    "ur",   # Urdu
    "bn",   # Bengali
    "gu",   # Gujarati
    "mr",   # Marathi
    "ta",   # Tamil
    "te",   # Telugu
    "kn",   # Kannada
    "tl",   # Tagalog / Filipino
    "bs",   # Bosnian
    "hr",   # Croatian
    "sr",   # Serbian
    "sl",   # Slovenian
    "mk",   # Macedonian
    "be",   # Belarusian
    "he",   # Hebrew
    "fa",   # Persian / Farsi
})

# All languages valid for Deepgram (nova-2 + nova-3 combined).
# Note: ar is routed to nova-3 (see _NOVA3_ONLY_LANGS) even though Deepgram lists it
# under nova-2 — nova-2+ar requires a paid tier; nova-3 works on all plans.
_DG_LANG_CODES = frozenset({
    # nova-2 languages (standard tier)
    "bg", "ca", "zh", "cs", "da", "nl", "en", "et", "fi", "fr", "de",
    "el", "hi", "hu", "id", "it", "ja", "ko", "lv", "lt", "ms", "no",
    "pl", "pt", "ro", "ru", "sk", "es", "sv", "th", "tr", "uk", "vi",
    # nova-3 only (includes ar which technically exists in nova-2 but needs paid tier)
    "ar", "ur", "bn", "gu", "mr", "ta", "te", "kn", "tl",
    "bs", "hr", "sr", "sl", "mk", "be", "he", "fa",
})

_LANG_NAME_TO_CODE = {
    "english":    "en", "french":     "fr", "arabic":     "ar",
    "urdu":       "ur", "hindi":      "hi", "spanish":    "es",
    "german":     "de", "chinese":    "zh", "mandarin":   "zh",
    "japanese":   "ja", "portuguese": "pt", "italian":    "it",
    "bengali":    "bn", "gujarati":   "gu", "marathi":    "mr",
    "tamil":      "ta", "telugu":     "te", "kannada":    "kn",
    "tagalog":    "tl", "filipino":   "tl", "bosnian":    "bs",
    "croatian":   "hr", "serbian":    "sr", "slovenian":  "sl",
    "macedonian": "mk", "belarusian": "be", "hebrew":     "he",
    "persian":    "fa", "farsi":      "fa",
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
_dg_client   = None   # reused across calls — avoids rebuilding httpx client per request


def _get_dg_client():
    global _dg_client
    if _dg_client is None:
        from deepgram import DeepgramClient
        _dg_client = DeepgramClient(api_key=_env("DEEPGRAM_API_KEY"))
    return _dg_client


def warmup():
    """Pre-build the Deepgram client + validate API key. No-op after first call."""
    global _warmup_done
    if _warmup_done:
        return
    api_key = _env("DEEPGRAM_API_KEY")
    if not api_key:
        print("[WARN]  ASR | DEEPGRAM_API_KEY not set — ASR will fail on calls")
    else:
        try:
            _get_dg_client()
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
    Transcribe audio using Deepgram nova-2 / nova-3 (SDK v7).

    Accepts:
      - np.ndarray float32   (twilio_stream.py passes this after ulaw2lin)
      - bytes                (raw PCM int16 or mulaw)

    Returns transcribed text string. Empty string on silence or any failure.
    Must be sync — called via asyncio.to_thread().
    Thread-safe: no shared mutable state.
    """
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
    # SDK v7 uses keyword-only args directly on transcribe_file() —
    # no PrerecordedOptions wrapper (that was the v2/v3 SDK pattern).
    try:
        client = _get_dg_client()
        lang   = _normalize_language(language)
        model  = "nova-3" if lang in _NOVA3_ONLY_LANGS else "nova-2"

        response = client.listen.v1.media.transcribe_file(
            request=wav_bytes,
            model=model,
            punctuate=True,
            # smart_format intentionally OFF — it enables keyword-summary mode
            # on short utterances and returns truncated output like
            # "Business timing here." instead of the full transcript.
            smart_format=False,
            language=lang,   # None → Deepgram auto-detects
        )

        # v7 response structure: response.results.channels[0].alternatives[0].transcript
        results = getattr(response, "results", None)
        if not results:
            return ""
        channels = getattr(results, "channels", None)
        if not channels:
            return ""
        alts = getattr(channels[0], "alternatives", None)
        if not alts:
            return ""
        return (getattr(alts[0], "transcript", "") or "").strip()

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
