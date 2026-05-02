# # app/services/model_manager.py

# from app.core.config import settings


# class ModelManager:
#     def __init__(self):
#         self._tts = None

#     def load_all(self):
#         """Called once from app lifespan / startup event."""
#         self._load_tts()
#         self._load_vectorstore()      # ← ADD THIS


#     def _load_tts(self):
#         import time
#         from brain.tts_piper_stream import LivePiperTTSStream, _get_kokoro

#         print("🔄 [ModelManager] Loading TTS...")

#         kokoro_ok = False

#         try:
#             t0 = time.monotonic()
#             _get_kokoro()
#             print(f"   Kokoro loaded in {time.monotonic()-t0:.1f}s")
#             kokoro_ok = True
#         except Exception as e:
#             print(f"   ❌ Kokoro failed: {e}")

        

#         print("─────────────────────────────────────────")
#         print("🔊 TTS Engine Status:")
#         print(f"   {'Kokoro (EN/FR):':<20} {'✅ loaded' if kokoro_ok else '❌ failed'}")
        

#         self._tts = LivePiperTTSStream()
#         print("✅ [ModelManager] TTS ready")

#     def _load_vectorstore(self):                   # ← ADD THIS METHOD
#         from brain.vectorstore import warmup
#         print("🔄 [ModelManager] Loading vectorstore...")
#         warmup()
#         print("✅ [ModelManager] Vectorstore ready")

#     @property
#     def tts(self):
#         if self._tts is None:
#             raise RuntimeError("TTS not loaded — call model_manager.load_all() at startup")
#         return self._tts


# model_manager = ModelManager()














# app/services/model_manager.py

from app.core.config import settings


class ModelManager:
    def __init__(self):
        self._tts = None

    def load_all(self):
        self._load_tts()
        self._load_vectorstore()


    def _load_tts(self):
        import time
        import os
        from brain.tts_piper_stream import (
            _get_kokoro, LivePiperTTSStream, _resolve_language, _synth_sentence
        )
        print("🔄 [ModelManager] Loading TTS...")
        try:
            t0 = time.monotonic()
            _kokoro = _get_kokoro()
            elapsed = time.monotonic() - t0
            device = os.getenv("TTS_DEVICE", "cpu").upper()
            print(f"✅ [ModelManager] Kokoro ready ({device}) in {elapsed:.1f}s")
            providers = _kokoro.sess.get_providers()
            print("Kokoro providers:", providers)

            # ── Pre-warm voices ───────────────────────────────────────────────
            # First synthesis on each voice triggers ONNX graph compile + voice
            # tensor load (4-5 seconds on CUDA). Doing it here at startup means
            # the first real call gets sub-second TTS instead of a 5s cold start.
            warmup_langs = os.getenv(
                "KOKORO_WARMUP_LANGS", "en,hi,fr"
            ).split(",")
            print(f"🔄 [ModelManager] Pre-warming voices: {warmup_langs}")
            for lang in warmup_langs:
                lang = lang.strip()
                if not lang:
                    continue
                try:
                    t0 = time.monotonic()
                    lang_code, voice = _resolve_language(lang)
                    audio, _ = _synth_sentence("Hello, warming up.", lang_code, voice)
                    if audio is not None:
                        print(f"   {lang_code}/{voice}: {time.monotonic()-t0:.2f}s")
                    else:
                        print(f"   ⚠️  {lang}: produced no audio")
                except Exception as e:
                    print(f"   ⚠️  {lang} warmup failed: {e}")
        except Exception as e:
            print(f"❌ [ModelManager] Kokoro failed: {e}")
        self._tts = LivePiperTTSStream()
        print("✅ [ModelManager] TTS ready")




    def _load_vectorstore(self):
        from brain.vectorstore import warmup, _get_embedder
        print("🔄 [ModelManager] Loading vectorstore...")
        try:
            _get_embedder()  # returns cached singleton — already loaded, instant
            warmup()         # MongoDB already connected by now, safe to use
            print("✅ [ModelManager] Vectorstore ready")
        except Exception as e:
            import traceback
            print("❌ Vectorstore failed:", e)
            traceback.print_exc()



    # def _load_vectorstore(self):
    #     from brain.vectorstore import warmup
    #     print("🔄 [ModelManager] Loading vectorstore...")
    #     try:
    #         warmup()
    #         print("✅ [ModelManager] Vectorstore ready")
    #     except Exception as e:
    #         import traceback
    #         print("❌ [ModelManager] Vectorstore failed:")
    #         traceback.print_exc()
    #         raise  # Re-raise so the crash is visible



    @property
    def tts(self):
        if self._tts is None:
            raise RuntimeError("TTS not loaded")
        return self._tts


model_manager = ModelManager()