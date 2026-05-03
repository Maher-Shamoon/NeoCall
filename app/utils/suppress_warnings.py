# app/utils/suppress_warnings.py
#
# Import this at the very top of app/main.py (before any other imports)
# to silence all cosmetic deprecation warnings from third-party libraries.

import sys
import io

# Force UTF-8 stdout/stderr on Windows so emoji in print() never crash.
# uvicorn captures stdout; Python defaults to cp1252 on Windows terminals
# which cannot encode emoji characters (✅ ⚠️ 🚀 etc).
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
if sys.stderr.encoding and sys.stderr.encoding.lower() != "utf-8":
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import warnings
import logging

# ── Silence deprecation warnings from third-party libs ───────────────────────

# webrtcvad → pkg_resources deprecated
warnings.filterwarnings("ignore", message=".*pkg_resources.*")

# diffusers → LoRACompatibleLinear deprecated
warnings.filterwarnings("ignore", message=".*LoRACompatibleLinear.*")

# torch → weight_norm deprecated
warnings.filterwarnings("ignore", message=".*weight_norm.*")

# torch → general UserWarnings from torch.nn
warnings.filterwarnings("ignore", category=FutureWarning, module="torch")
warnings.filterwarnings("ignore", category=FutureWarning, module="diffusers")
warnings.filterwarnings("ignore", category=UserWarning,   module="diffusers")

# onnxruntime → CUDAExecutionProvider not available (we want CPU, this is correct)
warnings.filterwarnings("ignore", message=".*CUDAExecutionProvider.*")

# ── Silence noisy HTTP debug logs from sentence-transformers / httpx ─────────
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("httpcore.connection").setLevel(logging.WARNING)
logging.getLogger("httpcore.http11").setLevel(logging.WARNING)
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
logging.getLogger("multipart").setLevel(logging.WARNING)
logging.getLogger("multipart.multipart").setLevel(logging.WARNING)

logging.getLogger("urllib3").setLevel(logging.WARNING)
logging.getLogger("urllib3.connectionpool").setLevel(logging.WARNING)
logging.getLogger("requests").setLevel(logging.WARNING)
logging.getLogger("multipart").setLevel(logging.WARNING)
logging.getLogger("multipart.multipart").setLevel(logging.WARNING)

import onnxruntime as ort

so = ort.SessionOptions()
so.log_severity_level = 3  # ERROR only