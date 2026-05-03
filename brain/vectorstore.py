# brain/vectorstore.py

import os
import re
import time
import hashlib
import threading
import requests
import numpy as np
import faiss
from bson import ObjectId
from dataclasses import dataclass
from pymongo import MongoClient
from langchain_huggingface import HuggingFaceEmbeddings
import torch

from brain.config import (
    EMBEDDING_MODEL,
    EMBEDDING_DIM,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    POLL_INTERVAL,
    TOP_K
)

# ── Config ─────────────────────────────────────────────────────────────────────
# EMBEDDING_MODEL = "intfloat/e5-small-v2"
# EMBEDDING_DIM   = 384
# CHUNK_SIZE      = 400
# CHUNK_OVERLAP   = 80
# POLL_INTERVAL   = 60
# TOP_K           = 3

DB_NAME   = "neocall"
FILES_COL = "knowledgefiles"
USERS_COL = "users"

# device = "cuda" if torch.cuda.is_available() else "cpu"
# device="cpu"
def _get_device() -> str:
    return os.getenv("EMBEDDING_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")

# ── Data structure ─────────────────────────────────────────────────────────────
@dataclass
class BusinessIndex:
    user_id:     str
    faiss_idx:   faiss.IndexFlatIP
    chunks:      list[str]
    file_id:     str
    content_md5: str


# ── Singletons ─────────────────────────────────────────────────────────────────
_mongo_client = None
_db           = None
_embedder     = None
_lock         = threading.RLock()

_indexes:   dict[str, BusinessIndex] = {}  # { user_id_str: BusinessIndex }
_phone_map: dict[str, str]           = {}  # { twilio_number: user_id_str }


# ── MongoDB ────────────────────────────────────────────────────────────────────
def _get_db():
    global _mongo_client, _db
    if _db is None:
        import time
        t0 = time.monotonic()
        _mongo_client = MongoClient(os.getenv("MONGODB_URI"))
        _db           = _mongo_client[DB_NAME]
        print(f"[ OK ]  DB  | vectorstore MongoDB connected ({time.monotonic()-t0:.2f}s)")
    return _db


# ── Embedder ───────────────────────────────────────────────────────────────────
def _get_embedder() -> HuggingFaceEmbeddings:
    global _embedder
    if _embedder is None:
        import time
        t0 = time.monotonic()
        _embedder = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": _get_device()},
            encode_kwargs={"normalize_embeddings": True}
        )
        print(f"[ OK ]  EMB | {EMBEDDING_MODEL} loaded ({time.monotonic()-t0:.2f}s)")
    return _embedder


# ── Chunking ───────────────────────────────────────────────────────────────────
def _chunk(text: str) -> list[str]:
    text = re.sub(r"\r\n|\r", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = text.strip()

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks     = []
    buffer     = ""

    for para in paragraphs:
        candidate = f"{buffer}\n\n{para}" if buffer else para

        if len(candidate) > CHUNK_SIZE and buffer:
            chunks.append(buffer.strip())
            overlap = buffer[-CHUNK_OVERLAP:] if len(buffer) > CHUNK_OVERLAP else buffer
            buffer  = f"{overlap}\n\n{para}"
        else:
            buffer = candidate

        while len(buffer) > CHUNK_SIZE:
            chunks.append(buffer[:CHUNK_SIZE].strip())
            buffer = buffer[CHUNK_SIZE - CHUNK_OVERLAP:]

    if buffer.strip():
        chunks.append(buffer.strip())

    return chunks


# ── Cloudinary fetch ───────────────────────────────────────────────────────────
def _fetch_text(url: str) -> str:
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    return resp.text


def _md5(text: str) -> str:
    # Bind the embedding model name into the hash. When the model changes
    # (e.g. e5-small-v2 → multilingual-e5-small), every cached index is
    # invalidated automatically — vectors from a different encoder must
    # never be reused against a new query encoder.
    keyed = f"{EMBEDDING_MODEL}::{text}"
    return hashlib.md5(keyed.encode()).hexdigest()


# ── Core: build FAISS index from a URL ────────────────────────────────────────
def _build_index_from_url(user_id: str, file_url: str,
                           file_id: str, original_name: str,
                           force: bool = False) -> bool:
    """
    Fetches text → chunks → embeds → builds FAISS index in RAM.
    Skips if content unchanged (MD5 match) unless force=True.
    Thread-safe: swaps index atomically under lock.
    """
    if not file_url:
        print(f"[KB]   [WARN] No URL for {original_name}")
        return False

    try:
        text = _fetch_text(file_url)
    except Exception as e:
        print(f"[KB]   [ERR]  Failed to fetch {original_name}: {e}")
        return False

    content_md5 = _md5(text)

    with _lock:
        existing = _indexes.get(user_id)
        if not force and existing and existing.content_md5 == content_md5:
            return False   # unchanged — skip silently (fires every POLL_INTERVAL)

    is_update = existing is not None
    label     = "KNOWLEDGE BASE UPDATED" if is_update else "KNOWLEDGE BASE LOADED"
    print(f"\n╔{'═' * 58}╗\n║  {label:<56}  ║\n╚{'═' * 58}╝")
    print(f"[KB]   File   : {original_name}")
    print(f"[KB]   Size   : {len(text):,} chars")

    chunks   = _chunk(text)
    if not chunks:
        print(f"[KB]   [WARN] No chunks produced for {original_name}")
        return False

    t0       = time.monotonic()
    embedder = _get_embedder()
    passages = [f"passage: {c}" for c in chunks]
    vecs     = np.array(embedder.embed_documents(passages), dtype=np.float32)

    idx = faiss.IndexFlatIP(EMBEDDING_DIM)
    idx.add(vecs)

    with _lock:
        _indexes[user_id] = BusinessIndex(
            user_id=user_id,
            faiss_idx=idx,
            chunks=chunks,
            file_id=file_id,
            content_md5=content_md5
        )

    print(f"[KB]   Chunks : {len(chunks)}  |  Indexed in {time.monotonic()-t0:.2f}s")
    print("─" * 60)
    return True


# ── Build index for one user (DB lookup version, used by poller) ──────────────
def _build_index(user_id: str, force: bool = False) -> bool:
    """Looks up the user's file in MongoDB then delegates to _build_index_from_url."""
    db = _get_db()

    try:
        oid = ObjectId(user_id)
    except Exception:
        print(f"❌ Invalid ObjectId: {user_id}")
        return False

    file = db[FILES_COL].find_one(
        {"userId": oid, "status": "ready"},
        sort=[("updatedAt", -1)]
    )

    if not file:
        print(f"⚠️  No ready knowledge file for userId: {user_id}")
        return False

    return _build_index_from_url(
        user_id=user_id,
        file_url=file.get("storageUrl") or file.get("cloudinaryUrl", ""),
        file_id=str(file["_id"]),
        original_name=file.get("originalName", "unknown"),
        force=force
    )


# ── Retrieval ──────────────────────────────────────────────────────────────────
def retrieve_context(query: str, user_id: str) -> str:
    """~16ms embed + ~1ms FAISS = ~17ms total. Pure in-memory."""
    with _lock:
        biz = _indexes.get(user_id)

    if not biz:
        print(f"[RAG]  [WARN] No index for userId: {user_id}")
        return ""

    embedder  = _get_embedder()
    query_vec = np.array(
        [embedder.embed_query(f"query: {query}")],
        dtype=np.float32
    )

    scores, indices = biz.faiss_idx.search(query_vec, TOP_K)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx >= 0 and score > 0.3:
            results.append(biz.chunks[idx])

    if not results:
        print(f"[RAG]  No match (best score: {scores[0][0]:.3f})")
        return ""

    print(f"[RAG]  {len(results)} chunks retrieved (best: {scores[0][0]:.3f})")
    return "\n\n---\n\n".join(results)


def _normalize_phone(number: str) -> str:
    """Strip all spaces, dashes, parentheses — keep only + and digits."""
    return re.sub(r"[^\d+]", "", number)

def resolve_user_id(twilio_to_number: str) -> str | None:
    """RAM lookup. Hits MongoDB only on first call per number."""
    normalized = _normalize_phone(twilio_to_number)
    
    if normalized in _phone_map:
        return _phone_map[normalized]

    db   = _get_db()
    # Fetch all business users and normalize their numbers for comparison
    users = list(db[USERS_COL].find(
        {"role": "business_admin", "neoCallPhoneNumber": {"$exists": True}},
        {"_id": 1, "businessName": 1, "neoCallPhoneNumber": 1, "preferredLanguage": 1}
    ))

    matched_user = None
    for user in users:
        stored_phone = _normalize_phone(user.get("neoCallPhoneNumber", ""))
        if stored_phone == normalized:
            matched_user = user
            break

    if not matched_user:
        print(f"[KB]   [WARN] No business registered for {twilio_to_number}")
        return None

    user_id = str(matched_user["_id"])
    _phone_map[normalized] = user_id
    # Also cache the language so twilio_stream can use it
    _phone_map[f"{normalized}:lang"] = matched_user.get("preferredLanguage", "en") or "en"
    print(f"[KB]   {twilio_to_number} → {matched_user.get('businessName', user_id)}")

    with _lock:
        already_loaded = user_id in _indexes
    if not already_loaded:
        _build_index(user_id)

    return user_id


# ── Background poller ──────────────────────────────────────────────────────────
_stop_poll = threading.Event()   # set during shutdown to kill the poll loop


def _poll():
    """Every POLL_INTERVAL seconds, check all loaded businesses for file changes."""
    # Sleep in 1-second ticks so the thread responds to _stop_poll quickly
    # instead of blocking for the full POLL_INTERVAL on shutdown.
    elapsed = 0
    while not _stop_poll.is_set():
        time.sleep(1)
        elapsed += 1
        if elapsed < POLL_INTERVAL:
            continue
        elapsed = 0
        with _lock:
            user_ids = list(_indexes.keys())
        for uid in user_ids:
            if _stop_poll.is_set():
                return
            try:
                _build_index(uid)
                # Unchanged case is silent — _build_index_from_url logs on rebuild.
            except Exception as e:
                print(f"[KB]   [ERR]  Poll error for {uid}: {e}")


def stop_poller():
    """Signal the background poll thread to exit. Call from lifespan shutdown."""
    _stop_poll.set()


# ── Startup ────────────────────────────────────────────────────────────────────
def warmup():
    """
    Called once at server start.
    1. Loads embedding model into RAM
    2. Fetches + indexes knowledge files for ALL approved businesses
    3. Starts background poller for file-change detection
    """
    _get_db()
    _get_embedder()

    db    = _get_db()
    users = list(db[USERS_COL].find(
        {
            "role":               "business_admin",
            "approvalStatus":     "approved",
            "neoCallPhoneNumber": {"$exists": True, "$ne": ""}
        },
        {"_id": 1, "neoCallPhoneNumber": 1, "businessName": 1}
    ))

    print(f"[KB]   Preloading indexes for {len(users)} business(es)...")

    for user in users:
        user_id = str(user["_id"])
        phone   = user.get("neoCallPhoneNumber", "")

        if phone:
            normalized_phone= _normalize_phone(phone)
            _phone_map[normalized_phone] = user_id   # ← normalize here too
        
        _build_index(user_id)

    # Start file-change watcher
    t = threading.Thread(target=_poll, daemon=True)
    t.start()

    print(f"[ OK ]  KB  | {len(_indexes)} business index(es) loaded. "
          f"Poller every {POLL_INTERVAL}s.")