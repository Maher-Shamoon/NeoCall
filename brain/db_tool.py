# brain/db_tool.py
"""
Company database tool.
Handles MongoDB (connection strings only), PostgreSQL, MySQL, SQLite.
MongoDB Atlas UI URLs are explicitly rejected with a clear message.

Config preloading & real-time change detection:
  - companyDatabaseUrl and audioFileUrl are loaded from aiconfigs at startup
    and kept in memory so calls never pay a Mongo round-trip to resolve them.
  - A background poller (same pattern as vectorstore.py) checks every
    CONFIG_POLL_INTERVAL seconds for changes. On URL change:
      • companyDatabaseUrl: cache updated, schema hint invalidated immediately.
      • audioFileUrl: old voice clone evicted from TTS cache so the next call
        re-clones with the new audio file.
"""

import json
import os
import re
import time
import threading
from typing import Optional

from bson import ObjectId
from pymongo import MongoClient
from brain.config import LLM_MODEL, LLM_TEMPERATURE


# ── Poll interval ──────────────────────────────────────────────────────────────
CONFIG_POLL_INTERVAL = int(os.getenv("CONFIG_POLL_INTERVAL", "60"))  # seconds

# ── Per-user config store ──────────────────────────────────────────────────────
# {user_id: {"db_url": str|None, "audio_url": str|None}}
# Populated at startup via preload_all_configs(), kept current by _config_poll().
_config_store: dict[str, dict] = {}
_config_lock  = threading.Lock()

# ── Schema hint cache (keyed by db_url, invalidated when URL changes) ──────────
_schema_hint_cache: dict[str, str] = {}   # db_url → hint string
_schema_lock = threading.Lock()

# ── Poller stop event ──────────────────────────────────────────────────────────
_stop_poll = threading.Event()


# ── LLM cache ─────────────────────────────────────────────────────────────────
_LLM_CACHE: dict = {}
_LLM_LOCK = threading.Lock()


def _get_llm(temperature: float = 0):
    from langchain_groq import ChatGroq
    key = (LLM_MODEL, float(temperature))
    inst = _LLM_CACHE.get(key)
    if inst is None:
        with _LLM_LOCK:
            inst = _LLM_CACHE.get(key)
            if inst is None:
                inst = ChatGroq(model=LLM_MODEL, temperature=temperature)
                _LLM_CACHE[key] = inst
    return inst


# ── URL validation & type detection ───────────────────────────────────────────

def _is_atlas_ui_url(url: str) -> bool:
    return "cloud.mongodb.com" in url or "mongodb.net/v2" in url


def _detect_db_type(url: str) -> str:
    url_lower = url.lower()
    if _is_atlas_ui_url(url_lower):
        return "atlas_ui"
    if "mongodb+srv://" in url_lower or "mongodb://" in url_lower:
        return "mongodb"
    if url_lower.startswith("postgresql://") or url_lower.startswith("postgres://"):
        return "postgresql"
    if url_lower.startswith("mysql://") or url_lower.startswith("mysql+"):
        return "mysql"
    if url_lower.startswith("sqlite://"):
        return "sqlite"
    return "unknown"


def _resolve_mongo_db(client):
    try:
        db = client.get_default_database()
        if db is not None:
            return db
    except Exception:
        pass
    system_dbs = {"admin", "config", "local"}
    try:
        for name in client.list_database_names():
            if name not in system_dbs:
                return client[name]
    except Exception:
        return None
    return None


# ── Config fetch from MongoDB (single user) ────────────────────────────────────

def _fetch_config_for_user(user_id: str) -> dict:
    """
    Fetch companyDatabaseUrl and audioFileUrl for one user from aiconfigs.
    Returns {"db_url": str|None, "audio_url": str|None}.
    """
    from brain.vectorstore import _get_db
    try:
        db  = _get_db()
        doc = db["aiconfigs"].find_one(
            {"userId": ObjectId(user_id)},
            {"companyDatabaseUrl": 1, "audioFileUrl": 1}
        )
        if not doc:
            return {"db_url": None, "audio_url": None}

        raw_db  = (doc.get("companyDatabaseUrl") or "").strip()
        raw_aud = (doc.get("audioFileUrl") or "").strip()

        if not raw_db:
            db_url = None
        elif _is_atlas_ui_url(raw_db):
            print(f"[DB]   [WARN] companyDatabaseUrl for {user_id[:8]} is an Atlas UI URL — ignored")
            db_url = None
        else:
            db_url = raw_db

        return {"db_url": db_url, "audio_url": raw_aud or None}
    except Exception as e:
        print(f"[DB]   [WARN] _fetch_config_for_user({user_id[:8]}): {e}")
        return {"db_url": None, "audio_url": None}


# ── Startup preload ────────────────────────────────────────────────────────────

def preload_all_configs():
    """
    Called once at server startup (after MongoDB is connected).
    Loads companyDatabaseUrl + audioFileUrl for ALL approved businesses
    into _config_store so calls never wait for a Mongo round-trip.
    Also pre-warms schema hints for every loaded DB URL.
    Starts the background poller for real-time change detection.
    """
    from brain.vectorstore import _get_db
    try:
        db    = _get_db()
        users = list(db["users"].find(
            {
                "role":               "business_admin",
                "approvalStatus":     "approved",
                "neoCallPhoneNumber": {"$exists": True, "$ne": ""},
            },
            {"_id": 1}
        ))
        user_ids = [str(u["_id"]) for u in users]

        print(f"[DB]   Preloading configs for {len(user_ids)} business(es)...")
        for uid in user_ids:
            cfg = _fetch_config_for_user(uid)
            with _config_lock:
                _config_store[uid] = cfg
            if cfg["db_url"]:
                print(f"[DB]   {uid[:8]} → DB: {cfg['db_url'][:40]}...")
                # Pre-warm schema hint in background (non-blocking)
                threading.Thread(
                    target=get_db_schema_hint,
                    args=(cfg["db_url"],),
                    daemon=True,
                ).start()
            if cfg["audio_url"]:
                print(f"[DB]   {uid[:8]} → Audio: {cfg['audio_url'][:40]}...")

        print(f"[DB]   Config preload complete.")
    except Exception as e:
        print(f"[DB]   [WARN] preload_all_configs error: {e}")

    # Start poller regardless — it will pick up new users too
    t = threading.Thread(target=_config_poll, daemon=True)
    t.start()
    print(f"[DB]   Config poller started (interval: {CONFIG_POLL_INTERVAL}s)")


def _config_poll():
    """
    Background thread: every CONFIG_POLL_INTERVAL seconds, re-fetch
    companyDatabaseUrl + audioFileUrl for all known users and apply changes.
    """
    elapsed = 0
    while not _stop_poll.is_set():
        time.sleep(1)
        elapsed += 1
        if elapsed < CONFIG_POLL_INTERVAL:
            continue
        elapsed = 0

        with _config_lock:
            user_ids = list(_config_store.keys())

        for uid in user_ids:
            if _stop_poll.is_set():
                return
            try:
                new_cfg = _fetch_config_for_user(uid)
                with _config_lock:
                    old_cfg = _config_store.get(uid, {})

                old_db  = old_cfg.get("db_url")
                new_db  = new_cfg["db_url"]
                old_aud = old_cfg.get("audio_url")
                new_aud = new_cfg["audio_url"]

                changed = False

                if new_db != old_db:
                    print(f"[DB]   [{uid[:8]}] companyDatabaseUrl changed — updating cache")
                    # Invalidate old schema hint
                    if old_db:
                        with _schema_lock:
                            _schema_hint_cache.pop(old_db, None)
                    # Pre-warm new schema hint
                    if new_db:
                        threading.Thread(
                            target=get_db_schema_hint,
                            args=(new_db,),
                            daemon=True,
                        ).start()
                    changed = True

                if new_aud != old_aud:
                    print(f"[DB]   [{uid[:8]}] audioFileUrl changed — evicting voice clone cache")
                    try:
                        from brain.tts import _voice_clone_cache, _clone_lock
                        # Clear ALL sentinels including _CLONE_PLAN_ERROR so that
                        # a user who upgrades their plan AND changes the URL gets a retry.
                        with _clone_lock:
                            _voice_clone_cache.pop(uid, None)
                        # Trigger re-clone in background so next call gets new voice
                        if new_aud:
                            def _reclone(u=uid, url=new_aud):
                                from brain.tts import _get_or_create_cloned_voice
                                _get_or_create_cloned_voice(u, url)
                            threading.Thread(target=_reclone, daemon=True).start()
                    except Exception as e:
                        print(f"[DB]   [{uid[:8]}] Voice clone eviction error: {e}")
                    changed = True

                if changed:
                    with _config_lock:
                        _config_store[uid] = new_cfg

            except Exception as e:
                print(f"[DB]   [ERR]  Poll error for {uid[:8]}: {e}")


def stop_config_poller():
    """Signal the background poll thread to exit. Call from lifespan shutdown."""
    _stop_poll.set()


# ── Public API ─────────────────────────────────────────────────────────────────

def get_company_db_url(user_id: str) -> Optional[str]:
    """
    Return companyDatabaseUrl for a user.
    Served from in-memory _config_store (populated at startup, kept current by poller).
    Falls back to a live Mongo fetch if the user wasn't in the preloaded set.
    """
    if not user_id:
        return None

    with _config_lock:
        if user_id in _config_store:
            return _config_store[user_id].get("db_url")

    # User not preloaded (e.g. new business registered after startup) — fetch live
    cfg = _fetch_config_for_user(user_id)
    with _config_lock:
        _config_store[user_id] = cfg
    if cfg["db_url"]:
        print(f"[DB]   companyDatabaseUrl live-loaded for user {user_id[:8]}: {cfg['db_url'][:40]}...")
        threading.Thread(target=get_db_schema_hint, args=(cfg["db_url"],), daemon=True).start()
    return cfg["db_url"]


def get_audio_url(user_id: str) -> Optional[str]:
    """Return audioFileUrl for a user from the in-memory config store."""
    if not user_id:
        return None
    with _config_lock:
        if user_id in _config_store:
            return _config_store[user_id].get("audio_url")
    cfg = _fetch_config_for_user(user_id)
    with _config_lock:
        _config_store[user_id] = cfg
    return cfg["audio_url"]


def query_company_db(db_url: str, user_question: str) -> str:
    """
    Query company DB. Returns:
      - JSON string with results
      - "NO_RECORDS" if query ran but found nothing
      - "DATABASE_EMPTY" if DB has no data
      - "" if query not applicable / error
    """
    db_type = _detect_db_type(db_url)
    print(f"🔍 Company DB | type: {db_type} | q: {user_question[:60]}")

    if db_type == "atlas_ui":
        print("⚠️  Atlas UI URL rejected — not a connection string")
        return ""
    elif db_type == "mongodb":
        return _query_mongodb(db_url, user_question)
    elif db_type in ("postgresql", "mysql", "sqlite"):
        return _query_sql(db_url, user_question)
    else:
        print(f"⚠️  Unsupported DB URL format: {db_url[:40]}...")
        return ""


def needs_db_lookup(question: str, conversation_context: str = "") -> bool:
    """
    LLM-based YES/NO — works in any language/script.
    conversation_context: recent turns joined as a string — helps the LLM
    understand short/ambiguous replies like "A233Q" that only make sense
    in context (e.g. agent asked "what is your order ID?").
    Falls back to False on error (safe default).
    """
    if not question or not question.strip():
        return False
    try:
        from langchain_core.output_parsers import StrOutputParser
        from langchain_core.prompts import ChatPromptTemplate

        ctx_block = (
            f"\nRecent conversation (for context):\n{conversation_context}\n"
            if conversation_context else ""
        )

        llm    = _get_llm(0)
        prompt = ChatPromptTemplate.from_template(
            "Does the customer's latest message (read in context of the conversation) "
            "require looking up personal or account-specific information from a database?\n"
            "Examples that DO: asking about order status, delivery, invoice, payment, "
            "account balance, purchased product, booking, subscription, tracking. "
            "Also YES when the customer is responding with an ID/number/email that "
            "the agent just asked for (e.g. agent asked 'what is your order ID?' and "
            "customer replied 'A233Q' or just digits — that is a DB lookup trigger).\n"
            "Examples that do NOT: general product questions, pricing, business hours, "
            "greetings, complaints about quality.\n\n"
            "The message may be in any language. Evaluate intent, not words.\n"
            "{ctx_block}"
            "Customer's latest message: \"{question}\"\n\n"
            "Reply with exactly one word: YES or NO."
        )
        result = (prompt | llm | StrOutputParser()).invoke({
            "question":  question,
            "ctx_block": ctx_block,
        })
        return result.strip().upper().startswith("YES")
    except Exception as e:
        print(f"[DB]   needs_db_lookup error: {e} — defaulting to False")
        return False


def get_db_schema_hint(db_url: str) -> str:
    """
    Returns a brief schema hint (collection/table names + field names).
    Cached in memory per db_url — invalidated by poller on URL change.
    """
    if not db_url:
        return ""

    with _schema_lock:
        cached = _schema_hint_cache.get(db_url)
        if cached is not None:
            return cached

    db_type = _detect_db_type(db_url)
    if db_type not in ("mongodb",):
        # SQL schemas are fetched inline during query — skip pre-caching
        with _schema_lock:
            _schema_hint_cache[db_url] = ""
        return ""

    client = None
    try:
        client = MongoClient(db_url, serverSelectionTimeoutMS=3000)
        db     = _resolve_mongo_db(client)
        if db is None:
            result = ""
        else:
            schema_hint = []
            for col_name in db.list_collection_names()[:5]:
                sample = db[col_name].find_one()
                if sample:
                    fields = [k for k in sample.keys() if k != "_id"][:8]
                    schema_hint.append(f"{col_name}: {', '.join(fields)}")
            result = "\n".join(schema_hint)
            print(f"[DB]   Schema hint loaded → db={db.name}\n{result}")

        with _schema_lock:
            _schema_hint_cache[db_url] = result
        return result

    except Exception as e:
        print(f"[DB]   Schema hint error: {e}")
        return ""
    finally:
        if client:
            try:
                client.close()
            except Exception:
                pass


# ── MongoDB query ──────────────────────────────────────────────────────────────

def _query_mongodb(db_url: str, user_question: str) -> str:
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate

    client = None
    try:
        client = MongoClient(db_url, serverSelectionTimeoutMS=5000)
        db     = _resolve_mongo_db(client)
        if db is None:
            print("⚠️  No usable database found in company MongoDB URI")
            return ""

        collections = db.list_collection_names()
        print(f"[DB]   Connected → db={db.name} | collections={collections}")
        if not collections:
            return "DATABASE_EMPTY"

        llm = _get_llm(0)

        # Get schema hint for richer filter generation
        schema_hint = ""
        try:
            schema_hint = get_db_schema_hint(db_url)
        except Exception:
            pass
        if not schema_hint:
            # Build inline if cache miss
            try:
                schema_lines = []
                for col_name in collections[:5]:
                    sample = db[col_name].find_one()
                    if sample:
                        fields = [k for k in sample.keys() if k != "_id"][:10]
                        schema_lines.append(f"{col_name}: {', '.join(fields)}")
                schema_hint = "\n".join(schema_lines)
            except Exception:
                pass

        prompt = ChatPromptTemplate.from_template("""
You are a MongoDB query generator.
Available collections: {collections}

DATABASE SCHEMA (collection: field1, field2, ...):
{schema}

Conversation context (includes customer identifier values):
{question}

Respond ONLY with valid JSON (no markdown, no explanation):
{{"collection": "name", "filter": {{}}, "projection": {{}}, "limit": 5}}

CRITICAL RULES:
- You MUST filter by a customer identifier field (e.g. email, phone, orderId,
  order_id, userId, customerId, name). Extract the identifier VALUE from the
  conversation context and use it in the filter.
- NEVER build a filter using only status, category, or non-identifier fields
  without also including a customer identifier.
- The conversation context may be in ANY language. Extract identifier values
  (numbers, emails, names) verbatim — they are language-neutral.
- Numeric IDs appear as digits in any script; preserve them exactly.
- Pick the most relevant collection for the customer's question.
- If no customer identifier was provided and no relevant collection exists:
  use {{"collection": "none"}}
""")

        raw = (prompt | llm | StrOutputParser()).invoke({
            "collections": ", ".join(collections),
            "schema":      schema_hint or "(schema not available)",
            "question":    user_question,
        })

        match = re.search(r'\{.*\}', raw, re.DOTALL)
        if not match:
            return ""

        query_obj  = json.loads(match.group())
        collection = query_obj.get("collection", "none")

        print(f"[DB]   LLM query → collection={collection} filter={query_obj.get('filter', {})}")
        if collection == "none" or collection not in collections:
            print(f"[DB]   collection '{collection}' not found in {collections}")
            return ""

        results = list(
            db[collection]
            .find(query_obj.get("filter", {}), query_obj.get("projection") or None)
            .limit(min(int(query_obj.get("limit", 5)), 10))
        )

        print(f"[DB]   Found {len(results)} record(s) in '{collection}'")
        if not results:
            return "NO_RECORDS"

        def clean(doc):
            return {k: str(v) if isinstance(v, ObjectId) else v for k, v in doc.items()}

        return json.dumps([clean(r) for r in results], indent=2, default=str)

    except Exception as e:
        print(f"⚠️  MongoDB query error: {e}")
        return ""
    finally:
        if client:
            try:
                client.close()
            except Exception:
                pass


# ── SQL query ──────────────────────────────────────────────────────────────────

def _query_sql(db_url: str, user_question: str) -> str:
    try:
        import sqlalchemy
        from sqlalchemy import inspect, text

        from langchain_core.output_parsers import StrOutputParser
        from langchain_core.prompts import ChatPromptTemplate

        engine      = sqlalchemy.create_engine(db_url, connect_args={"connect_timeout": 5})
        inspector   = inspect(engine)
        table_names = inspector.get_table_names()

        if not table_names:
            return "DATABASE_EMPTY"

        schema_info = []
        for table in table_names[:10]:
            try:
                cols = [c["name"] for c in inspector.get_columns(table)]
                schema_info.append(f"{table}({', '.join(cols)})")
            except Exception:
                schema_info.append(table)

        llm = _get_llm(0)

        prompt = ChatPromptTemplate.from_template("""
SQL query generator. Schema: {schema}
Question: {question}
Rules:
- Question may be in any language / script — translate semantically to match
  the English column names above. Numeric IDs are kept verbatim.
- SELECT only, LIMIT 5, respond with SQL only, no markdown.
- If irrelevant: SELECT NULL
""")

        sql = (prompt | llm | StrOutputParser()).invoke({
            "schema":   "\n".join(schema_info),
            "question": user_question,
        }).strip()

        if not sql.upper().strip().startswith("SELECT"):
            return ""
        if "SELECT NULL" in sql.upper():
            return ""

        with engine.connect() as conn:
            result = conn.execute(text(sql))
            rows   = result.fetchmany(5)
            cols   = list(result.keys())

        if not rows:
            return "NO_RECORDS"

        return json.dumps([dict(zip(cols, row)) for row in rows], indent=2, default=str)

    except Exception as e:
        print(f"⚠️  SQL query error: {e}")
        return ""
