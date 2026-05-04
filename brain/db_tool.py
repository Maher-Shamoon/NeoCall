# brain/db_tool.py
"""
Company database tool.
Handles MongoDB (connection strings only), PostgreSQL, MySQL, SQLite.
MongoDB Atlas UI URLs are explicitly rejected with a clear message.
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


# ── Caches (per-process, TTL-based) ───────────────────────────────────────────
# Avoid hitting MongoDB Atlas on every turn for slow-changing config.
_DB_URL_TTL        = float(os.getenv("DB_URL_CACHE_TTL", "60"))   # seconds
_SCHEMA_HINT_TTL   = float(os.getenv("DB_SCHEMA_CACHE_TTL", "300"))  # seconds
_db_url_cache:      dict[str, tuple[float, Optional[str]]] = {}
_schema_hint_cache: dict[str, tuple[float, str]]            = {}
_cache_lock = threading.Lock()


# Reuse a single ChatGroq client per (model, temperature) — avoids httpx +
# auth re-init on every DB query. Saves ~10-30ms per LLM call.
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
    """Detect MongoDB Atlas web console URLs — not usable as connection strings."""
    return "cloud.mongodb.com" in url or "mongodb.net/v2" in url


def _detect_db_type(url: str) -> str:
    url_lower = url.lower()
    if _is_atlas_ui_url(url_lower):
        return "atlas_ui"   # browser URL, not a connection string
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
    """
    Pick a MongoDB database to query.
    Many connection strings (especially Atlas) omit the DB name in the path,
    causing client.get_default_database() to return None. In that case we
    fall back to the first non-system database the user has access to.
    """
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

        prompt = ChatPromptTemplate.from_template("""
You are a MongoDB query generator.
Available collections: {collections}
Customer question: {question}

Respond ONLY with valid JSON (no markdown, no explanation):
{{"collection": "name", "filter": {{}}, "projection": {{}}, "limit": 5}}

Rules:
- The customer question may be in ANY language (English, Urdu, Hindi, French,
  Spanish, etc.) and may use a non-Latin script. Translate it semantically into
  English keywords / IDs before matching against the collection schema.
- Collection names and field names are ALWAYS in English — use them as-is.
- Numeric IDs (order numbers, phone numbers, etc.) appear verbatim in any
  script; preserve digits exactly as the customer said them.
- Pick the most relevant collection.
- Build a specific filter from keywords / IDs in the question.
- If no relevant collection exists, use: {{"collection": "none"}}
""")

        raw   = (prompt | llm | StrOutputParser()).invoke({
            "collections": ", ".join(collections),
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

        engine     = sqlalchemy.create_engine(db_url, connect_args={"connect_timeout": 5})
        inspector  = inspect(engine)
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


# ── Public API ─────────────────────────────────────────────────────────────────

def get_company_db_url(user_id: str) -> Optional[str]:
    """Fetch companyDatabaseUrl from aiconfigs collection. Returns None if unusable.

    Cached per user_id with a short TTL — called twice per turn so caching
    saves a Mongo round-trip.
    """
    if not user_id:
        return None

    now = time.monotonic()
    with _cache_lock:
        cached = _db_url_cache.get(user_id)
        if cached and (now - cached[0]) < _DB_URL_TTL:
            return cached[1]

    from brain.vectorstore import _get_db
    try:
        db  = _get_db()
        doc = db["aiconfigs"].find_one(
            {"userId": ObjectId(user_id)},
            {"companyDatabaseUrl": 1}
        )
        url = (doc or {}).get("companyDatabaseUrl", "") or ""
        url = url.strip()
        if not url:
            print(f"[DB]   companyDatabaseUrl is empty for user {user_id[:8]}")
            result: Optional[str] = None
        elif _is_atlas_ui_url(url):
            print(f"[DB]   companyDatabaseUrl is a MongoDB Atlas UI URL — not usable. "
                  f"Provide: mongodb+srv://user:pass@cluster.mongodb.net/dbname")
            result = None
        else:
            print(f"[DB]   companyDatabaseUrl loaded for user {user_id[:8]}: {url[:40]}...")
            result = url

        with _cache_lock:
            _db_url_cache[user_id] = (now, result)
        return result
    except Exception as e:
        print(f"⚠️  Could not fetch companyDatabaseUrl: {e}")
        return None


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


def needs_db_lookup(question: str, agent_notes: str = "") -> bool:
    """
    Determines whether the user's question requires a live database lookup.
    Uses LLM classification so it works in ANY language/script without hardcoded
    keyword lists. Falls back to False on error (safe default — no spurious lookups).
    """
    if not question or not question.strip():
        return False
    try:
        from langchain_core.output_parsers import StrOutputParser
        from langchain_core.prompts import ChatPromptTemplate

        llm    = _get_llm(0)
        prompt = ChatPromptTemplate.from_template(
            "Does the following customer message require looking up personal "
            "or account-specific information from a database? Examples that DO: "
            "asking about their order status, delivery, invoice, payment, account "
            "balance, product they purchased, booking, subscription, tracking. "
            "Examples that do NOT: general product questions, pricing, business "
            "hours, greetings, complaints about quality.\n\n"
            "The message may be in any language. Evaluate the intent, not the words.\n\n"
            "Customer message: \"{question}\"\n\n"
            "Reply with exactly one word: YES or NO."
        )
        result = (prompt | llm | StrOutputParser()).invoke({"question": question})
        return result.strip().upper().startswith("YES")
    except Exception as e:
        print(f"[DB]   needs_db_lookup error: {e} — defaulting to False")
        return False


def get_db_schema_hint(db_url: str) -> str:
    """
    Returns a brief schema hint so the agent knows what fields to ask
    the customer to provide for validation (e.g. order_id, name, email).

    Cached per db_url — schema rarely changes, but this was called on every
    DB-lookup turn and required several Mongo round-trips (list_collection_names
    + find_one per collection). Caching cuts ~100-300ms off each such turn.
    """
    if not db_url:
        return ""

    now = time.monotonic()
    with _cache_lock:
        cached = _schema_hint_cache.get(db_url)
        if cached and (now - cached[0]) < _SCHEMA_HINT_TTL:
            return cached[1]

    db_type = _detect_db_type(db_url)
    if db_type != "mongodb":
        with _cache_lock:
            _schema_hint_cache[db_url] = (now, "")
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

        with _cache_lock:
            _schema_hint_cache[db_url] = (now, result)
        return result

    except Exception:
        return ""
    finally:
        if client:
            try:
                client.close()
            except Exception:
                pass