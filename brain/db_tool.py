# brain/db_tool.py
"""
Company database tool.
Handles MongoDB (connection strings only), PostgreSQL, MySQL, SQLite.
MongoDB Atlas UI URLs are explicitly rejected with a clear message.
"""

import json
import os
import re
from typing import Optional

from bson import ObjectId
from pymongo import MongoClient
from brain.config import LLM_MODEL, LLM_TEMPERATURE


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
    from langchain_groq import ChatGroq

    client = None
    try:
        client = MongoClient(db_url, serverSelectionTimeoutMS=5000)
        db     = _resolve_mongo_db(client)
        if db is None:
            print("⚠️  No usable database found in company MongoDB URI")
            return ""

        collections = db.list_collection_names()
        if not collections:
            return "DATABASE_EMPTY"

        # llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)
        llm = ChatGroq(model=LLM_MODEL,temperature=0)# override env

        prompt = ChatPromptTemplate.from_template("""
You are a MongoDB query generator.
Available collections: {collections}
Customer question: {question}

Respond ONLY with valid JSON (no markdown, no explanation):
{{"collection": "name", "filter": {{}}, "projection": {{}}, "limit": 5}}

Rules:
- Pick the most relevant collection
- Build a specific filter from keywords in the question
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

        if collection == "none" or collection not in collections:
            return ""

        results = list(
            db[collection]
            .find(query_obj.get("filter", {}), query_obj.get("projection") or None)
            .limit(min(int(query_obj.get("limit", 5)), 10))
        )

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
        from langchain_groq import ChatGroq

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

        llm = ChatGroq(model=LLM_MODEL, temperature=0)

        prompt = ChatPromptTemplate.from_template("""
SQL query generator. Schema: {schema}
Question: {question}
Rules: SELECT only, LIMIT 5, respond with SQL only, no markdown.
If irrelevant: SELECT NULL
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
    """Fetch companyDatabaseUrl from users collection. Returns None if unusable."""
    from brain.vectorstore import _get_db
    try:
        db   = _get_db()
        user = db["users"].find_one(
            {"_id": ObjectId(user_id)},
            {"companyDatabaseUrl": 1}
        )
        url = (user or {}).get("companyDatabaseUrl", "") or ""
        url = url.strip()
        if not url:
            return None
        if _is_atlas_ui_url(url):
            print(f"⚠️  companyDatabaseUrl is a MongoDB Atlas UI URL, not a connection string. "
                  f"Business must provide: mongodb+srv://user:pass@cluster.mongodb.net/dbname")
            return None
        return url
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
    """Fast heuristic — does this question need a live DB lookup?"""
    keywords = [
        "order", "invoice", "account", "balance", "payment", "status",
        "track", "shipment", "delivery", "appointment", "booking",
        "record", "history", "transaction", "receipt", "bill",
        "subscription", "plan", "expire", "due", "overdue",
        "my ", "check ", "find ", "look up", "search ", "where is",
        "when is", "what is my", "show me", "tell me my", "shipped",
    ]
    q = question.lower()
    return any(kw in q for kw in keywords)


def get_db_schema_hint(db_url: str) -> str:
    """
    Returns a brief schema hint so the agent knows what fields to ask
    the customer to provide for validation (e.g. order_id, name, email).
    Called once when a DB lookup is first needed.
    """
    db_type = _detect_db_type(db_url)
    if db_type != "mongodb":
        return ""

    client = None
    try:
        client = MongoClient(db_url, serverSelectionTimeoutMS=3000)
        db     = _resolve_mongo_db(client)
        if db is None:
            return ""

        schema_hint = []
        for col_name in db.list_collection_names()[:5]:
            sample = db[col_name].find_one()
            if sample:
                fields = [k for k in sample.keys() if k != "_id"][:8]
                schema_hint.append(f"{col_name}: {', '.join(fields)}")

        return "\n".join(schema_hint)

    except Exception:
        return ""
    finally:
        if client:
            try:
                client.close()
            except Exception:
                pass