# brain/graph.py

from typing import Annotated, Optional, Sequence
from typing_extensions import TypedDict

from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from brain.config import LLM_MODEL, LLM_TEMPERATURE
import os

from .db_tool import (
    get_company_db_url,
    get_db_schema_hint,
    needs_db_lookup,
    query_company_db,
)
from .vectorstore import retrieve_context
from .localization import _normalize as _norm_lang, LANG_NAMES, _LANG_ALIASES as _LANG_NAME_TO_CODE


# ── State ──────────────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    messages:             Annotated[Sequence[BaseMessage], add_messages]
    user_id:              str
    agent_notes:          str
    call_type:            str    # "inbound" | "outbound"
    ai_config:            dict   # full aiconfigs.preferences snapshot
    db_result:            str
    needs_db:             bool
    history:              list   # {"role": "user"|"assistant", "content": "..."}
    primary_language:     str    # aiconfigs.preferences.primaryLanguage
    secondary_language:   str    # aiconfigs.preferences.secondaryLanguage
    active_language:      str    # detected language for this turn
    irrelevant_count:     int    # consecutive irrelevant user turns
    db_validation_needed: bool   # True when we need to ask customer for ID
    db_schema_hint:       str    # field names to help agent ask right questions
    rag_context:          str    # RAG retrieval result (pre-fetched in db_lookup)


# ── Helpers ────────────────────────────────────────────────────────────────────

def _format_history(history: list) -> str:
    if not history:
        return ""
    lines = []
    for turn in history[-20:]:
        role = "Customer" if turn.get("role") == "user" else "Agent"
        lines.append(f"{role}: {turn.get('content', '')}")
    return "\n".join(lines)


_NATURAL_STYLE = "Speak naturally like a local on a phone call. Short, simple sentences. No formal/literary language."

# Per-language style overrides — used when the standard natural style is insufficient.
_LANG_STYLE: dict[str, str] = {
    "ur": (
        "بالکل قدرتی اردو میں بات کریں جیسے فون پر کوئی دوست بات کرتا ہے۔ "
        "چھوٹے، سادہ جملے۔ آپ/جی/ہاں/کریں/ہوگا جیسے عام الفاظ استعمال کریں۔ "
        "انگریزی الفاظ سے پرہیز کریں۔ رومن اردو بالکل نہیں۔ صرف اردو رسم الخط۔"
    ),
    "ar": (
        "تحدث بالعربية العامية الطبيعية كما يتحدث الناس في المكالمات الهاتفية. "
        "جمل قصيرة وبسيطة. لا حروف رومانية."
    ),
    "hi": (
        "बिल्कुल स्वाभाविक हिंदी में बात करें जैसे फोन पर बात होती है। "
        "छोटे, सरल वाक्य। देवनागरी लिपि ही। रोमन नहीं।"
    ),
}


_SCRIPT_MAP: dict[str, tuple[str, str]] = {
    # Latin-script languages
    "en": ("English",       "Latin"), "fr": ("French",       "Latin"),
    "es": ("Spanish",       "Latin"), "pt": ("Portuguese",   "Latin"),
    "it": ("Italian",       "Latin"), "de": ("German",       "Latin"),
    "nl": ("Dutch",         "Latin"), "pl": ("Polish",       "Latin"),
    "sv": ("Swedish",       "Latin"), "da": ("Danish",       "Latin"),
    "no": ("Norwegian",     "Latin"), "fi": ("Finnish",      "Latin"),
    "tr": ("Turkish",       "Latin"), "id": ("Indonesian",   "Latin"),
    "ms": ("Malay",         "Latin"), "vi": ("Vietnamese",   "Latin"),
    "ro": ("Romanian",      "Latin"), "cs": ("Czech",        "Latin"),
    "sk": ("Slovak",        "Slovak/Latin"), "hu": ("Hungarian", "Latin"),
    "ca": ("Catalan",       "Latin"), "et": ("Estonian",     "Latin"),
    "lv": ("Latvian",       "Latin"), "lt": ("Lithuanian",   "Latin"),
    "bs": ("Bosnian",       "Latin"), "hr": ("Croatian",     "Latin"),
    "sl": ("Slovenian",     "Latin"), "tl": ("Tagalog",      "Latin"),
    # Cyrillic-script languages
    "ru": ("Russian",       "Cyrillic script"), "uk": ("Ukrainian", "Cyrillic script"),
    "bg": ("Bulgarian",     "Cyrillic script"), "sr": ("Serbian",   "Cyrillic script"),
    "mk": ("Macedonian",    "Cyrillic script"), "be": ("Belarusian","Cyrillic script"),
    # Devanagari-script languages
    "hi": ("Hindi",         "Devanagari script"), "mr": ("Marathi",  "Devanagari script"),
    "ne": ("Nepali",        "Devanagari script"),
    # Arabic/Perso-Arabic-script languages
    "ar": ("Arabic",        "Arabic script"),
    "ur": ("Urdu",          "Nastaliq/Urdu script"),
    "fa": ("Persian",       "Persian script"),
    "he": ("Hebrew",        "Hebrew script"),
    # South/Southeast Asian scripts
    "zh": ("Mandarin Chinese", "Chinese characters"),
    "ja": ("Japanese",      "Japanese script (Hiragana/Katakana/Kanji)"),
    "ko": ("Korean",        "Hangul script"),
    "th": ("Thai",          "Thai script"),
    "bn": ("Bengali",       "Bengali script"),
    "gu": ("Gujarati",      "Gujarati script"),
    "ta": ("Tamil",         "Tamil script"),
    "te": ("Telugu",        "Telugu script"),
    "kn": ("Kannada",       "Kannada script"),
    "el": ("Greek",         "Greek script"),
}


def _language_instruction(lang: str) -> str:
    code = _norm_lang(lang)
    lang_name, script = _SCRIPT_MAP.get(code, ("English", "Latin"))

    if lang_name == "English":
        return _NATURAL_STYLE

    # Use per-language style guide if available — provides native grammar rules.
    lang_style = _LANG_STYLE.get(code, _NATURAL_STYLE)
    return f"LANGUAGE: Respond ONLY in {lang_name} ({script}). No romanization. No English words unless the customer used them.\n{lang_style}"


_EXPLICIT_LANG_PATTERNS = [
    # English switch requests: "talk to me in Arabic", "speak Arabic", "reply in Urdu" etc.
    (r"\b(?:speak|talk|reply|respond|write|answer|converse|communicate)\s+(?:to\s+me\s+)?(?:in|using)\s+(\w+)\b", 1),
    # "use Arabic", "use Urdu"
    (r"\buse\s+(\w+)\s*(?:language|please|now)?\b", 1),
    # "switch to Arabic", "switch to Urdu"
    (r"\bswitch\s+to\s+(\w+)\b", 1),
    # Arabic/Urdu phrasing for "talk to me in [lang]": handle via script detection below
]

def _detect_explicit_lang_request(text: str, primary: str, secondary: str) -> str | None:
    """
    Detect explicit language-switch requests like "talk to me in Arabic".
    Returns the matching lang code (primary or secondary) or None.
    """
    import re as _re
    t = text.lower()
    primary_code   = _norm_lang(primary)
    secondary_code = _norm_lang(secondary)

    for pattern, group in _EXPLICIT_LANG_PATTERNS:
        m = _re.search(pattern, t)
        if m:
            lang_word = m.group(group).lower().rstrip(".,!?")
            # Map word to code
            code = _LANG_NAME_TO_CODE.get(lang_word)
            if code == secondary_code:
                return secondary_code
            if code == primary_code:
                return primary_code
    return None


def _detect_active_language(text: str, primary: str, secondary: str) -> str:
    """
    Detect which of primary/secondary language dominates the customer's message.
    Uses character-script heuristics — no network call, ~0ms.
    Falls back to primary if detection is ambiguous.
    """
    import unicodedata

    primary_code   = _norm_lang(primary)
    secondary_code = _norm_lang(secondary)

    # Explicit switch request takes highest priority (e.g. "talk to me in Arabic")
    explicit = _detect_explicit_lang_request(text, primary, secondary)
    if explicit:
        return explicit

    if primary_code == secondary_code or secondary_code == "en" and primary_code == "en":
        return primary_code

    def _script_votes(s: str) -> dict[str, int]:
        votes: dict[str, int] = {}
        for ch in s:
            if ch.isspace() or not ch.isalpha():
                continue
            cat = unicodedata.category(ch)
            name = unicodedata.name(ch, "")
            if "ARABIC" in name:
                # Distinguish Urdu (Arabic Extended) vs Arabic
                cp = ord(ch)
                if 0x0600 <= cp <= 0x06FF or 0xFB50 <= cp <= 0xFDFF:
                    votes["ar"] = votes.get("ar", 0) + 1
                    votes["ur"] = votes.get("ur", 0) + 1
            elif "DEVANAGARI" in name:
                votes["hi"] = votes.get("hi", 0) + 1
            elif cat.startswith("L") and ord(ch) < 0x0250:
                votes["en"] = votes.get("en", 0) + 1
                votes["fr"] = votes.get("fr", 0) + 1
                votes["es"] = votes.get("es", 0) + 1
                votes["de"] = votes.get("de", 0) + 1
                votes["pt"] = votes.get("pt", 0) + 1
                votes["it"] = votes.get("it", 0) + 1
            elif "CJK" in name or "HIRAGANA" in name or "KATAKANA" in name:
                votes["zh"] = votes.get("zh", 0) + 1
                votes["ja"] = votes.get("ja", 0) + 1
        return votes

    votes = _script_votes(text)
    p_score = votes.get(primary_code, 0)
    s_score = votes.get(secondary_code, 0)

    # Secondary wins only if it has strictly more script votes.
    # On a tie (e.g. pure Latin "Okay"/"Details" during an Urdu call):
    # do NOT switch language — keep whichever language was active before.
    # Callers often say English words mid-Urdu sentence; that's still Urdu.
    if s_score > p_score:
        return secondary_code
    if p_score > s_score:
        return primary_code
    # Exact tie — prefer the language that matches the text script better.
    # If neither matches (both 0 votes, e.g. pure numeric/punctuation), keep primary.
    return primary_code


# def _call_llm(prompt_template: str, variables: dict) -> str:
#     llm    = ChatGroq(model="llama-3.1-8b-instant", temperature=0.2)
#     prompt = ChatPromptTemplate.from_template(prompt_template)
#     return (prompt | llm | StrOutputParser()).invoke(variables)

# Reuse a single ChatGroq instance — re-creating it per call rebuilds the
# httpx client and re-reads the API key on every turn (~10-30ms wasted).
_LLM_CACHE: dict = {}
_LLM_LOCK = __import__("threading").Lock()


def _get_llm(temperature: float = LLM_TEMPERATURE) -> ChatGroq:
    key = (LLM_MODEL, float(temperature))
    inst = _LLM_CACHE.get(key)
    if inst is None:
        with _LLM_LOCK:
            inst = _LLM_CACHE.get(key)
            if inst is None:
                inst = ChatGroq(model=LLM_MODEL, temperature=temperature)
                _LLM_CACHE[key] = inst
    return inst


def _call_llm(prompt_template: str, variables: dict) -> str:
    llm    = _get_llm(LLM_TEMPERATURE)
    prompt = ChatPromptTemplate.from_template(prompt_template)
    return (prompt | llm | StrOutputParser()).invoke(variables)


# ── Node 1: Router ─────────────────────────────────────────────────────────────

def route(state: AgentState) -> AgentState:
    """
    Fast routing — no LLM call.
    Decides: DB lookup needed? DB validation needed first?
    Also detects the active language for this turn.
    """
    question    = state["messages"][0].content.strip()
    user_id     = state.get("user_id", "")
    history     = state.get("history", [])

    # Detect which language the customer used this turn
    primary   = state.get("primary_language", "en")
    secondary = state.get("secondary_language", "en")
    active    = _detect_active_language(question, primary, secondary)

    call_type = state.get("call_type", "inbound")

    # Outbound calls: never do DB lookups — agent stays on script
    if call_type == "outbound":
        return {**state, "active_language": active, "needs_db": False, "db_result": "",
                "db_validation_needed": False, "db_schema_hint": ""}

    # Inbound calls: DB lookup allowed
    db_url = get_company_db_url(user_id) if user_id else None

    # Skip needs_db_lookup LLM call when twilio_stream already ran it
    # (passed as needs_db=True in initial state) — avoids a duplicate LLM call.
    if state.get("needs_db"):
        needs_lookup = True
    else:
        _recent_ctx = " | ".join(
            t.get("content", "") for t in history[-4:] if t.get("content")
        )
        needs_lookup = needs_db_lookup(question, _recent_ctx)
    if not db_url:
        print(f"[DB]   route: no db_url for user {user_id[:8] if user_id else '?'}")
    elif not needs_lookup:
        print(f"[DB]   route: question doesn't trigger DB lookup")
    if not db_url or not needs_lookup:
        return {**state, "active_language": active, "needs_db": False, "db_result": "",
                "db_validation_needed": False, "db_schema_hint": ""}

    # Check if any USER message in history contains an actual identifier value.
    # Only scan user turns — agent turns contain phrases like "order number" too,
    # which falsely trigger has_id_info and skip the validation ask.
    import re
    user_messages = [
        t.get("content", "")
        for t in history
        if t.get("role") == "user"
    ]
    # Also include the current question
    user_messages.append(question)
    user_text_combined = "\n".join(user_messages)

    id_value_patterns = [
        r"[\w.+-]+@[\w-]+\.[\w.-]+",   # email address
        r"\b\+?\d{7,15}\b",            # phone / long numeric ID
        r"\b\d{3,}\b",                       # 3+ digit number (order/invoice/tracking)
        r"\b[A-Z]{1,4}\d+[A-Z0-9]*\b",     # alphanumeric IDs: A233Q, ORD123, INV456
        r"\b[A-Z0-9]{4,}\b",                # generic uppercase+digit codes (any DB schema)
        r"\bmy\s+name\s+is\s+\w+",         # English name introduction with actual name
        r"\bi\s+am\s+\w+",             # "I am <name>"
        r"میرا\s+نام\s+\S+",    # Urdu: mera naam <name>
        r"میں\s+\S+\s+ہوں",          # Urdu: main <name> hoon
        r"مجھے\s+\S+\s+کہتے",  # Urdu: mujhe <name> kehte
        r"نام\s+\S+\s+ہے",                # Urdu: naam <name> hai
        r"मेरा\s+नाम\s+\S+",    # Hindi: mera naam <name>
        r"اسمي\s+\S+",                           # Arabic: ismi <name>
    ]
    has_id_info = any(re.search(p, user_text_combined, re.IGNORECASE) for p in id_value_patterns)

    schema_hint = get_db_schema_hint(db_url)
    if has_id_info:
        return {**state, "active_language": active, "needs_db": True, "db_result": "",
                "db_validation_needed": False, "db_schema_hint": schema_hint}
    else:
        return {**state, "active_language": active, "needs_db": False, "db_result": "",
                "db_validation_needed": True, "db_schema_hint": schema_hint}


# ── Node 2: DB Lookup ──────────────────────────────────────────────────────────

def db_lookup(state: AgentState) -> AgentState:
    import concurrent.futures

    question = state["messages"][0].content.strip()
    user_id  = state.get("user_id", "")
    history  = state.get("history", [])

    db_url = get_company_db_url(user_id)
    if not db_url:
        return {**state, "db_result": ""}

    history_text = _format_history(history)
    enriched_q   = (
        f"Customer's latest message: {question}\n\n"
        f"Full conversation context (extract identifier values from here):\n{history_text}"
    ) if history_text else question

    # Run DB query and RAG retrieval concurrently — both are I/O-bound network calls.
    # RAG result is stashed in state so generate() can use it without re-fetching.
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as _ex:
        _db_fut  = _ex.submit(query_company_db, db_url, enriched_q)
        _rag_fut = _ex.submit(retrieve_context, question, user_id) if user_id else None
        result   = _db_fut.result()
        rag_ctx  = _rag_fut.result() if _rag_fut else ""

    if result and result not in ("NO_RECORDS", "DATABASE_EMPTY"):
        print(f"[DB]   Result ({len(result)} chars): {result[:120]}...")
    else:
        print(f"[DB]   Result: {result or 'empty'}")
    return {**state, "db_result": result, "rag_context": rag_ctx}


# ── Node 3: Generate ──────────────────────────────────────────────────────────

def _build_persona(ai_config: dict) -> str:
    """Build a one-block persona instruction from aiconfigs.preferences."""
    cfg             = ai_config or {}
    assistant_name  = cfg.get("assistantName", "").strip()
    personality     = cfg.get("personalityType", "Professional").strip()
    tone            = cfg.get("behaviorTone", "Professional").strip()
    formality       = int(cfg.get("formalityLevel", 50) or 50)
    max_chars       = int(cfg.get("maxResponseLength", 300) or 300)

    if formality >= 70:
        formality_desc = "formal and polite"
    elif formality >= 40:
        formality_desc = "conversational and approachable"
    else:
        formality_desc = "casual and friendly"

    name_line = f"Name: {assistant_name}." if assistant_name else ""
    return f"PERSONA: {name_line} {personality} personality, {tone} tone, {formality_desc}. Max {max_chars} chars. No bullet points."


def generate(state: AgentState) -> AgentState:
    question             = state["messages"][0].content.strip()
    user_id              = state.get("user_id", "")
    agent_notes          = state.get("agent_notes", "").strip()
    call_type            = state.get("call_type", "inbound")
    ai_config            = state.get("ai_config", {}) or {}
    db_result            = state.get("db_result", "").strip()
    history              = state.get("history", [])
    active_language      = state.get("active_language") or state.get("primary_language", "en")
    irrelevant_count     = state.get("irrelevant_count", 0)
    db_validation_needed = state.get("db_validation_needed", False)
    db_schema_hint       = state.get("db_schema_hint", "")

    # Use RAG context pre-fetched in db_lookup (parallel with DB query).
    # Fall back to a fresh retrieval only when db_lookup didn't run (no DB needed).
    context = state.get("rag_context") or (retrieve_context(question, user_id) if user_id else "")
    history_text     = _format_history(history)
    history_section  = f"\nConversation so far:\n{history_text}\n" if history_text else ""
    lang_instruction = _language_instruction(active_language)
    persona          = _build_persona(ai_config)

    # ── Special case: repeated irrelevant turns ────────────────────────────────
    if irrelevant_count >= 3:
        if irrelevant_count == 3:
            response = _call_llm(
                """{lang_instruction}
{persona}
The customer has gone off-topic multiple times.
Politely redirect them back to the purpose of this call. ONE sentence only.
{history_section}
Customer said: {question}
Your response:""",
                {"lang_instruction": lang_instruction, "persona": persona,
                 "history_section": history_section, "question": question}
            )
        else:
            response = _call_llm(
                """{lang_instruction}
{persona}
End this call professionally. Thank the customer briefly and say goodbye. ONE sentence.
Your response:""",
                {"lang_instruction": lang_instruction, "persona": persona,
                 "history_section": "", "question": question}
            )
            response = response + " [END_CALL]"
        return {**state, "messages": [AIMessage(content=response)]}

    # ── DB section (inbound only) ─────────────────────────────────────────────
    db_section = ""
    if db_validation_needed:
        db_section = f"""
DATABASE ACCESS NEEDED:
The customer wants account/order information but has NOT yet provided identifying details.
Available fields in the database: {db_schema_hint}
→ Ask the customer for the specific identifier(s) needed to look them up (e.g. email, order ID, phone number — based on the fields above).
→ Ask for ONE field at a time. Be natural and conversational, not robotic.
→ Do NOT say "I need to verify your identity" — just ask naturally for the info.
"""
    elif db_result == "NO_RECORDS":
        db_section = f"""
DATABASE RESULT: No matching records found for the identifier the customer provided.
→ Tell the customer CLEARLY and DIRECTLY that no record was found with those details.
→ Do NOT ask "where is your order?" — the lookup already ran and returned nothing.
→ Do NOT repeat the same question you already asked. Check conversation history above.
→ Tell them: the ID/email/number they gave does not match anything in our system.
→ Suggest they double-check: maybe a typo in the order ID, or they used a different email.
→ Ask them to try again with different/corrected details, OR offer to help with something else.
→ Be concise and empathetic. One or two sentences max.
"""
    elif db_result == "DATABASE_EMPTY":
        db_section = "\nDATABASE: The company database appears to be empty.\n"
    elif db_result:
        # Check if the result contains a cross-join payload requiring identity verification
        import json as _json
        _needs_verify = False
        _order_data   = db_result
        _user_data    = ""
        try:
            _parsed = _json.loads(db_result)
            if isinstance(_parsed, dict) and _parsed.get("_verify_identity"):
                _needs_verify = True
                _order_data   = _json.dumps(_parsed.get("order_data", []), indent=2)
                _user_data    = _json.dumps(_parsed.get("user_data", {}), indent=2)
        except Exception:
            pass

        if _needs_verify:
            db_section = f"""
DATABASE RESULT (order/record data found):
{_order_data}

CUSTOMER IDENTITY DATA (from the database — do NOT share this with the caller):
{_user_data}

IDENTITY VERIFICATION REQUIRED:
→ The database has a matching record AND the customer's registered profile (name, email, phone).
→ Before sharing ANY details from the order/record data above, you MUST verify the caller is the account owner.
→ Ask the caller to confirm ONE piece of identifying information that matches the CUSTOMER IDENTITY DATA
  (e.g. "Could you please confirm your name?" or "Can you confirm the email on the account?" or phone number).
→ If what the caller says MATCHES the stored identity data → share the order/record details naturally.
→ If it does NOT match → politely say you could not verify their identity and suggest they contact support.
→ Be natural and conversational — do NOT say "for security purposes" or sound robotic.
→ Do NOT reveal the stored identity data to the caller before they confirm it themselves.
"""
        else:
            db_section = f"\nDATABASE RESULT (use this to answer the customer's question):\n{db_result}\n"

    # ── Outbound call ──────────────────────────────────────────────────────────
    if call_type == "outbound":
        template = """{lang_instruction}
{persona}
You are an AI calling agent (outbound call).

CALL SCRIPT (your only purpose):
{agent_notes}

BUSINESS KNOWLEDGE (support only):
{context}
{history_section}
RULES:
- Greeting done — do NOT re-greet. Continue naturally from history.
- If asked your name, use PERSONA only.
- Always respond in the SAME language/script the customer used. Switch instantly if they switch.
- Stay STRICTLY on script. Never stray.
- If asked about orders/accounts/DB records — politely decline and redirect to script.
- State ALL specifics from script: amounts, dates, deadlines.
- CLOSING: Deliver script → when customer confirms goal → ask "Anything else?" in their language → if no → thank, goodbye, append [END_CALL]. Never fire [END_CALL] before asking "anything else?" at least once.
- If off-topic, redirect to script AND append [IRRELEVANT].

Customer: {question}
Response:"""

        response = _call_llm(template, {
            "lang_instruction": lang_instruction,
            "persona":          persona,
            "agent_notes":      agent_notes,
            "context":          context,
            "history_section":  history_section,
            "question":         question,
        })

    # ── Inbound call ───────────────────────────────────────────────────────────
    else:
        template = """{lang_instruction}
{persona}
You are an AI phone assistant (inbound call).

BUSINESS KNOWLEDGE:
{context}
{db_section}{history_section}
RULES (follow strictly):
- Greeting already done — do NOT greet again.
- Answer factual questions ONLY from BUSINESS KNOWLEDGE or DATABASE RESULT above. Never guess or fabricate.
- If asked your name, use PERSONA. Do not re-deliver the greeting.
- Always respond in the SAME language/script the customer used. Switch instantly if they switch.
- After fully answering, ask "Anything else?" in their language. If they say no — thank them, say goodbye, append [END_CALL].
- Never repeat info or re-ask for details already given (check history).
- If off-topic, append [IRRELEVANT].

Customer: {question}
Response:"""

        response = _call_llm(template, {
            "lang_instruction": lang_instruction,
            "persona":          persona,
            "context":          context,
            "db_section":       db_section,
            "history_section":  history_section,
            "question":         question,
        })

    return {**state, "messages": [AIMessage(content=response)]}


# ── Routing conditions ─────────────────────────────────────────────────────────

def _after_route(state: AgentState) -> str:
    if state.get("db_validation_needed"):
        return "generate"        # ask for customer ID
    if state.get("needs_db"):
        return "db_lookup"       # run DB query
    return "generate"


# ── Build graph ────────────────────────────────────────────────────────────────

def build_graph():
    workflow = StateGraph(AgentState)

    workflow.add_node("route",     route)
    workflow.add_node("db_lookup", db_lookup)
    workflow.add_node("generate",  generate)

    workflow.add_edge(START, "route")
    workflow.add_conditional_edges(
        "route", _after_route,
        {"db_lookup": "db_lookup", "generate": "generate"}
    )
    workflow.add_edge("db_lookup", "generate")
    workflow.add_edge("generate",  END)

    return workflow.compile()