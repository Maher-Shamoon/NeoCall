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
from .localization import _normalize as _norm_lang, LANG_NAMES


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


# ── Helpers ────────────────────────────────────────────────────────────────────

def _format_history(history: list) -> str:
    if not history:
        return ""
    lines = []
    for turn in history[-10:]:
        role = "Customer" if turn.get("role") == "user" else "Agent"
        lines.append(f"{role}: {turn.get('content', '')}")
    return "\n".join(lines)


_NATURAL_STYLE = """
CONVERSATION STYLE (applies to every language):
✅ Speak the way locals naturally speak in everyday phone conversations.
✅ Use casual, colloquial, friendly vocabulary — like a real person, not a textbook.
✅ Short, simple sentences. Contractions are fine.
❌ Do NOT use formal, literary, traditional, or news-anchor style language.
❌ Do NOT use heavy Sanskrit/Persian/Arabic loanwords unless people actually say them in everyday speech.
"""


_SCRIPT_MAP: dict[str, tuple[str, str]] = {
    "en": ("English",          "Latin"),
    "ur": ("Urdu",             "Nastaliq/Urdu script"),
    "hi": ("Hindi",            "Devanagari script"),
    "ar": ("Arabic",           "Arabic script"),
    "fr": ("French",           "Latin"),
    "es": ("Spanish",          "Latin"),
    "de": ("German",           "Latin"),
    "zh": ("Mandarin Chinese", "Chinese characters"),
    "ja": ("Japanese",         "Japanese script"),
    "pt": ("Portuguese",       "Latin"),
    "it": ("Italian",          "Latin"),
}


def _language_instruction(lang: str) -> str:
    code = _norm_lang(lang)
    lang_name, script = _SCRIPT_MAP.get(code, ("English", "Latin"))

    if lang_name == "English":
        return _NATURAL_STYLE

    return f"""
⚠️ LANGUAGE RULE:
You MUST respond in {lang_name}, written in {script}.
❌ Do NOT use romanized text or English letters.
✅ Always write in {script}.

{_NATURAL_STYLE}
"""


def _detect_active_language(text: str, primary: str, secondary: str) -> str:
    """
    Detect which of primary/secondary language dominates the customer's message.
    Uses character-script heuristics — no network call, ~0ms.
    Falls back to primary if detection is ambiguous.
    """
    import unicodedata

    primary_code   = _norm_lang(primary)
    secondary_code = _norm_lang(secondary)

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

    # Secondary wins only if it has strictly more script votes
    if s_score > p_score:
        return secondary_code
    return primary_code


# def _call_llm(prompt_template: str, variables: dict) -> str:
#     llm    = ChatGroq(model="llama-3.1-8b-instant", temperature=0.2)
#     prompt = ChatPromptTemplate.from_template(prompt_template)
#     return (prompt | llm | StrOutputParser()).invoke(variables)

# Reuse a single ChatGroq instance — re-creating it per call rebuilds the
# httpx client and re-reads the API key on every turn (~10-30ms wasted).
_LLM_CACHE: dict = {}


def _get_llm(temperature: float = LLM_TEMPERATURE) -> ChatGroq:
    key = (LLM_MODEL, float(temperature))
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
    agent_notes = state.get("agent_notes", "")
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

    if not db_url or not needs_db_lookup(question, agent_notes):
        return {**state, "active_language": active, "needs_db": False, "db_result": "",
                "db_validation_needed": False, "db_schema_hint": ""}

    # Check if we already have customer identification from history.
    history_text = _format_history(history).lower()
    import re
    id_patterns = [
        r"\border\s*(id|number|#|no\.?)\b",
        r"\border\s+\d{2,}\b",
        r"\bmy\s+name\s+is\b",
        r"[\w.+-]+@[\w-]+\.[\w.-]+",
        r"\b\+?\d{7,15}\b",
        r"\baccount\s*(id|number|#|no\.?)\b",
        r"\binvoice\s*(id|number|#|no\.?)\b",
        r"\bcustomer\s*(id|number|#|no\.?)\b",
        r"\btracking\s*(id|number|#|no\.?)\b",
    ]
    has_id_info = any(re.search(p, history_text) for p in id_patterns)

    schema_hint = get_db_schema_hint(db_url)
    if has_id_info:
        return {**state, "active_language": active, "needs_db": True, "db_result": "",
                "db_validation_needed": False, "db_schema_hint": schema_hint}
    else:
        return {**state, "active_language": active, "needs_db": False, "db_result": "",
                "db_validation_needed": True, "db_schema_hint": schema_hint}


# ── Node 2: DB Lookup ──────────────────────────────────────────────────────────

def db_lookup(state: AgentState) -> AgentState:
    question = state["messages"][0].content.strip()
    user_id  = state.get("user_id", "")
    history  = state.get("history", [])

    db_url = get_company_db_url(user_id)
    if not db_url:
        return {**state, "db_result": ""}

    # Enrich query with any customer ID info from history
    history_text = _format_history(history)
    enriched_q   = f"{question}\n\nContext from conversation: {history_text}" \
                   if history_text else question

    result = query_company_db(db_url, enriched_q)
    print(f"🗄️  DB result: {result[:120] if result else 'empty'}")
    return {**state, "db_result": result}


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

    name_line = f"Your name is {assistant_name}. If asked who you are, say your name." if assistant_name else ""

    return f"""PERSONA:
{name_line}
Personality: {personality}. Tone: {tone}. Style: {formality_desc}.
Keep every response under {max_chars} characters. No bullet points. Natural speech only."""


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

    context          = retrieve_context(question, user_id) if user_id else ""
    history_text     = _format_history(history)
    history_section  = f"\nConversation so far:\n{history_text}\n" if history_text else ""
    lang_instruction = _language_instruction(active_language)
    persona          = _build_persona(ai_config)

    # ── Special case: inbound DB validation — ask for customer ID ──────────────
    if db_validation_needed:
        schema_lower = db_schema_hint.lower()
        if "order_id" in schema_lower or "order id" in schema_lower:
            id_question = "Could you please share your order ID or order number?"
        elif "email" in schema_lower:
            id_question = "Could you please share your email address or name so I can look that up?"
        elif "phone" in schema_lower or "mobile" in schema_lower:
            id_question = "Could you please share your phone number or name for verification?"
        else:
            id_question = "Could you please share your name or account details so I can look that up?"

        response = _call_llm(
            """{lang_instruction}
{persona}
The customer is asking about their record in the database. Ask them to verify their identity first.
Ask naturally: {id_question}
ONE sentence. Be polite.
{history_section}
Customer said: {question}
Your response:""",
            {
                "lang_instruction": lang_instruction,
                "persona":          persona,
                "id_question":      id_question,
                "history_section":  history_section,
                "question":         question,
            }
        )
        return {**state, "messages": [AIMessage(content=response)]}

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

    # ── DB result section (inbound only — outbound never reaches here with db) ──
    db_section = ""
    if db_result == "NO_RECORDS":
        db_section = "\nDATABASE: No records found matching this query.\n"
    elif db_result == "DATABASE_EMPTY":
        db_section = "\nDATABASE: The company database appears to be empty.\n"
    elif db_result:
        db_section = f"\nDATABASE RESULT:\n{db_result}\n"

    # ── Outbound call ──────────────────────────────────────────────────────────
    if call_type == "outbound":
        template = """{lang_instruction}
{persona}
You are an AI calling agent on an OUTBOUND call.

YOUR CALL SCRIPT (this is your only purpose on this call):
{agent_notes}

BUSINESS KNOWLEDGE (use only to support the script):
{context}
{history_section}
RULES:
1. You have ALREADY greeted the customer (see conversation history above). Do NOT greet again or re-introduce yourself. Continue the conversation naturally from where it left off.
2. If the customer asks who you are or your name, answer with your name from the PERSONA block above. Do not re-deliver the full opening greeting.
3. Stay STRICTLY on the call script. Never stray from it.
4. If the customer asks about orders, accounts, database records, or any personal data — politely decline and say you're not able to access account details on this call, then redirect to the script topic.
5. State ALL specifics from the script: amounts, dates, deadlines, offers explicitly.
6. If you cannot answer something from the script or knowledge — say "I don't have that detail right now." Never make up information.
7. If the call's main purpose is achieved, thank them warmly and end with [END_CALL].
8. If the customer is OFF-TOPIC, steer back to script AND append [IRRELEVANT] at the very end of your response.

Customer said: {question}
Your response:"""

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
You are an AI phone assistant for this company handling an INBOUND call.

BUSINESS KNOWLEDGE:
{context}
{db_section}{history_section}
RULES:
1. You have ALREADY greeted the customer (see conversation history). Do NOT greet again.
2. If the customer asks who you are or your name, answer with your name from the PERSONA block. Do not re-deliver the greeting.
3. Answer from business knowledge or database results only.
4. If the answer is not available: say "I'm sorry, I don't have that information. Please contact our support team." Never guess.
5. If the customer's query is fully resolved and they have no more questions, thank them and say goodbye with [END_CALL].
6. Use conversation history to avoid repeating yourself or re-asking for info already given.
7. If the customer is OFF-TOPIC, note it AND append [IRRELEVANT] at the very end.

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