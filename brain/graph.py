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

    # Build conversation context for needs_db_lookup so it understands
    # short replies like "A233Q" that only make sense after the agent asked for an ID.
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
        r"\b\d{3,}\b",                  # 3+ digit number (order/invoice/tracking)
        r"\bmy\s+name\s+is\s+\w+",    # English name introduction with actual name
        r"\bi\s+am\s+\w+",             # "I am <name>"
        r"میرا\s+نام\s+\S+",    # Urdu: mera naam <name>
        r"میں\s+\S+\s+ہوں",          # Urdu: main <name> hoon
        r"مجھے\s+\S+\s+کہتے",  # Urdu: mujhe <name> kehte
        r"نام\s+\S+\s+ہے",                # Urdu: naam <name> hai
        r"मेरा\s+नाम\s+\S+",    # Hindi: mera naam <name>
        r"اسمي\s+\S+",                           # Arabic: ismi <name>
    ]
    has_id_info = any(re.search(p, user_text_combined, re.IGNORECASE) for p in id_value_patterns)
    history_text = _format_history(history)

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
    if result and result not in ("NO_RECORDS", "DATABASE_EMPTY"):
        print(f"[DB]   Result ({len(result)} chars): {result[:120]}...")
    else:
        print(f"[DB]   Result: {result or 'empty'}")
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
DATABASE RESULT: No matching records found.
→ Tell the customer clearly that you could not find any record matching the details they provided.
→ Apologize briefly and suggest they double-check the information (e.g. spelling of email, order number).
→ Ask if they want to try again with different details, or if there is anything else you can help with.
→ Do NOT make up information or pretend the record exists.
"""
    elif db_result == "DATABASE_EMPTY":
        db_section = "\nDATABASE: The company database appears to be empty.\n"
    elif db_result:
        db_section = f"\nDATABASE RESULT (use this to answer the customer's question):\n{db_result}\n"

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
3. LANGUAGE: Always respond in the SAME language and script the customer used in their latest message. If they switch language, switch with them immediately.
4. Stay STRICTLY on the call script. Never stray from it.
5. If the customer asks about orders, accounts, database records, or any personal data — politely decline and say you're not able to access account details on this call, then redirect to the script topic.
6. State ALL specifics from the script: amounts, dates, deadlines, offers explicitly.
7. If you cannot answer something from the script or knowledge — say so briefly in the customer's language. Never make up information.
8. CALL CLOSING FLOW — follow this order strictly:
   a. Deliver the script message clearly.
   b. When the customer acknowledges, agrees, confirms, or expresses any clear intention toward the call's goal (regardless of the exact words or language they use), treat that as the objective being confirmed.
   c. Once confirmed, ask: "Is there anything else you'd like to know?" (in the customer's language).
   d. If the customer says no / nothing more / gives a short dismissal — thank them warmly, say a natural goodbye, then append [END_CALL] at the very end.
   e. If the customer asks something else — answer it, then return to step (c).
   f. Do NOT fire [END_CALL] before asking "anything else?" at least once after the objective is confirmed.
   g. When firing [END_CALL], always include a warm goodbye sentence BEFORE the [END_CALL] marker — never end silently.
9. If the customer is OFF-TOPIC, steer back to script AND append [IRRELEVANT] at the very end of your response.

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
2. BUSINESS KNOWLEDGE is your PRIMARY source of truth. Before answering ANY factual question about the company (name, products, services, hours, policies, prices, contact info), you MUST check the BUSINESS KNOWLEDGE section above. If the answer is there, use it exactly. Never substitute your own knowledge or persona defaults.
3. If the customer asks who you are or your name, answer with your name from the PERSONA block. Do not re-deliver the greeting.
4. LANGUAGE: Always respond in the SAME language and script the customer used in their latest message. If the customer switches language mid-call, switch with them immediately and stay in their new language for all remaining turns. Never refuse a language switch request.
5. If the answer is not in BUSINESS KNOWLEDGE or DATABASE RESULT: say so briefly in the customer's language. Never guess or fabricate information.
6. CALL CLOSING FLOW — follow this order strictly:
   a. After answering the customer's question fully, ask if they need anything else — in the customer's language.
   b. If the customer says no / nothing more / gives a short dismissal — thank them warmly, say a natural goodbye in their language, then append [END_CALL] at the very end.
   c. If the customer has another question — answer it, then return to step (a).
   d. When firing [END_CALL], always include a warm goodbye sentence BEFORE the [END_CALL] marker — never end silently.
7. Use conversation history to avoid repeating yourself or re-asking for info already given.
8. If the customer is OFF-TOPIC, note it AND append [IRRELEVANT] at the very end.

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