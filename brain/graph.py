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


# ── State ──────────────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    messages:             Annotated[Sequence[BaseMessage], add_messages]
    user_id:              str
    agent_notes:          str
    db_result:            str
    needs_db:             bool
    history:              list   # {"role": "user"|"assistant", "content": "..."}
    preferred_language:   str    # from users.preferredLanguage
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


def _language_instruction(lang: str) -> str:
    """
    Force LLM to respond in correct language AND native script,
    while keeping the tone casual and conversational.
    """
    lang = (lang or "en").strip().lower()

    # Tuple = (language the LLM should think/speak in, script it must write in)
    # Urdu→Devanagari is intentional: Kokoro has no Urdu voice, so we ask the
    # LLM for Urdu vocabulary/grammar but Devanagari script, and the Hindi
    # voice pronounces it naturally for Urdu/Hindi speakers.
    mapping = {
        "en": ("English", "Latin"), "english": ("English", "Latin"),
        "fr": ("French", "Latin"), "french": ("French", "Latin"),
        "fr-fr": ("French", "Latin"),
        "ar": ("Arabic", "Arabic script"), "arabic": ("Arabic", "Arabic script"),
        "ur": ("Urdu", "Devanagari script"), "urdu": ("Urdu", "Devanagari script"),
        "hi": ("Hindi", "Devanagari script"), "hindi": ("Hindi", "Devanagari script"),
        "es": ("Spanish", "Latin"), "spanish": ("Spanish", "Latin"),
        "de": ("German", "Latin"),  "german": ("German", "Latin"),
        "zh": ("Mandarin Chinese", "Chinese characters"),
        "ja": ("Japanese", "Japanese script"),
        "pt": ("Portuguese", "Latin"), "pt-br": ("Portuguese", "Latin"),
    }

    lang_name, script = mapping.get(lang, ("English", "Latin"))

    if lang_name == "English":
        # English needs no script enforcement, but still gets casual-style rule
        return _NATURAL_STYLE

    return f"""
⚠️ LANGUAGE RULE:
You MUST respond in {lang_name}, written in {script}.
Regardless of what language the customer speaks.

❌ Do NOT use romanized text or English letters.
✅ Always write in {script}.

{_NATURAL_STYLE}
"""


# def _call_llm(prompt_template: str, variables: dict) -> str:
#     llm    = ChatGroq(model="llama-3.1-8b-instant", temperature=0.2)
#     prompt = ChatPromptTemplate.from_template(prompt_template)
#     return (prompt | llm | StrOutputParser()).invoke(variables)

def _call_llm(prompt_template: str, variables: dict) -> str:
    
    llm = ChatGroq( 
        model=LLM_MODEL,
        temperature=LLM_TEMPERATURE
    )

    prompt = ChatPromptTemplate.from_template(prompt_template)
    return (prompt | llm | StrOutputParser()).invoke(variables)


# ── Node 1: Router ─────────────────────────────────────────────────────────────

def route(state: AgentState) -> AgentState:
    """
    Fast routing — no LLM call.
    Decides: DB lookup needed? DB validation needed first?
    """
    question    = state["messages"][0].content.strip()
    user_id     = state.get("user_id", "")
    agent_notes = state.get("agent_notes", "")
    history     = state.get("history", [])

    db_url = get_company_db_url(user_id) if user_id else None

    if not db_url or not needs_db_lookup(question, agent_notes):
        return {**state, "needs_db": False, "db_result": "",
                "db_validation_needed": False, "db_schema_hint": ""}

    # Check if we already have customer identification from history.
    # Word-boundary regex avoids false positives like "phone" matching "iPhone".
    history_text = _format_history(history).lower()
    import re
    id_patterns = [
        r"\border\s*(id|number|#|no\.?)\b",         # "order id 123", "order number"
        r"\border\s+\d{2,}\b",                      # "order 12345"
        r"\bmy\s+name\s+is\b",                       # name introduction
        r"[\w.+-]+@[\w-]+\.[\w.-]+",                 # email
        r"\b\+?\d{7,15}\b",                          # 7-15 digit phone/account number
        r"\baccount\s*(id|number|#|no\.?)\b",       # "account id"
        r"\binvoice\s*(id|number|#|no\.?)\b",       # "invoice number"
        r"\bcustomer\s*(id|number|#|no\.?)\b",      # "customer id"
        r"\btracking\s*(id|number|#|no\.?)\b",      # "tracking number"
    ]
    has_id_info = any(re.search(p, history_text) for p in id_patterns)

    if has_id_info:
        # Already identified — go straight to DB lookup
        schema_hint = get_db_schema_hint(db_url)
        return {**state, "needs_db": True, "db_result": "",
                "db_validation_needed": False, "db_schema_hint": schema_hint}
    else:
        # Need to validate customer identity first
        schema_hint = get_db_schema_hint(db_url)
        return {**state, "needs_db": False, "db_result": "",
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

def generate(state: AgentState) -> AgentState:
    question              = state["messages"][0].content.strip()
    user_id               = state.get("user_id", "")
    agent_notes           = state.get("agent_notes", "").strip()
    db_result             = state.get("db_result", "").strip()
    history               = state.get("history", [])
    preferred_language    = state.get("preferred_language", "en")
    irrelevant_count      = state.get("irrelevant_count", 0)
    db_validation_needed  = state.get("db_validation_needed", False)
    db_schema_hint        = state.get("db_schema_hint", "")

    context          = retrieve_context(question, user_id) if user_id else ""
    history_text     = _format_history(history)
    history_section  = f"\nConversation so far:\n{history_text}\n" if history_text else ""
    lang_instruction = _language_instruction(preferred_language)


    # Add at the top of generate(), after extracting variables:

    # ── Detect if customer's response is irrelevant ────────────────────────
    # Quick LLM check — only adds ~100ms (same model, tiny prompt)
    is_off_topic = False
    if agent_notes:   # only for outbound — inbound is more open-ended
        relevance_check = _call_llm(
            """Is this customer response relevant to the call's purpose?

    Call purpose: {agent_notes}
    Customer said: {question}

    Reply with ONLY one word: RELEVANT or IRRELEVANT""",
            {"agent_notes": agent_notes[:200], "question": question}
        )
        is_off_topic = "IRRELEVANT" in relevance_check.upper()

    # ── Special case: need to ask for customer ID before DB lookup ─────────────
    if db_validation_needed:
        # Determine best identifying question from schema hint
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
You are a helpful phone assistant.
The customer is asking about their record in our database.
Before you can look it up, you need to verify their identity.

Ask them naturally: {id_question}
Keep it to ONE sentence. Be polite and helpful.
{history_section}
Customer said: {question}
Your response:""",
            {
                "lang_instruction": lang_instruction,
                "id_question":      id_question,
                "history_section":  history_section,
                "question":         question,
            }
        )
        return {**state, "messages": [AIMessage(content=response)]}

    # ── Special case: irrelevant content warning / call ending ─────────────────
    if irrelevant_count >= 3:
        if irrelevant_count == 3:
            response = _call_llm(
                """{lang_instruction}
You are a professional phone agent.
The customer has gone off-topic multiple times.
Politely warn them that you can only discuss topics related to this call's purpose.
ONE sentence only. Do not be rude.{history_section}
Customer said: {question}
Your response:""",
                {"lang_instruction": lang_instruction,
                 "history_section": history_section, "question": question}
            )
        else:
            # 4th+ consecutive irrelevant — end call
            response = _call_llm(
                """{lang_instruction}
You are ending this phone call professionally.
Thank the customer briefly and say goodbye.
ONE sentence only.
Your response:""",
                {"lang_instruction": lang_instruction,
                 "history_section": "", "question": question}
            )
            # Signal call should end by appending a special marker
            response = response + " [END_CALL]"

        return {**state, "messages": [AIMessage(content=response)]}

    # ── DB result handling ─────────────────────────────────────────────────────
    db_section = ""
    if db_result == "NO_RECORDS":
        db_section = "\nDATABASE: No records found matching this query.\n"
    elif db_result == "DATABASE_EMPTY":
        db_section = "\nDATABASE: The company database appears to be empty.\n"
    elif db_result:
        db_section = f"\nDATABASE RESULT:\n{db_result}\n"

    # ── Outbound call ──────────────────────────────────────────────────────────
    if agent_notes:
        template = """{lang_instruction}
You are a professional AI calling agent on an outbound call.
STRICT RULE:
Your entire response MUST be written in the required script.
If you use romanized text, the response is invalid.

YOUR CALL SCRIPT:
{agent_notes}

BUSINESS KNOWLEDGE:
{context}
{db_section}{history_section}
RULES:
1. Your PRIMARY purpose is the call script — always come back to it.
2. State ALL specific details: amounts, dates, deadlines, offers explicitly.
3. If the customer asks about something in the database and you have the result, answer it.
4. If you cannot answer something — say clearly: "I'm sorry, I don't have that information available right now."
   Never make up information.
5. If the call's main purpose has been achieved (customer acknowledged/agreed), 
   thank them and end naturally with [END_CALL].
6. Keep responses conversational. Max 2-3 sentences. No bullet points.
{lang_instruction}
Customer said: {question}
Your response:"""

    # ── Inbound call ───────────────────────────────────────────────────────────
    else:
        template = """{lang_instruction}
You are a friendly AI phone assistant for this company.
Your entire response MUST be written in the required script.
Romanized text is NOT allowed.

BUSINESS KNOWLEDGE:
{context}
{db_section}{history_section}
RULES:
1. Answer ONLY from business knowledge or database results.
2. If the answer is not in context or database: say exactly — 
   "I'm sorry, I don't have that information. You may want to contact our support team."
   Never guess or make up answers.
3. If the customer's query is fully resolved and they have no more questions,
   thank them and say goodbye with [END_CALL].
4. Use conversation history to avoid repeating yourself.
5. Max 2 sentences. No bullet points. Natural speech.
{lang_instruction}
Customer: {question}
Response:"""

    response = _call_llm(template, {
        "lang_instruction": lang_instruction,
        "agent_notes":      agent_notes,
        "context":          context,
        "db_section":       db_section,
        "history_section":  history_section,
        "question":         question,
    })


    # Append [IRRELEVANT] marker if detected, so twilio_stream.py can track it
    if is_off_topic:
        response = response + " [IRRELEVANT]"

    # return {**state, "messages": [AIMessage(content=response)]}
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