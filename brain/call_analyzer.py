# brain/call_analyzer.py
"""
Post-call LLM analysis — runs after call ends.
Determines caller_intent and resolution_rate from transcript.
Runs in a background thread so it never blocks the next call.
"""

import os
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from brain.config import LLM_MODEL, LLM_TEMPERATURE
import json
import re


def analyze_call(turns: list[dict]) -> dict:
    """
    Input:  list of turn dicts [{"role": "user"|"assistant", "text": "..."}]
    Output: {"caller_intent": str, "resolution_rate": int}

    Runs synchronously — call via asyncio.to_thread() from async code.
    """
    if not turns:
        return {"caller_intent": "general", "resolution_rate": 0}

    # Build readable transcript
    transcript = "\n".join(
        f"{'Customer' if t['role'] == 'user' else 'Agent'}: {t['text']}"
        for t in turns
        if t.get("text", "").strip()
    )

    if not transcript.strip():
        return {"caller_intent": "general", "resolution_rate": 0}

    prompt = ChatPromptTemplate.from_template("""
You are a call center analytics system. Analyze this phone call transcript and respond ONLY with a valid JSON object.

Transcript:
{transcript}

Analyze and return JSON with exactly these two fields:

1. "caller_intent": The PRIMARY reason for this call. Choose ONE from:
   - "billing"   → payment, invoice, charges, refund, pricing questions
   - "technical" → technical issues, bugs, errors, how-to questions  
   - "support"   → general help, complaints, account issues
   - "sales"     → buying, upgrading, pricing for purchase, new features
   - "general"   → greetings only, unclear intent, small talk

   If multiple intents exist, pick the one with the MOST conversation content.

2. "resolution_rate": Integer from 0 to 100 scoring how well the call was resolved.
   Score based on:
   - Agent had relevant information for the query (+30 points)
   - Agent gave a complete accurate answer (+30 points)  
   - Customer seemed satisfied / no repeated questions (+20 points)
   - Call ended naturally without frustration (+20 points)
   Deduct points if agent said "I don't have that info" repeatedly.

Respond with ONLY the JSON object, no explanation, no markdown:
{{"caller_intent": "...", "resolution_rate": 0}}
""")

    llm = ChatGroq(
        model=LLM_MODEL,
        temperature=0
    )

    try:
        raw = (prompt | llm | StrOutputParser()).invoke({
            "transcript": transcript
        })

        # Clean and parse JSON
        raw   = raw.strip()
        match = re.search(r'\{.*\}', raw, re.DOTALL)
        if not match:
            raise ValueError("No JSON found in response")

        result = json.loads(match.group())

        # Validate
        valid_intents = {"billing", "technical", "support", "sales", "general"}
        intent = result.get("caller_intent", "general").lower()
        if intent not in valid_intents:
            intent = "general"

        rate = int(result.get("resolution_rate", 0))
        rate = max(0, min(100, rate))   # clamp to 0-100

        return {"caller_intent": intent, "resolution_rate": rate}

    except Exception as e:
        print(f"⚠️  Call analysis failed: {e}")
        return {"caller_intent": "general", "resolution_rate": 0}