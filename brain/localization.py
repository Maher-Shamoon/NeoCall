# brain/localization.py
"""
Centralized translations for hardcoded operator phrases.
Language keys match BCP-47 base codes (en, ur, hi, fr, es, pt, it, ar, de, zh, ja).
Falls back to English for any unrecognised language.
"""

from typing import List

HOLD_MESSAGES: dict[str, List[str]] = {
    "en": [
        "Sure, let me check that for you — just a moment.",
        "Of course, please hold on while I look that up.",
        "Let me pull that up for you right now.",
        "One moment while I check our records for you.",
    ],
    "ur": [
        "جی ضرور، ایک لمحے کے لیے رکیں، میں ابھی چیک کرتا ہوں۔",
        "بالکل، ایک سیکنڈ، میں دیکھ کر بتاتا ہوں۔",
        "ضرور، ہولڈ کریں، میں ابھی پتہ لگاتا ہوں۔",
        "ایک سیکنڈ، میں ریکارڈ چیک کر رہا ہوں۔",
    ],
    "hi": [
        "जी हाँ, ज़रा रुकिए, मैं अभी चेक करता हूँ।",
        "बिल्कुल, एक पल, मैं देख कर बताता हूँ।",
        "ज़रूर, होल्ड कीजिए, मैं अभी पता लगाता हूँ।",
        "एक सेकंड, मैं रिकॉर्ड चेक कर रहा हूँ।",
    ],
    "ar": [
        "بالتأكيد، انتظر لحظة بينما أتحقق من ذلك.",
        "لحظة من فضلك، سأبحث عن ذلك الآن.",
        "دعني أتحقق من ذلك فوراً.",
        "لحظة واحدة بينما أراجع سجلاتنا.",
    ],
    "fr": [
        "Bien sûr, laissez-moi vérifier — un instant.",
        "Pas de souci, ne quittez pas, je regarde tout de suite.",
        "Je vous regarde ça maintenant.",
        "Un moment, je vérifie nos dossiers.",
    ],
    "es": [
        "Claro, déjame revisar eso — un momento.",
        "Por supuesto, no cuelgue, lo busco ahora mismo.",
        "Permítame consultarlo en este instante.",
        "Un momento, estoy revisando los datos.",
    ],
    "pt": [
        "Claro, deixe-me verificar — só um momento.",
        "Sem problema, aguarde um instante enquanto consulto.",
        "Vou checar isso agora mesmo.",
        "Um momento, estou conferindo nossos registros.",
    ],
    "it": [
        "Certo, faccio un controllo — un momento.",
        "Resti in linea, sto verificando subito.",
        "Glielo cerco subito.",
        "Un attimo, controllo nei nostri archivi.",
    ],
    "de": [
        "Natürlich, einen Moment bitte, ich schaue das nach.",
        "Kein Problem, einen Augenblick.",
        "Ich prüfe das kurz für Sie.",
    ],
}

GREETINGS: dict[str, str] = {
    "en": "Hello {name}, I'm calling on behalf of {company}. How are you doing today?",
    "ur": "السلام علیکم {name}، میں {company} کی طرف سے کال کر رہا ہوں۔ آپ کیسے ہیں آج؟",
    "hi": "नमस्ते {name}, मैं {company} की तरफ़ से कॉल कर रहा हूँ। आप कैसे हैं?",
    "ar": "السلام عليكم {name}، أتصل بك من {company}. كيف حالك اليوم؟",
    "fr": "Bonjour {name}, je vous appelle de la part de {company}. Comment allez-vous aujourd'hui ?",
    "es": "Hola {name}, le llamo de parte de {company}. ¿Cómo está hoy?",
    "pt": "Olá {name}, estou ligando da parte de {company}. Como vai hoje?",
    "it": "Salve {name}, la chiamo da parte di {company}. Come sta oggi?",
    "de": "Hallo {name}, ich rufe im Namen von {company} an. Wie geht es Ihnen heute?",
}

INBOUND_GREETINGS: dict[str, str] = {
    "en": "Hello, thank you for calling {company}. How can I help you today?",
    "ur": "السلام علیکم! {company} میں آپ کا خیر مقدم ہے۔ میں آپ کی کیسے مدد کر سکتا ہوں؟",
    "hi": "नमस्ते! {company} में आपका स्वागत है। मैं आपकी कैसे मदद कर सकता हूँ?",
    "ar": "السلام عليكم، شكراً لاتصالك بـ{company}. كيف يمكنني مساعدتك اليوم؟",
    "fr": "Bonjour, merci d'avoir appelé {company}. Comment puis-je vous aider ?",
    "es": "Hola, gracias por llamar a {company}. ¿En qué le puedo ayudar?",
    "pt": "Olá, obrigado por ligar para {company}. Como posso ajudar?",
    "it": "Salve, grazie per aver chiamato {company}. Come posso aiutarla?",
    "de": "Hallo, vielen Dank für Ihren Anruf bei {company}. Wie kann ich Ihnen helfen?",
}

UNKNOWN_NUMBER: dict[str, str] = {
    "en": "Sorry, this number is not configured. Goodbye.",
    "ur": "معاف کریں، یہ نمبر کنفیگر نہیں ہے۔ خدا حافظ۔",
    "hi": "माफ़ कीजिए, यह नंबर कॉन्फ़िगर नहीं है। अलविदा।",
    "ar": "آسف، هذا الرقم غير مُهيّأ. مع السلامة.",
    "fr": "Désolé, ce numéro n'est pas configuré. Au revoir.",
    "es": "Lo siento, este número no está configurado. Adiós.",
    "pt": "Desculpe, este número não está configurado. Até logo.",
    "it": "Mi dispiace, questo numero non è configurato. Arrivederci.",
    "de": "Entschuldigung, diese Nummer ist nicht konfiguriert. Auf Wiedersehen.",
}

# Canonical lang code → display name (for LLM prompt building)
LANG_NAMES: dict[str, str] = {
    "en": "English", "ur": "Urdu", "hi": "Hindi", "ar": "Arabic",
    "fr": "French",  "es": "Spanish", "pt": "Portuguese", "it": "Italian",
    "de": "German",  "zh": "Chinese", "ja": "Japanese",
}

# Full name / alias → canonical code
_LANG_ALIASES: dict[str, str] = {
    "english":    "en",
    "urdu":       "ur",
    "hindi":      "hi",
    "arabic":     "ar",
    "french":     "fr",
    "spanish":    "es",
    "portuguese": "pt",
    "italian":    "it",
    "german":     "de",
    "chinese":    "zh",
    "mandarin":   "zh",
    "japanese":   "ja",
    "none":       "en",   # secondaryLanguage: "None" → fall back to primary
    "":           "en",
}


def _normalize(lang: str) -> str:
    """Map any language label/code to a canonical two-letter key."""
    if not lang:
        return "en"
    s = str(lang).strip().lower()
    if "-" in s:
        s = s.split("-", 1)[0]
    if s in _LANG_ALIASES:
        return _LANG_ALIASES[s]
    # Already a valid 2-letter code we know about?
    if s in HOLD_MESSAGES or s in LANG_NAMES:
        return s
    return "en"


def get_hold_messages(language: str) -> List[str]:
    return HOLD_MESSAGES.get(_normalize(language), HOLD_MESSAGES["en"])


def get_greeting(language: str, name: str, company: str) -> str:
    lang = _normalize(language)
    if name:
        template = GREETINGS.get(lang, GREETINGS["en"])
        return template.format(name=name, company=company)
    else:
        template = INBOUND_GREETINGS.get(lang, INBOUND_GREETINGS["en"])
        return template.format(company=company)


def get_unknown_number_message(language: str = "en") -> str:
    return UNKNOWN_NUMBER.get(_normalize(language), UNKNOWN_NUMBER["en"])
