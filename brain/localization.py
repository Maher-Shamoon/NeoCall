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

SILENCE_PROMPTS: dict[str, str] = {
    "en": "Is there anything else I can help you with?",
    "ur": "کیا آپ کو کسی اور چیز میں مدد چاہیے؟",
    "hi": "क्या मैं आपकी और कोई मदद कर सकता हूँ?",
    "ar": "هل هناك أي شيء آخر يمكنني مساعدتك به؟",
    "fr": "Y a-t-il autre chose que je puisse faire pour vous ?",
    "es": "¿Hay algo más en lo que pueda ayudarle?",
    "de": "Kann ich Ihnen noch bei etwas helfen?",
    "pt": "Há mais alguma coisa em que eu possa ajudar?",
    "it": "C'è qualcos'altro in cui posso aiutarla?",
    "zh": "还有什么我可以帮您的吗？",
    "ja": "他に何かお手伝いできることはありますか？",
}

CLOSING_MESSAGES: dict[str, str] = {
    "en": "Alright, thank you for your time. Have a great day! Goodbye.",
    "ur": "ٹھیک ہے، آپ کا شکریہ۔ اللہ حافظ۔",
    "hi": "ठीक है, आपका समय देने के लिए शुक्रिया। अलविदा।",
    "ar": "حسناً، شكراً لوقتك. إلى اللقاء.",
    "fr": "Très bien, merci pour votre temps. Au revoir !",
    "es": "Muy bien, gracias por su tiempo. ¡Hasta luego!",
    "de": "Gut, danke für Ihre Zeit. Auf Wiedersehen!",
    "pt": "Certo, obrigado pelo seu tempo. Até logo!",
    "it": "Va bene, grazie per il suo tempo. Arrivederci!",
    "zh": "好的，感谢您的时间。再见！",
    "ja": "ありがとうございました。またいつでもどうぞ。さようなら。",
}

GOODBYE_MESSAGES: dict[str, str] = {
    "en": "Thank you for your time! Goodbye.",
    "ur": "آپ کا شکریہ! خدا حافظ۔",
    "hi": "आपका समय देने के लिए धन्यवाद! अलविदा।",
    "ar": "شكراً لوقتك! مع السلامة.",
    "fr": "Merci pour votre temps ! Au revoir.",
    "es": "¡Gracias por su tiempo! Adiós.",
    "de": "Danke für Ihre Zeit! Auf Wiedersehen.",
    "pt": "Obrigado pelo seu tempo! Até logo.",
    "it": "Grazie per il suo tempo! Arrivederci.",
    "zh": "感谢您的时间！再见。",
    "ja": "お時間をいただきありがとうございました！さようなら。",
}

REPEAT_WARN_MESSAGES: dict[str, str] = {
    "en": "It seems we're going in circles. Thank you for calling. Goodbye!",
    "ur": "لگتا ہے ہم بار بار وہی بات کر رہے ہیں۔ آپ کا شکریہ! خدا حافظ۔",
    "hi": "लगता है हम वही बात दोहरा रहे हैं। कॉल के लिए धन्यवाद! अलविदा।",
    "ar": "يبدو أننا ندور في حلقة. شكراً لاتصالك. مع السلامة.",
    "fr": "Il semble que nous tournions en rond. Merci pour votre appel. Au revoir !",
    "es": "Parece que estamos en un ciclo. Gracias por llamar. ¡Adiós!",
    "de": "Es scheint, wir drehen uns im Kreis. Danke für Ihren Anruf. Auf Wiedersehen!",
    "pt": "Parece que estamos em círculos. Obrigado pela ligação. Até logo!",
    "it": "Sembra che stiamo girando in tondo. Grazie per aver chiamato. Arrivederci!",
    "zh": "看来我们在兜圈子。感谢您的来电。再见！",
    "ja": "同じことが繰り返されているようです。お電話ありがとうございました。さようなら！",
}

LLM_TIMEOUT_MESSAGES: dict[str, str] = {
    "en": "I'm sorry, I'm having a bit of trouble on my end. Could you repeat that?",
    "ur": "معاف کریں، مجھے تھوڑی دشواری ہو رہی ہے۔ کیا آپ دوبارہ بول سکتے ہیں؟",
    "hi": "माफ़ कीजिए, मुझे थोड़ी दिक्कत हो रही है। क्या आप दोबारा बोल सकते हैं?",
    "ar": "آسف، أواجه بعض الصعوبة. هل يمكنك التكرار من فضلك؟",
    "fr": "Désolé, j'ai un petit problème. Pouvez-vous répéter s'il vous plaît ?",
    "es": "Lo siento, tengo un pequeño problema. ¿Puede repetir, por favor?",
    "de": "Entschuldigung, ich habe ein kleines Problem. Können Sie das bitte wiederholen?",
    "pt": "Desculpe, estou com um pequeno problema. Pode repetir, por favor?",
    "it": "Mi dispiace, ho un piccolo problema. Può ripetere, per favore?",
    "zh": "抱歉，我遇到了一点问题。您能再说一遍吗？",
    "ja": "申し訳ありません、少し問題が発生しました。もう一度おっしゃっていただけますか？",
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
    # nova-2
    "en": "English",    "ar": "Arabic",     "hi": "Hindi",
    "ur": "Urdu",       "fr": "French",     "es": "Spanish",
    "pt": "Portuguese", "it": "Italian",    "de": "German",
    "zh": "Chinese",    "ja": "Japanese",   "ko": "Korean",
    "ru": "Russian",    "tr": "Turkish",    "nl": "Dutch",
    "pl": "Polish",     "sv": "Swedish",    "da": "Danish",
    "no": "Norwegian",  "fi": "Finnish",    "vi": "Vietnamese",
    "th": "Thai",       "id": "Indonesian", "ms": "Malay",
    "uk": "Ukrainian",  "ro": "Romanian",   "cs": "Czech",
    "sk": "Slovak",     "hu": "Hungarian",  "bg": "Bulgarian",
    "el": "Greek",      "ca": "Catalan",    "et": "Estonian",
    "lv": "Latvian",    "lt": "Lithuanian",
    # nova-3 only
    "bn": "Bengali",    "gu": "Gujarati",   "mr": "Marathi",
    "ta": "Tamil",      "te": "Telugu",     "kn": "Kannada",
    "tl": "Tagalog",    "fa": "Persian",    "he": "Hebrew",
    "bs": "Bosnian",    "hr": "Croatian",   "sr": "Serbian",
    "sl": "Slovenian",  "mk": "Macedonian", "be": "Belarusian",
}

# Full name / alias → canonical code
_LANG_ALIASES: dict[str, str] = {
    "english":    "en", "arabic":     "ar", "hindi":      "hi",
    "urdu":       "ur", "french":     "fr", "spanish":    "es",
    "portuguese": "pt", "italian":    "it", "german":     "de",
    "chinese":    "zh", "mandarin":   "zh", "japanese":   "ja",
    "korean":     "ko", "russian":    "ru", "turkish":    "tr",
    "dutch":      "nl", "polish":     "pl", "swedish":    "sv",
    "danish":     "da", "norwegian":  "no", "finnish":    "fi",
    "vietnamese": "vi", "thai":       "th", "indonesian": "id",
    "malay":      "ms", "ukrainian":  "uk", "romanian":   "ro",
    "czech":      "cs", "slovak":     "sk", "hungarian":  "hu",
    "bulgarian":  "bg", "greek":      "el", "catalan":    "ca",
    "estonian":   "et", "latvian":    "lv", "lithuanian": "lt",
    "bengali":    "bn", "gujarati":   "gu", "marathi":    "mr",
    "tamil":      "ta", "telugu":     "te", "kannada":    "kn",
    "tagalog":    "tl", "filipino":   "tl", "persian":    "fa",
    "farsi":      "fa", "hebrew":     "he", "bosnian":    "bs",
    "croatian":   "hr", "serbian":    "sr", "slovenian":  "sl",
    "macedonian": "mk", "belarusian": "be",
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


def get_silence_prompt(language: str) -> str:
    return SILENCE_PROMPTS.get(_normalize(language), SILENCE_PROMPTS["en"])


def get_closing_message(language: str) -> str:
    return CLOSING_MESSAGES.get(_normalize(language), CLOSING_MESSAGES["en"])


def get_goodbye_message(language: str) -> str:
    return GOODBYE_MESSAGES.get(_normalize(language), GOODBYE_MESSAGES["en"])


def get_repeat_warn_message(language: str) -> str:
    return REPEAT_WARN_MESSAGES.get(_normalize(language), REPEAT_WARN_MESSAGES["en"])


def get_llm_timeout_message(language: str) -> str:
    return LLM_TIMEOUT_MESSAGES.get(_normalize(language), LLM_TIMEOUT_MESSAGES["en"])


# [idle,running,stopped,completed]