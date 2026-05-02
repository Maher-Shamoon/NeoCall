# brain/rag_runner.py
# import os
from .config import *  # ensure .env is loaded
from .graph import build_graph
from .asr import listen_and_transcribe
# from .tts import LiveXTTS   # ✅ changed
from langchain_core.messages import HumanMessage
from .text_correction_offline import correct_transcription, fast_correct
# from .tts_piper import LivePiperTTS
# from .tts_piper_multi import LivePiperTTSMulti
from .tts_piper_stream import LivePiperTTSStream


graph = None  # lazy init
tts = LivePiperTTSStream()  # load Piper TTS once


def get_graph():
    global graph
    if graph is None:
        graph = build_graph()
    return graph

def ask_brain(question: str) -> str:
    g = get_graph()
    result = g.invoke({
        "messages": [HumanMessage(content=question)]
    })
    return result["messages"][-1].content

def ask_brain_from_voice() -> str:
    g = get_graph()

    # 🎙 Step 1: Speech → Text
    user_raw_text = listen_and_transcribe()

    # # 🛠 Step 2: Auto-correct transcription offline
    # user_corrected_text = correct_transcription(user_raw_text)
    # print("✅ Corrected transcription:", user_corrected_text)

    # 🛠 Step 2: Auto-correct transcription offline
    user_corrected_text = fast_correct(user_raw_text)
    print("✅ Corrected transcription:", user_corrected_text)


    # 🧠 Step 2: Send to RAG
    result = g.invoke({
        "messages": [HumanMessage(content=user_corrected_text)]
    })

    return result["messages"][-1].content



def live_voice_conversation(emotion_tag: str = None):
    # 1️⃣ Listen
    raw_text = listen_and_transcribe()

    # 2️⃣ Correct transcription
    user_text = fast_correct(raw_text)
    print("✅ Corrected transcription:", user_text)

    # 3️⃣ Get RAG response
    response_text = ask_brain(raw_text)
    print("🤖 Agent:", response_text)

    # # 4️⃣ Speak with XTTS
    # tts.say(response_text)

    # 4️⃣ Speak live using Piper TTS
    # Choose male/female dynamically
    tts.say(response_text)  # male
    # tts.say(response_text, speaker="p301")  # female alternative

    return response_text