# NeoCall: Multi-Tenant AI Voice Agent

AI voice agents that answer and place real phone calls for businesses. Each business gets its own number, knowledge base, languages and voice, and callers speak naturally with an agent that listens, looks things up and replies in real time.

🏆 **Best Final Year Project Award 2026**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1C3C3C?logo=langchain&logoColor=white)
![Twilio](https://img.shields.io/badge/Twilio-F22F46?logo=twilio&logoColor=white)
![MongoDB](https://img.shields.io/badge/MongoDB-47A248?logo=mongodb&logoColor=white)

## Features

- **Real-time calls** over Twilio Media Streams, inbound and outbound
- **Barge-in**: callers can interrupt the agent mid-sentence
- **Multi-tenant**: agent configuration, knowledge base and voice are resolved from the number called
- **RAG** over each business's documents, with FAISS and multilingual embeddings
- **Live database lookups** against a business's own MongoDB, PostgreSQL, MySQL or SQLite
- **Multilingual**: detects the caller's language each turn and switches between a business's primary and secondary languages
- **Voice cloning** with ElevenLabs, falling back to LMNT
- **Outbound campaigns** from CSV, with validation, concurrency limits and scheduled retries
- **Post-call analysis** of caller intent and resolution, plus live event streams and metrics for dashboards

## Architecture

```mermaid
flowchart LR
    P((Caller)) <--> T[Twilio] <-- WebSocket --> V[Voice activity detection<br/>and barge-in]
    V --> A[Deepgram<br/>speech to text]
    A --> R{LangGraph<br/>route}
    R -- needs data --> D[db_lookup<br/>database + RAG]
    D --> G[generate<br/>Groq LLM]
    R --> G
    G --> S[ElevenLabs / LMNT<br/>text to speech] --> T
    T -. call ends .-> X[Post-call analysis] --> M[(MongoDB)]
```

| Layer | Technology |
|---|---|
| API and real-time | FastAPI, WebSockets, Server-Sent Events |
| Telephony | Twilio Voice and Media Streams |
| Speech to text | Deepgram nova-2 / nova-3, chosen by language |
| Agent | LangGraph, LangChain, Groq |
| Text to speech | ElevenLabs Flash v2.5, LMNT |
| Retrieval | FAISS, `multilingual-e5-small` |
| Storage | MongoDB |

## Design decisions

| Decision | Why |
|---|---|
| **Database and RAG lookups run in parallel** | Both wait on the network, so running them together shortens the silence on the call |
| **Asks for an identifier before querying** | The agent requests an order number, email or name first, instead of guessing which customer is calling |
| **Separate FAISS index per business** | Each tenant's documents stay in their own index, so answers come only from that business's knowledge |
| **Relevance threshold on retrieval** | Weak matches are dropped instead of being passed to the LLM as context |
| **Speech model chosen by language** | Deepgram nova-3 covers languages that nova-2 does not, such as Urdu |
| **Voice cloning never blocks a call** | The LMNT fallback clone trains in the background while calls use a default voice |
| **Barge-in threshold per voice engine** | The engines differ in loudness, and a shared threshold caused false interruptions |
| **Call capacity limit** | New calls are turned away at capacity, which protects the quality of calls in progress |

## Getting started

Requires Python 3.12, a MongoDB database, and accounts for Twilio, Deepgram, ElevenLabs and Groq.

```bash
git clone https://github.com/Maher-Shamoon/NeoCall.git
cd NeoCall
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file:

```env
# Required
GROQ_API_KEY=
DEEPGRAM_API_KEY=
ELEVENLABS_API_KEY=
TWILIO_ACCOUNT_SID=
TWILIO_AUTH_TOKEN=
MONGODB_URI=
MONGODB_DB=neocall
NGROK_URL=
API_SECRET_KEY=

# Set this to a model currently available on your Groq account
LLM_MODEL=openai/gpt-oss-20b

# Optional
LMNT_API_KEY=
INBOUND_MAX_CONCURRENT=10
CAMPAIGN_MAX_CONCURRENT=3
```

Run the server and expose it to Twilio:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

```bash
ngrok http 8000
```

Then set your Twilio number's voice webhook to `https://<your-ngrok-domain>/voice`.

## API

| Endpoint | Purpose |
|---|---|
| `POST /voice` | Twilio webhook for incoming calls |
| `WS /media` | Real-time call audio |
| `GET /health` | Health check |
| `GET /api/metrics` | System metrics |

Routers under `app/api/` also cover call history and transcripts, campaign control, live call events and agent testing. Endpoints that expose call data require the API key. Full reference at `/docs`.

## Project structure

```
app/
├── main.py           FastAPI app, Twilio webhooks and WebSocket endpoint
├── api/              Calls, campaigns, live events, metrics and status
├── core/             Settings, database, security and event broadcasting
├── services/         Model lifecycle
└── websocket/        Real-time call handling
brain/
├── graph.py          LangGraph agent: route, look up, generate
├── asr.py            Speech to text
├── tts.py            ElevenLabs speech and voice cloning
├── tts_lmnt.py       LMNT fallback
├── vectorstore.py    Per-business knowledge base
├── db_tool.py        Business database lookups
├── outbound_campaign.py
└── call_analyzer.py  Post-call analysis
```

## Author

**Shamoon Abbas**, AI Engineer · [LinkedIn](https://www.linkedin.com/in/shamoon-abbas) · [GitHub](https://github.com/Maher-Shamoon)
