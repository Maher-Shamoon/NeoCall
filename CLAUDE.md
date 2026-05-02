# Project Overview

This project is an AI-powered call handling system (NeoCall) that replaces traditional call centers by automating inbound and outbound calls using speech and language AI.

The system processes real-time voice interactions through an AI pipeline and integrates with telephony services.

---

# Tech Stack

## Backend

- Python (FastAPI-based architecture)
- Async processing for real-time performance

## AI Pipeline

- ASR (Automatic Speech Recognition)
- NLP (LLM-based intent + response generation)
- TTS (Text-to-Speech)

## Data & Storage

- FAISS (vector similarity search)
- Local model files (ONNX, voice binaries)

## Integrations

- Twilio (call handling)
- WebSocket (real-time communication)

---

# Project Structure

- app/
  - api/ → API routes
  - core/ → core configs & settings
  - services/ → business logic
  - utils/ → helper functions
  - websocket/ → real-time communication

- brain/ → AI logic (conversation, orchestration)

- faiss_index/ → vector database (ignored in context)

---

# Coding Guidelines

- Use async/await for all I/O operations
- Keep functions modular and reusable
- Avoid deeply nested logic
- Add comments only for complex logic (not obvious code)
- Follow clean architecture principles

---

# Instructions for Claude

- Always read relevant files before making changes
- Do NOT rewrite entire files unless necessary
- Prefer minimal, targeted edits
- Maintain existing architecture and patterns
- Ask for clarification if a change may break system flow

---

# Context Optimization Rules

- Ignore large files (models, FAISS index, audio, binaries)
- Focus only on relevant modules when solving a task
- Do NOT load unnecessary directories

---

# Important Constraints

- Do NOT modify:
  - model files (.onnx, .bin)
  - faiss_index/
  - environment setup

- Be careful with:
  - real-time processing logic
  - async flows
  - WebSocket handling

---

# Common Tasks

- Debug API endpoints
- Improve AI response flow
- Optimize latency in speech pipeline
- Refactor services for scalability

---

# Output Expectations

- Production-ready code
- Minimal explanations unless asked
- Clear and structured responses

---

# Guidelines to run the Project

- activate virtual environment using the command: conda activate venv/
- run the project using the command: uvicorn app.main:app --host 0.0.0.0 --port 8000
- connect to ngrok to make/receive actual phone calls for model ultimate testing: ngrok http 8000
