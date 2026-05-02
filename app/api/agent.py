# app/api/agent.py

import asyncio
from fastapi import APIRouter, Depends
from pydantic import BaseModel
from typing import Optional

from app.core.security import verify_api_key
from brain.live_voice_loop import ask_brain

router = APIRouter(prefix="/api/agent", tags=["Agent"])


class TestRequest(BaseModel):
    text:    str
    user_id: Optional[str] = ""      # ← pass a userId to test specific business


class TestResponse(BaseModel):
    input:    str
    response: str


@router.post("/test", response_model=TestResponse)
async def test_agent(payload: TestRequest, _: str = Depends(verify_api_key)):
    response = await asyncio.to_thread(ask_brain, payload.text, payload.user_id or "")
    return TestResponse(input=payload.text, response=response)