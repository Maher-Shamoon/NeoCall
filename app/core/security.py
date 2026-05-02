# app/core/security.py
"""
API key auth — accepts key from:
  1. Header:      x-api-key: your-key          (normal REST calls)
  2. Query param: ?x-api-key=your-key          (EventSource / browser SSE)

EventSource in browsers cannot set custom headers, so we accept
the key as a query param for SSE endpoints.
"""
import hmac
from fastapi import HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader

from app.core.config import settings

api_key_header = APIKeyHeader(name="x-api-key", auto_error=False)


async def verify_api_key(
    request: Request,
    key_header: str = Security(api_key_header),
) -> str:
    # Accept from header first, fall back to query param
    key = key_header or request.query_params.get("x-api-key", "")
    if not key or not hmac.compare_digest(key, settings.API_SECRET_KEY):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid or missing API key"
        )
    return key