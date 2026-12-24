"""Server-side API key authentication using constant-time comparison."""
from __future__ import annotations

import hmac
import os
from typing import Optional

from fastapi import Header, HTTPException, status


def get_configured_api_key() -> str:
    """Read NEUROSCAN_API_KEY strictly from server-side environment."""
    return os.environ.get("NEUROSCAN_API_KEY", "").strip()


def require_api_key(x_api_key: Optional[str] = Header(default=None, alias="X-API-Key")) -> None:
    """Protect analysis endpoints. Never hardcodes keys and never bypasses auth when unset."""
    expected = get_configured_api_key()
    if not expected:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Server authentication key NEUROSCAN_API_KEY is not configured. "
                "Generate one with `python3 -c \"import secrets; print(secrets.token_urlsafe(32))\"` "
                "and set it in the server environment before calling protected analysis endpoints."
            ),
        )
    if not x_api_key or not hmac.compare_digest(x_api_key.strip(), expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key header. Provide the configured server-side NEUROSCAN_API_KEY.",
        )
