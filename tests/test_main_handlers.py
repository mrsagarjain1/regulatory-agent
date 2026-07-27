"""Test exception handlers in main.py."""

import pytest
from httpx import ASGITransport, AsyncClient

from app.core.exceptions import DocumentNotFoundError
from app.main import app


@app.get("/test-app-error")
async def _test_app_error():
    raise DocumentNotFoundError("Regulation IRDAI-123 not found")


@app.get("/test-unhandled")
async def _test_unhandled():
    raise ValueError("something went wrong internally")


@pytest.mark.asyncio
async def test_app_error_handler():
    transport = ASGITransport(app=app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/test-app-error")
        assert resp.status_code == 404
        body = resp.json()
        assert body["detail"] == "Regulation IRDAI-123 not found"
        assert body["error_code"] == "DOCUMENT_NOT_FOUND"
        assert "timestamp" in body
        # Must NOT contain stack traces
        assert "traceback" not in str(body).lower()
        assert "File" not in body["detail"]


@pytest.mark.asyncio
async def test_generic_exception_handler():
    transport = ASGITransport(app=app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/test-unhandled")
        assert resp.status_code == 500
        body = resp.json()
        assert body["detail"] == "An internal server error occurred"
        assert body["error_code"] == "INTERNAL_ERROR"
        assert "timestamp" in body
        # Must NOT expose internal details
        assert "ValueError" not in body["detail"]
        assert "traceback" not in str(body).lower()
