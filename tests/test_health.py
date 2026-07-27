"""Tests for the health check endpoint."""

from unittest.mock import AsyncMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app


@pytest.mark.asyncio
async def test_health_check_healthy():
    """GET /health returns 200 with healthy status when DB ping succeeds."""
    mock_client = AsyncMock()
    mock_client.admin.command = AsyncMock(return_value={"ok": 1})

    with patch("app.routers.health.get_motor_client", return_value=mock_client):
        transport = ASGITransport(app=app, raise_app_exceptions=False)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/health")

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "healthy"
    assert body["database"] == "connected"
    assert "timestamp" in body


@pytest.mark.asyncio
async def test_health_check_unhealthy():
    """GET /health returns 503 with unhealthy status when DB ping fails."""
    mock_client = AsyncMock()
    mock_client.admin.command = AsyncMock(side_effect=Exception("Connection refused"))

    with patch("app.routers.health.get_motor_client", return_value=mock_client):
        transport = ASGITransport(app=app, raise_app_exceptions=False)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/health")

    assert resp.status_code == 503
    body = resp.json()
    assert body["status"] == "unhealthy"
    assert body["database"] == "disconnected"
    assert "timestamp" in body
