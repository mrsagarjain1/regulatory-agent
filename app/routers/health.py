"""Health check router for monitoring application and database status."""

import logging
from datetime import datetime, timezone

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app.core.database import get_motor_client
from app.models.schemas import HealthResponse

logger = logging.getLogger("app.routers.health")

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse | JSONResponse:
    """Check application health by pinging the MongoDB database.

    Returns 200 with status="healthy" if the database is reachable,
    or 503 with status="unhealthy" if the database ping fails.
    """
    now = datetime.now(timezone.utc)

    try:
        client = get_motor_client()
        await client.admin.command("ping")
        return HealthResponse(
            status="healthy",
            database="connected",
            timestamp=now,
        )
    except Exception:
        logger.warning("Health check failed: database ping unsuccessful")
        response = HealthResponse(
            status="unhealthy",
            database="disconnected",
            timestamp=now,
        )
        return JSONResponse(
            status_code=503,
            content=response.model_dump(mode="json"),
        )
