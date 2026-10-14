"""FastAPI application entry point with lifespan management and structured logging."""

import json
import logging
import logging.config
import time
import traceback
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from app.core.config import get_settings
from app.core.database import close_motor_client, init_db
from app.core.exceptions import AppError
from app.models.schemas import ErrorResponse


def setup_logging() -> None:
    """Configure structured JSON logging for the application."""
    settings = get_settings()

    logging_config = {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {
            "json": {
                "class": "logging.Formatter",
                "format": '{"timestamp": "%(asctime)s", "level": "%(levelname)s", "logger": "%(name)s", "message": "%(message)s"}',
                "datefmt": "%Y-%m-%dT%H:%M:%S%z",
            },
        },
        "handlers": {
            "console": {
                "class": "logging.StreamHandler",
                "formatter": "json",
                "stream": "ext://sys.stdout",
            },
        },
        "root": {
            "level": settings.APP_LOG_LEVEL,
            "handlers": ["console"],
        },
        "loggers": {
            "app": {
                "level": settings.APP_LOG_LEVEL,
                "handlers": ["console"],
                "propagate": False,
            },
            "uvicorn": {
                "level": settings.APP_LOG_LEVEL,
                "handlers": ["console"],
                "propagate": False,
            },
        },
    }

    logging.config.dictConfig(logging_config)


logger = logging.getLogger("app")
request_logger = logging.getLogger("app.requests")


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Middleware that logs all requests with method, path, status_code, and duration."""

    async def dispatch(self, request: Request, call_next):
        start_time = time.perf_counter()

        response = await call_next(request)

        duration_ms = (time.perf_counter() - start_time) * 1000

        log_data = {
            "method": request.method,
            "path": request.url.path,
            "status_code": response.status_code,
            "duration_ms": round(duration_ms, 2),
        }
        request_logger.info(json.dumps(log_data))

        return response


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler for startup and shutdown."""
    # Startup
    setup_logging()
    logger.info("Starting IRDAI Regulation Agent...")

    await init_db()
    logger.info("Database initialized with Beanie ODM")

    settings = get_settings()

    from app.services.scheduler import SchedulerService

    scheduler_service = SchedulerService(
        interval_hours=settings.SCRAPE_INTERVAL_HOURS,
        keep_alive_url=(
            settings.RENDER_EXTERNAL_URL
            if settings.KEEP_ALIVE_ENABLED
            else None
        ),
        keep_alive_interval_minutes=settings.KEEP_ALIVE_INTERVAL_MINUTES,
    )
    await scheduler_service.start()
    logger.info("Scheduler started")

    yield

    # Shutdown
    logger.info("Shutting down IRDAI Regulation Agent...")

    await scheduler_service.stop()
    logger.info("Scheduler stopped")

    close_motor_client()
    logger.info("Motor client closed")


app = FastAPI(
    title="IRDAI Regulation Agent",
    version="0.1.0",
    description="AI-powered backend for IRDAI regulation scraping, indexing, and intelligent access",
    lifespan=lifespan,
)

# Add CORS middleware
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Add structured JSON request logging middleware
app.add_middleware(RequestLoggingMiddleware)

# Register routers
from app.routers.regulations import router as regulations_router
from app.routers.scraper import router as scraper_router
from app.routers.health import router as health_router
from app.routers.agent import router as agent_router

app.include_router(regulations_router)
app.include_router(scraper_router)
app.include_router(health_router)
app.include_router(agent_router)


@app.exception_handler(AppError)
async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
    """Handle application-specific errors with structured ErrorResponse."""
    error_response = ErrorResponse(
        detail=exc.detail,
        error_code=exc.error_code,
        timestamp=datetime.now(timezone.utc),
    )
    return JSONResponse(
        status_code=exc.status_code,
        content=error_response.model_dump(mode="json"),
    )


@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Handle unhandled exceptions with a safe generic message."""
    logger.error(
        "Unhandled exception on %s %s: %s",
        request.method,
        request.url.path,
        traceback.format_exc(),
    )
    error_response = ErrorResponse(
        detail="An internal server error occurred",
        error_code="INTERNAL_ERROR",
        timestamp=datetime.now(timezone.utc),
    )
    return JSONResponse(
        status_code=500,
        content=error_response.model_dump(mode="json"),
    )
