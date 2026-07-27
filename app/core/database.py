"""MongoDB database initialization using Motor and Beanie."""

from beanie import init_beanie
from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase

from app.core.config import get_settings
from app.models.documents import (
    RegulationChunk,
    RegulationDocument,
    ScrapeJob,
    ScraperState,
)

_client: AsyncIOMotorClient | None = None


def get_motor_client() -> AsyncIOMotorClient:
    """Return the Motor client singleton. Creates one if it doesn't exist."""
    global _client
    if _client is None:
        settings = get_settings()
        _client = AsyncIOMotorClient(settings.MONGODB_URI)
    return _client


def get_database() -> AsyncIOMotorDatabase:
    """Return the application database instance."""
    settings = get_settings()
    client = get_motor_client()
    return client[settings.MONGODB_DB_NAME]


async def init_db() -> None:
    """Initialize Beanie ODM with all document models."""
    database = get_database()
    await init_beanie(
        database=database,
        document_models=[
            RegulationDocument,
            RegulationChunk,
            ScrapeJob,
            ScraperState,
        ],
    )


def close_motor_client() -> None:
    """Close the Motor client connection."""
    global _client
    if _client is not None:
        _client.close()
        _client = None
