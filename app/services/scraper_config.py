"""Scrape configuration loader and validation.

Loads the externalized JSON configuration that defines CSS selectors,
URL patterns, pagination rules, and request settings used by the Scraper.
"""

import hashlib
import json
import logging
from pathlib import Path

from pydantic import BaseModel, Field

from app.models.enums import Category

logger = logging.getLogger(__name__)


class PageSelectors(BaseModel):
    """CSS selectors for extracting document metadata from listing pages."""

    document_row: str | None = None
    title_english: str | None = None
    publication_date: str | None = None
    reference_number: str | None = None
    pdf_link: str | None = None
    department: str | None = None
    applicability: str | None = None


class PaginationConfig(BaseModel):
    """Pagination configuration for a listing page."""

    next_selector: str
    max_pages: int = Field(default=100, gt=0)


class ListingPageConfig(BaseModel):
    """Configuration for a single listing page category."""

    category: Category
    url_template: str
    selectors: PageSelectors
    pagination: PaginationConfig


class RequestConfig(BaseModel):
    """HTTP request configuration for the scraper."""

    timeout_ms: int = Field(default=30000, gt=0)
    user_agent: str = "IRDAIRegulationBot/1.0"


class ScrapeConfig(BaseModel):
    """Top-level scrape configuration model."""

    base_url: str
    listing_pages: list[ListingPageConfig]
    request_config: RequestConfig


def load_scrape_config(path: str) -> ScrapeConfig:
    """Load and validate the scrape configuration from a JSON file.

    Args:
        path: File system path to the scrape_config.json file.

    Returns:
        Validated ScrapeConfig instance.

    Raises:
        FileNotFoundError: If the config file does not exist at the given path.
        pydantic.ValidationError: If the JSON content does not match the expected schema.
    """
    config_path = Path(path)

    if not config_path.exists():
        raise FileNotFoundError(
            f"Scrape configuration file not found at: {path}"
        )

    raw = config_path.read_text(encoding="utf-8")
    data = json.loads(raw)

    return ScrapeConfig.model_validate(data)


def compute_config_hash(path: str) -> str:
    """Compute the SHA-256 hash of the scrape configuration file.

    Reads the raw file bytes and returns the hex digest. Logs the
    file path and computed hash for audit purposes.

    Args:
        path: File system path to the scrape_config.json file.

    Returns:
        SHA-256 hex digest string.

    Raises:
        FileNotFoundError: If the config file does not exist at the given path.
    """
    config_path = Path(path)

    if not config_path.exists():
        raise FileNotFoundError(
            f"Scrape configuration file not found at: {path}"
        )

    file_bytes = config_path.read_bytes()
    sha256_hash = hashlib.sha256(file_bytes).hexdigest()

    logger.info(
        "Scrape config loaded",
        extra={"config_path": path, "config_hash": sha256_hash},
    )

    return sha256_hash
