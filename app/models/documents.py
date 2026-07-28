"""Beanie Document models for MongoDB collections."""

from datetime import date, datetime
from typing import Optional

from beanie import Document
from pydantic import BaseModel, Field
from pymongo import IndexModel

from app.models.enums import (
    Applicability,
    Category,
    JobStatus,
    Language,
    ProcessingStatus,
)


class RegulationDocument(Document):
    """Primary regulation document record stored in the 'regulations' collection."""

    document_id: str = Field(
        ..., description="IRDAI ID from URL or SHA-256 fallback"
    )
    title_english: str
    title_hindi: Optional[str] = None
    category: Category
    publication_date: date
    reference_number: Optional[str] = None
    pdf_url: Optional[str] = None
    department: Optional[str] = None
    applicability: Optional[Applicability] = None
    language: Optional[Language] = None
    processing_status: ProcessingStatus = ProcessingStatus.PENDING
    full_text: Optional[str] = None
    gridfs_file_id: Optional[str] = None
    page_count: Optional[int] = None
    error_message: Optional[str] = None

    # Enriched metadata (extracted by LLM from document content)
    regulator: str = "IRDAI"
    date_of_applicability: Optional[str] = None
    line_of_business: list[str] = Field(default_factory=list)
    applicability_entities: Optional[str] = None
    action_items: list[str] = Field(default_factory=list)
    repealed: bool = False
    repealed_by: Optional[str] = None
    repeals_regulation: Optional[str] = None
    summary: Optional[str] = None
    enriched: bool = False

    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)

    class Settings:
        name = "regulations"
        indexes = [
            IndexModel([("document_id", 1)], unique=True),
            IndexModel([("processing_status", 1)]),
            IndexModel([("publication_date", -1)]),
            IndexModel([("category", 1)]),
            IndexModel([("department", 1)]),
            IndexModel([("enriched", 1)]),
        ]


class RegulationChunk(Document):
    """Individual text chunk with reference to source document."""

    document_id: str = Field(
        ..., description="Reference to parent RegulationDocument.document_id"
    )
    chunk_index: int = Field(..., description="Sequential index within document")
    chunk_text: str = Field(..., description="The actual text content")
    page_range_start: Optional[int] = None
    page_range_end: Optional[int] = None
    language: Language
    token_count: int
    created_at: datetime = Field(default_factory=datetime.utcnow)

    class Settings:
        name = "regulation_chunks"
        indexes = [
            IndexModel(
                [("document_id", 1), ("chunk_index", 1)], unique=True
            ),
            IndexModel([("document_id", 1)]),
        ]


class ErrorDetail(BaseModel):
    """Embedded error detail within a scrape job."""

    document_id: Optional[str] = None
    error: str
    stage: str


class ScrapeJobFilters(BaseModel):
    """Filters applied to a scrape job (embedded model)."""

    year: Optional[int] = None
    month: Optional[int] = None
    category: Optional[Category] = None


class ScrapeJob(Document):
    """Record of a scrape job execution."""

    job_id: str = Field(..., description="UUID identifier for this job")
    status: JobStatus = JobStatus.PENDING
    filters: Optional[ScrapeJobFilters] = None
    documents_discovered: int = 0
    documents_downloaded: int = 0
    documents_skipped: int = 0
    errors_count: int = 0
    error_details: list[ErrorDetail] = Field(default_factory=list)
    error_message: Optional[str] = None
    started_at: datetime = Field(default_factory=datetime.utcnow)
    completed_at: Optional[datetime] = None
    config_path: Optional[str] = None
    config_hash: Optional[str] = None

    class Settings:
        name = "scrape_jobs"
        indexes = [
            IndexModel([("job_id", 1)], unique=True),
            IndexModel([("started_at", -1)]),
            IndexModel([("status", 1)]),
        ]


class ScraperState(Document):
    """Singleton document tracking global scraper state."""

    last_successful_scrape: Optional[datetime] = None
    last_failed_scrape: Optional[datetime] = None
    total_documents: int = 0

    class Settings:
        name = "scraper_state"
