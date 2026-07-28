"""Pydantic request/response schemas for API endpoints."""

from datetime import date, datetime
from typing import Generic, Optional, TypeVar

from pydantic import BaseModel, Field

from app.models.enums import (
    Applicability,
    Category,
    JobStatus,
    Language,
    ProcessingStatus,
)

T = TypeVar("T")


# --- Generic Paginated Response ---


class PaginatedResponse(BaseModel, Generic[T]):
    """Generic paginated list response."""

    data: list[T]
    page: int
    page_size: int
    total_count: int
    total_pages: int


# --- Agent Response Models ---


class SourceCitation(BaseModel):
    """Source document citation in agent responses."""

    document_id: str
    title: str
    reference_number: Optional[str] = None
    pdf_url: Optional[str] = None


class FreshnessMetadata(BaseModel):
    """Data freshness metadata included in agent responses."""

    last_successful_scrape: Optional[datetime] = None
    total_documents: int
    stale_warning: Optional[str] = None


class AgentQueryResponse(BaseModel):
    """Response from the agent query endpoint."""

    answer: str
    sources: list[SourceCitation]
    language: Language
    freshness: FreshnessMetadata


class StructuredSummary(BaseModel):
    """Structured summary sections for a regulation document."""

    key_provisions: str
    applicability: Optional[str] = None
    effective_date: Optional[str] = None
    compliance_requirements: Optional[str] = None


class SummaryResponse(BaseModel):
    """Response from the agent summarize endpoint."""

    document_id: str
    title: str
    summary: StructuredSummary
    partial_document: bool = False


class StructuredComparison(BaseModel):
    """Structured comparison between two regulation documents."""

    common_provisions: str
    differences: str
    superseded_clauses: Optional[str] = None
    effective_date_changes: Optional[str] = None


class ComparisonResponse(BaseModel):
    """Response from the agent compare endpoint."""

    document_id_1: str
    document_id_2: str
    comparison: StructuredComparison
    partial_documents: list[str] = Field(default_factory=list)


# --- Error Response ---


class ErrorResponse(BaseModel):
    """Standard error response format for all API errors."""

    detail: str
    error_code: str
    timestamp: datetime


# --- Request Models ---


class ScrapeFilters(BaseModel):
    """Filters for triggering a scrape job."""

    year: Optional[int] = None
    month: Optional[int] = None
    category: Optional[Category] = None


class QueryRequest(BaseModel):
    """Request body for the agent query endpoint."""

    question: str
    top_k: int = Field(default=10, ge=1, le=50)


class CompareRequest(BaseModel):
    """Request body for the agent compare endpoint."""

    document_id_1: str
    document_id_2: str


# --- Health and Operational Responses ---


class HealthResponse(BaseModel):
    """Response from the health check endpoint."""

    status: str
    database: str
    timestamp: datetime


class TriggerResponse(BaseModel):
    """Response from the scraper trigger endpoint (202)."""

    job_id: str
    status: JobStatus = JobStatus.PENDING
    message: str


class ReprocessResponse(BaseModel):
    """Response from the single document reprocess endpoint (202)."""

    document_id: str
    status: str
    message: str


class BatchReprocessResponse(BaseModel):
    """Response from the batch reprocess-failed endpoint (202)."""

    documents_queued: int
    message: str


# --- Scraper Status and History ---


class ScrapeJobStatus(BaseModel):
    """Current scraper job status response."""

    job_id: str
    status: JobStatus
    documents_discovered: int = 0
    documents_downloaded: int = 0
    documents_skipped: int = 0
    errors_count: int = 0
    started_at: datetime
    completed_at: Optional[datetime] = None
    last_successful_scrape: Optional[datetime] = None


class ScrapeJobSummary(BaseModel):
    """Summary of a past scrape job for history listing."""

    job_id: str
    status: JobStatus
    documents_discovered: int = 0
    documents_downloaded: int = 0
    errors_count: int = 0
    started_at: datetime
    completed_at: Optional[datetime] = None


# --- Regulation List/Detail Responses ---


class RegulationSummary(BaseModel):
    """Summary view of a regulation for list responses."""

    document_id: str
    title_english: str
    title_hindi: Optional[str] = None
    category: Category
    publication_date: date
    reference_number: Optional[str] = None
    department: Optional[str] = None
    applicability: Optional[Applicability] = None
    language: Optional[Language] = None
    processing_status: ProcessingStatus
    pdf_url: Optional[str] = None
    line_of_business: list[str] = []
    summary: Optional[str] = None
    enriched: bool = False


class RegulationDetail(BaseModel):
    """Full detail view of a single regulation document."""

    document_id: str
    title_english: str
    title_hindi: Optional[str] = None
    category: Category
    publication_date: date
    reference_number: Optional[str] = None
    pdf_url: Optional[str] = None
    department: Optional[str] = None
    applicability: Optional[Applicability] = None
    language: Optional[Language] = None
    processing_status: ProcessingStatus
    full_text: Optional[str] = None
    page_count: Optional[int] = None
    created_at: datetime
    updated_at: datetime

    # Enriched metadata
    regulator: str = "IRDAI"
    date_of_applicability: Optional[str] = None
    line_of_business: list[str] = []
    applicability_entities: Optional[str] = None
    action_items: list[str] = []
    repealed: bool = False
    repealed_by: Optional[str] = None
    repeals_regulation: Optional[str] = None
    summary: Optional[str] = None
    enriched: bool = False
