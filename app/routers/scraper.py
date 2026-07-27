"""Scraper control endpoints for triggering, monitoring, and managing scrape jobs."""

import logging
import uuid
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, BackgroundTasks, Query

from app.core.exceptions import ScraperConflictError
from app.models.documents import (
    RegulationDocument,
    ScrapeJob,
    ScrapeJobFilters,
    ScraperState,
)
from app.models.enums import JobStatus, ProcessingStatus
from app.models.schemas import (
    BatchReprocessResponse,
    ScrapeFilters,
    ScrapeJobStatus,
    ScrapeJobSummary,
    TriggerResponse,
)
from app.services.scraper import ScraperService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/scraper", tags=["scraper"])


async def _scrape_job_background(
    job_id: str,
    year: Optional[int] = None,
    month: Optional[int] = None,
    category=None,
) -> None:
    """Background task that runs a scrape job.

    Updates the ScrapeJob status to running and delegates to ScraperService.
    """
    # Mark the job as running
    job = await ScrapeJob.find_one(ScrapeJob.job_id == job_id)
    if job:
        job.status = JobStatus.RUNNING
        await job.save()

    scraper = ScraperService()
    await scraper.run_scrape_job(year=year, month=month, category=category)


async def _reprocess_document_background(doc: RegulationDocument) -> None:
    """Background task that reprocesses a single failed document."""
    scraper = ScraperService()
    await scraper._process_document(doc)


@router.post("/trigger", status_code=202)
async def trigger_scrape(
    background_tasks: BackgroundTasks,
    filters: Optional[ScrapeFilters] = None,
) -> TriggerResponse:
    """Trigger a new scrape job.

    Accepts optional filters (year, month, category). Returns 409 if a job
    is already running.
    """
    # Check if a job is already running
    running_job = await ScrapeJob.find_one({"status": JobStatus.RUNNING.value})
    if running_job:
        raise ScraperConflictError("A scrape job is already running")

    # Create a new ScrapeJob with status=pending
    job_id = str(uuid.uuid4())
    job_filters = None
    year = None
    month = None
    category = None

    if filters:
        year = filters.year
        month = filters.month
        category = filters.category
        job_filters = ScrapeJobFilters(
            year=filters.year,
            month=filters.month,
            category=filters.category,
        )

    job = ScrapeJob(
        job_id=job_id,
        status=JobStatus.PENDING,
        filters=job_filters,
        started_at=datetime.now(timezone.utc),
    )
    await job.insert()

    # Launch scrape job as a background task
    background_tasks.add_task(
        _scrape_job_background,
        job_id=job_id,
        year=year,
        month=month,
        category=category,
    )

    return TriggerResponse(
        job_id=job_id,
        status=JobStatus.PENDING,
        message="Scrape job queued successfully",
    )


@router.get("/status")
async def scraper_status() -> ScrapeJobStatus:
    """Get the status of the most recent scrape job."""
    # Find the most recent ScrapeJob sorted by started_at descending
    latest_job = await ScrapeJob.find_all(
        sort="-started_at", limit=1
    ).first_or_none()

    if latest_job is None:
        # No jobs exist yet - return a default status
        return ScrapeJobStatus(
            job_id="none",
            status=JobStatus.PENDING,
            documents_discovered=0,
            documents_downloaded=0,
            documents_skipped=0,
            errors_count=0,
            started_at=datetime.now(timezone.utc),
            completed_at=None,
            last_successful_scrape=None,
        )

    # Get ScraperState for last_successful_scrape
    scraper_state = await ScraperState.find_one()
    last_successful_scrape = (
        scraper_state.last_successful_scrape if scraper_state else None
    )

    return ScrapeJobStatus(
        job_id=latest_job.job_id,
        status=latest_job.status,
        documents_discovered=latest_job.documents_discovered,
        documents_downloaded=latest_job.documents_downloaded,
        documents_skipped=latest_job.documents_skipped,
        errors_count=latest_job.errors_count,
        started_at=latest_job.started_at,
        completed_at=latest_job.completed_at,
        last_successful_scrape=last_successful_scrape,
    )


@router.get("/history")
async def scraper_history(
    limit: int = Query(default=10, ge=1, le=100),
) -> list[ScrapeJobSummary]:
    """Get scrape job history sorted by most recent first."""
    jobs = await ScrapeJob.find_all(
        sort="-started_at", limit=limit
    ).to_list()

    return [
        ScrapeJobSummary(
            job_id=job.job_id,
            status=job.status,
            documents_discovered=job.documents_discovered,
            documents_downloaded=job.documents_downloaded,
            errors_count=job.errors_count,
            started_at=job.started_at,
            completed_at=job.completed_at,
        )
        for job in jobs
    ]


@router.post("/reprocess-failed", status_code=202)
async def reprocess_failed(
    background_tasks: BackgroundTasks,
) -> BatchReprocessResponse:
    """Reprocess all documents with failed processing status.

    Finds documents with download_failed or extraction_failed status and
    queues them for reprocessing as background tasks.
    """
    # Find all documents with failed processing status
    failed_docs = await RegulationDocument.find(
        {
            "processing_status": {
                "$in": [
                    ProcessingStatus.DOWNLOAD_FAILED.value,
                    ProcessingStatus.EXTRACTION_FAILED.value,
                ]
            }
        }
    ).to_list()

    documents_queued = len(failed_docs)

    # Launch reprocessing as background tasks
    for doc in failed_docs:
        background_tasks.add_task(_reprocess_document_background, doc)

    return BatchReprocessResponse(
        documents_queued=documents_queued,
        message=f"Queued {documents_queued} failed documents for reprocessing",
    )
