"""Tests for the scraper router endpoints."""

from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app
from app.models.enums import JobStatus, ProcessingStatus


@pytest.fixture
def base_url():
    return "http://test"


@pytest.fixture
def transport():
    return ASGITransport(app=app, raise_app_exceptions=False)


# --- POST /api/v1/scraper/trigger ---


@pytest.mark.asyncio
async def test_trigger_scrape_success(transport, base_url):
    """Trigger scrape returns 202 with job_id when no running job exists."""
    mock_find_one = AsyncMock(return_value=None)

    # Mock both find_one and the ScrapeJob constructor + insert
    mock_job_instance = MagicMock()
    mock_job_instance.insert = AsyncMock(return_value=None)
    mock_job_instance.job_id = "test-job-id"

    with (
        patch("app.routers.scraper.ScrapeJob.find_one", mock_find_one),
        patch("app.routers.scraper.ScrapeJob", return_value=mock_job_instance) as mock_cls,
    ):
        # Preserve the find_one mock on the class mock
        mock_cls.find_one = mock_find_one
        async with AsyncClient(transport=transport, base_url=base_url) as client:
            resp = await client.post("/api/v1/scraper/trigger")

    assert resp.status_code == 202
    body = resp.json()
    assert "job_id" in body
    assert body["status"] == "pending"
    assert "message" in body


@pytest.mark.asyncio
async def test_trigger_scrape_conflict(transport, base_url):
    """Trigger scrape returns 409 when a job is already running."""
    mock_running_job = MagicMock()
    mock_running_job.job_id = "existing-job-123"
    mock_running_job.status = JobStatus.RUNNING

    mock_find_one = AsyncMock(return_value=mock_running_job)

    with patch("app.routers.scraper.ScrapeJob.find_one", mock_find_one):
        async with AsyncClient(transport=transport, base_url=base_url) as client:
            resp = await client.post("/api/v1/scraper/trigger")

    assert resp.status_code == 409
    body = resp.json()
    assert body["error_code"] == "SCRAPER_JOB_RUNNING"


@pytest.mark.asyncio
async def test_trigger_scrape_with_filters(transport, base_url):
    """Trigger scrape accepts optional filters in body."""
    mock_find_one = AsyncMock(return_value=None)

    mock_job_instance = MagicMock()
    mock_job_instance.insert = AsyncMock(return_value=None)
    mock_job_instance.job_id = "test-job-id"

    with (
        patch("app.routers.scraper.ScrapeJob.find_one", mock_find_one),
        patch("app.routers.scraper.ScrapeJob", return_value=mock_job_instance) as mock_cls,
    ):
        mock_cls.find_one = mock_find_one
        async with AsyncClient(transport=transport, base_url=base_url) as client:
            resp = await client.post(
                "/api/v1/scraper/trigger",
                json={"year": 2024, "month": 6, "category": "Circular"},
            )

    assert resp.status_code == 202
    body = resp.json()
    assert body["status"] == "pending"


# --- GET /api/v1/scraper/status ---


@pytest.mark.asyncio
async def test_scraper_status_with_job(transport, base_url):
    """Status endpoint returns latest job details with last_successful_scrape."""
    now = datetime.now(timezone.utc)

    mock_job = MagicMock()
    mock_job.job_id = "job-456"
    mock_job.status = JobStatus.COMPLETED
    mock_job.documents_discovered = 10
    mock_job.documents_downloaded = 8
    mock_job.documents_skipped = 2
    mock_job.errors_count = 0
    mock_job.started_at = now
    mock_job.completed_at = now

    mock_state = MagicMock()
    mock_state.last_successful_scrape = now

    # Mock find_all which returns a FindMany query object
    mock_find_many = MagicMock()
    mock_find_many.first_or_none = AsyncMock(return_value=mock_job)

    with (
        patch("app.routers.scraper.ScrapeJob.find_all", return_value=mock_find_many),
        patch("app.routers.scraper.ScraperState.find_one", AsyncMock(return_value=mock_state)),
    ):
        async with AsyncClient(transport=transport, base_url=base_url) as client:
            resp = await client.get("/api/v1/scraper/status")

    assert resp.status_code == 200
    body = resp.json()
    assert body["job_id"] == "job-456"
    assert body["status"] == "completed"
    assert body["documents_discovered"] == 10
    assert body["documents_downloaded"] == 8
    assert body["last_successful_scrape"] is not None


@pytest.mark.asyncio
async def test_scraper_status_no_jobs(transport, base_url):
    """Status endpoint returns default when no jobs exist."""
    mock_find_many = MagicMock()
    mock_find_many.first_or_none = AsyncMock(return_value=None)

    with patch("app.routers.scraper.ScrapeJob.find_all", return_value=mock_find_many):
        async with AsyncClient(transport=transport, base_url=base_url) as client:
            resp = await client.get("/api/v1/scraper/status")

    assert resp.status_code == 200
    body = resp.json()
    assert body["job_id"] == "none"
    assert body["status"] == "pending"


# --- GET /api/v1/scraper/history ---


@pytest.mark.asyncio
async def test_scraper_history(transport, base_url):
    """History endpoint returns list of job summaries."""
    now = datetime.now(timezone.utc)

    mock_job_1 = MagicMock()
    mock_job_1.job_id = "job-1"
    mock_job_1.status = JobStatus.COMPLETED
    mock_job_1.documents_discovered = 5
    mock_job_1.documents_downloaded = 5
    mock_job_1.errors_count = 0
    mock_job_1.started_at = now
    mock_job_1.completed_at = now

    mock_job_2 = MagicMock()
    mock_job_2.job_id = "job-2"
    mock_job_2.status = JobStatus.FAILED
    mock_job_2.documents_discovered = 3
    mock_job_2.documents_downloaded = 1
    mock_job_2.errors_count = 2
    mock_job_2.started_at = now
    mock_job_2.completed_at = now

    # Mock find_all which returns a FindMany query object
    mock_find_many = MagicMock()
    mock_find_many.to_list = AsyncMock(return_value=[mock_job_1, mock_job_2])

    with patch("app.routers.scraper.ScrapeJob.find_all", return_value=mock_find_many):
        async with AsyncClient(transport=transport, base_url=base_url) as client:
            resp = await client.get("/api/v1/scraper/history")

    assert resp.status_code == 200
    body = resp.json()
    assert len(body) == 2
    assert body[0]["job_id"] == "job-1"
    assert body[0]["status"] == "completed"
    assert body[1]["job_id"] == "job-2"
    assert body[1]["status"] == "failed"


@pytest.mark.asyncio
async def test_scraper_history_with_limit(transport, base_url):
    """History endpoint accepts limit query parameter."""
    mock_find_many = MagicMock()
    mock_find_many.to_list = AsyncMock(return_value=[])

    with patch("app.routers.scraper.ScrapeJob.find_all", return_value=mock_find_many):
        async with AsyncClient(transport=transport, base_url=base_url) as client:
            resp = await client.get("/api/v1/scraper/history?limit=5")

    assert resp.status_code == 200
    body = resp.json()
    assert body == []


# --- POST /api/v1/scraper/reprocess-failed ---


@pytest.mark.asyncio
async def test_reprocess_failed(transport, base_url):
    """Reprocess-failed endpoint queues failed documents."""
    mock_doc_1 = MagicMock()
    mock_doc_1.document_id = "doc-1"
    mock_doc_1.processing_status = ProcessingStatus.DOWNLOAD_FAILED

    mock_doc_2 = MagicMock()
    mock_doc_2.document_id = "doc-2"
    mock_doc_2.processing_status = ProcessingStatus.EXTRACTION_FAILED

    # Mock the find query chain
    mock_find_query = MagicMock()
    mock_find_query.to_list = AsyncMock(return_value=[mock_doc_1, mock_doc_2])

    with patch(
        "app.routers.scraper.RegulationDocument.find",
        return_value=mock_find_query,
    ):
        async with AsyncClient(transport=transport, base_url=base_url) as client:
            resp = await client.post("/api/v1/scraper/reprocess-failed")

    assert resp.status_code == 202
    body = resp.json()
    assert body["documents_queued"] == 2
    assert "message" in body


@pytest.mark.asyncio
async def test_reprocess_failed_no_documents(transport, base_url):
    """Reprocess-failed returns 0 when no failed documents exist."""
    mock_find_query = MagicMock()
    mock_find_query.to_list = AsyncMock(return_value=[])

    with patch(
        "app.routers.scraper.RegulationDocument.find",
        return_value=mock_find_query,
    ):
        async with AsyncClient(transport=transport, base_url=base_url) as client:
            resp = await client.post("/api/v1/scraper/reprocess-failed")

    assert resp.status_code == 202
    body = resp.json()
    assert body["documents_queued"] == 0
