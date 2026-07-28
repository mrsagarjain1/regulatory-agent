"""Unit tests for the regulations router endpoints."""

import math
from datetime import date, datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app
from app.models.documents import RegulationDocument
from app.models.enums import Category, Language, ProcessingStatus


def _make_regulation_doc(
    document_id: str = "IRDAI-001",
    title_english: str = "Test Circular",
    category: Category = Category.CIRCULAR,
    publication_date: date = date(2024, 6, 15),
    processing_status: ProcessingStatus = ProcessingStatus.CHUNKED,
    pdf_url: str | None = "https://irdai.gov.in/test.pdf",
    gridfs_file_id: str | None = "507f1f77bcf86cd799439011",
    full_text: str | None = "Full text content here.",
) -> MagicMock:
    """Create a mock RegulationDocument."""
    doc = MagicMock(spec=RegulationDocument)
    doc.document_id = document_id
    doc.title_english = title_english
    doc.title_hindi = None
    doc.category = category
    doc.publication_date = publication_date
    doc.reference_number = "IRDAI/CIR/2024/001"
    doc.pdf_url = pdf_url
    doc.department = "Life Insurance"
    doc.applicability = None
    doc.language = Language.ENGLISH
    doc.processing_status = processing_status
    doc.full_text = full_text
    doc.gridfs_file_id = gridfs_file_id
    doc.page_count = 5
    doc.created_at = datetime(2024, 6, 15, 10, 0, 0, tzinfo=timezone.utc)
    doc.updated_at = datetime(2024, 6, 15, 10, 0, 0, tzinfo=timezone.utc)
    # Enrichment fields
    doc.line_of_business = []
    doc.summary = None
    doc.enriched = False
    doc.regulator = "IRDAI"
    doc.date_of_applicability = None
    doc.applicability_entities = None
    doc.action_items = []
    doc.repealed = False
    doc.repealed_by = None
    doc.repeals_regulation = None
    return doc


@pytest.fixture
def async_client():
    """Create an async HTTP test client."""
    transport = ASGITransport(app=app, raise_app_exceptions=False)
    return AsyncClient(transport=transport, base_url="http://test")


@pytest.mark.asyncio
async def test_list_regulations_defaults(async_client):
    """GET /api/v1/regulations returns paginated results with defaults."""
    mock_docs = [_make_regulation_doc(document_id=f"IRDAI-{i:03d}") for i in range(3)]

    mock_find = MagicMock()
    mock_find.count = AsyncMock(return_value=3)
    mock_find.sort = MagicMock(return_value=mock_find)
    mock_find.skip = MagicMock(return_value=mock_find)
    mock_find.limit = MagicMock(return_value=mock_find)
    mock_find.to_list = AsyncMock(return_value=mock_docs)

    with patch.object(RegulationDocument, "find", return_value=mock_find):
        async with async_client as client:
            resp = await client.get("/api/v1/regulations")

    assert resp.status_code == 200
    body = resp.json()
    assert body["page"] == 1
    assert body["page_size"] == 20
    assert body["total_count"] == 3
    assert body["total_pages"] == 1
    assert len(body["data"]) == 3


@pytest.mark.asyncio
async def test_list_regulations_pagination_metadata(async_client):
    """Pagination metadata uses math.ceil for total_pages."""
    mock_find = MagicMock()
    mock_find.count = AsyncMock(return_value=45)
    mock_find.sort = MagicMock(return_value=mock_find)
    mock_find.skip = MagicMock(return_value=mock_find)
    mock_find.limit = MagicMock(return_value=mock_find)
    mock_find.to_list = AsyncMock(return_value=[])

    with patch.object(RegulationDocument, "find", return_value=mock_find):
        async with async_client as client:
            resp = await client.get("/api/v1/regulations?page=2&page_size=10")

    assert resp.status_code == 200
    body = resp.json()
    assert body["total_count"] == 45
    assert body["total_pages"] == math.ceil(45 / 10)
    assert body["page"] == 2
    assert body["page_size"] == 10


@pytest.mark.asyncio
async def test_list_regulations_relevance_without_query(async_client):
    """sort_by=relevance without q returns HTTP 400."""
    async with async_client as client:
        resp = await client.get("/api/v1/regulations?sort_by=relevance")

    assert resp.status_code == 400
    body = resp.json()
    assert body["error_code"] == "INVALID_PARAMETER"
    assert "relevance" in body["detail"].lower() or "text search" in body["detail"].lower()


@pytest.mark.asyncio
async def test_get_regulation_found(async_client):
    """GET /api/v1/regulations/{id} returns document detail."""
    mock_doc = _make_regulation_doc()

    with patch.object(RegulationDocument, "find_one", new_callable=AsyncMock, return_value=mock_doc):
        async with async_client as client:
            resp = await client.get("/api/v1/regulations/IRDAI-001")

    assert resp.status_code == 200
    body = resp.json()
    assert body["document_id"] == "IRDAI-001"
    assert body["title_english"] == "Test Circular"
    assert body["full_text"] == "Full text content here."
    assert body["page_count"] == 5


@pytest.mark.asyncio
async def test_get_regulation_not_found(async_client):
    """GET /api/v1/regulations/{id} returns 404 when document not found."""
    with patch.object(RegulationDocument, "find_one", new_callable=AsyncMock, return_value=None):
        async with async_client as client:
            resp = await client.get("/api/v1/regulations/NONEXIST")

    assert resp.status_code == 404
    body = resp.json()
    assert body["error_code"] == "DOCUMENT_NOT_FOUND"


@pytest.mark.asyncio
async def test_download_pdf_not_found(async_client):
    """GET /api/v1/regulations/{id}/download returns 404 when document not found."""
    with patch.object(RegulationDocument, "find_one", new_callable=AsyncMock, return_value=None):
        async with async_client as client:
            resp = await client.get("/api/v1/regulations/NONEXIST/download")

    assert resp.status_code == 404
    body = resp.json()
    assert body["error_code"] == "DOCUMENT_NOT_FOUND"


@pytest.mark.asyncio
async def test_download_pdf_no_gridfs(async_client):
    """GET /api/v1/regulations/{id}/download returns 404 when no stored PDF."""
    mock_doc = _make_regulation_doc(gridfs_file_id=None)

    with patch.object(RegulationDocument, "find_one", new_callable=AsyncMock, return_value=mock_doc):
        async with async_client as client:
            resp = await client.get("/api/v1/regulations/IRDAI-001/download")

    assert resp.status_code == 404
    body = resp.json()
    assert body["error_code"] == "DOCUMENT_NOT_FOUND"


@pytest.mark.asyncio
async def test_download_pdf_streams_content(async_client):
    """GET /api/v1/regulations/{id}/download streams PDF from GridFS."""
    mock_doc = _make_regulation_doc()
    pdf_content = b"%PDF-1.4 fake content"

    mock_grid_out = AsyncMock()
    mock_grid_out.read = AsyncMock(side_effect=[pdf_content, b""])

    mock_fs = AsyncMock()
    mock_fs.open_download_stream = AsyncMock(return_value=mock_grid_out)

    with (
        patch.object(RegulationDocument, "find_one", new_callable=AsyncMock, return_value=mock_doc),
        patch("app.routers.regulations.AsyncIOMotorGridFSBucket", return_value=mock_fs),
        patch("app.routers.regulations.get_database") as mock_get_db,
    ):
        mock_get_db.return_value = MagicMock()
        async with async_client as client:
            resp = await client.get("/api/v1/regulations/IRDAI-001/download")

    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/pdf"
    assert pdf_content in resp.content


@pytest.mark.asyncio
async def test_reprocess_document_not_found(async_client):
    """POST /api/v1/regulations/{id}/reprocess returns 404 when document not found."""
    with patch.object(RegulationDocument, "find_one", new_callable=AsyncMock, return_value=None):
        async with async_client as client:
            resp = await client.post("/api/v1/regulations/NONEXIST/reprocess")

    assert resp.status_code == 404
    body = resp.json()
    assert body["error_code"] == "DOCUMENT_NOT_FOUND"


@pytest.mark.asyncio
async def test_reprocess_document_no_pdf_url(async_client):
    """POST /api/v1/regulations/{id}/reprocess returns 422 when no pdf_url."""
    mock_doc = _make_regulation_doc(pdf_url=None)

    with patch.object(RegulationDocument, "find_one", new_callable=AsyncMock, return_value=mock_doc):
        async with async_client as client:
            resp = await client.post("/api/v1/regulations/IRDAI-001/reprocess")

    assert resp.status_code == 422
    body = resp.json()
    assert body["error_code"] == "DOCUMENT_NOT_PROCESSED"


@pytest.mark.asyncio
async def test_reprocess_document_success(async_client):
    """POST /api/v1/regulations/{id}/reprocess returns 202 when valid."""
    mock_doc = _make_regulation_doc()

    with patch.object(RegulationDocument, "find_one", new_callable=AsyncMock, return_value=mock_doc):
        async with async_client as client:
            resp = await client.post("/api/v1/regulations/IRDAI-001/reprocess")

    assert resp.status_code == 202
    body = resp.json()
    assert body["document_id"] == "IRDAI-001"
    assert body["status"] == "reprocessing"


@pytest.mark.asyncio
async def test_list_regulations_with_category_filter(async_client):
    """GET /api/v1/regulations with category filter passes it to query."""
    mock_find = MagicMock()
    mock_find.count = AsyncMock(return_value=0)
    mock_find.sort = MagicMock(return_value=mock_find)
    mock_find.skip = MagicMock(return_value=mock_find)
    mock_find.limit = MagicMock(return_value=mock_find)
    mock_find.to_list = AsyncMock(return_value=[])

    with patch.object(RegulationDocument, "find", return_value=mock_find) as mock_find_cls:
        async with async_client as client:
            resp = await client.get("/api/v1/regulations?category=Circular")

    assert resp.status_code == 200
    # Verify the filter was passed
    call_args = mock_find_cls.call_args[0][0]
    assert call_args["category"] == "Circular"
