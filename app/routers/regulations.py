"""Regulations API router — browse, retrieve, download, and reprocess regulation documents."""

import logging
import math
from typing import Optional

from bson import ObjectId
from fastapi import APIRouter, BackgroundTasks, Query
from fastapi.responses import StreamingResponse
from motor.motor_asyncio import AsyncIOMotorGridFSBucket

from app.core.database import get_database
from app.core.exceptions import (
    DocumentNotFoundError,
    DocumentNotProcessedError,
    InvalidParameterError,
)
from app.models.documents import RegulationDocument
from app.models.enums import Category
from app.models.schemas import (
    PaginatedResponse,
    RegulationDetail,
    RegulationSummary,
    ReprocessResponse,
)

logger = logging.getLogger("app.routers.regulations")

router = APIRouter(prefix="/api/v1")


@router.get("/regulations", response_model=PaginatedResponse[RegulationSummary])
async def list_regulations(
    year: Optional[int] = Query(None, description="Filter by publication year"),
    month: Optional[int] = Query(None, description="Filter by publication month"),
    category: Optional[Category] = Query(None, description="Filter by category"),
    department: Optional[str] = Query(None, description="Filter by department"),
    q: Optional[str] = Query(None, description="Atlas Search text query"),
    sort_by: str = Query("date", description="Sort by 'date' or 'relevance'"),
    page: int = Query(1, ge=1, description="Page number"),
    page_size: int = Query(20, ge=1, le=100, description="Results per page"),
) -> PaginatedResponse[RegulationSummary]:
    """Return a paginated list of regulations with optional filters."""
    if sort_by == "relevance" and not q:
        raise InvalidParameterError(
            "Relevance sorting requires a text search query (q parameter)"
        )

    # Build query filter
    query_filter: dict = {}

    if year is not None:
        from datetime import date

        start_date = date(year, month or 1, 1)
        if month:
            # Last day of given month
            if month == 12:
                end_date = date(year + 1, 1, 1)
            else:
                end_date = date(year, month + 1, 1)
        else:
            end_date = date(year + 1, 1, 1)
        query_filter["publication_date"] = {"$gte": start_date, "$lt": end_date}
    elif month is not None:
        # Month without year — not very useful but handle gracefully
        # Skip filtering by month alone since we need a year
        pass

    if category is not None:
        query_filter["category"] = category.value

    if department is not None:
        query_filter["department"] = department

    skip = (page - 1) * page_size

    if q:
        # Use Atlas Search via $text query
        db = get_database()
        collection = db["regulations"]

        # Build an aggregation pipeline with $search for text queries
        search_stage = {
            "$search": {
                "index": "regulations_search_index",
                "text": {
                    "query": q,
                    "path": ["title_english", "title_hindi", "reference_number", "full_text"],
                },
            }
        }

        pipeline: list[dict] = [search_stage]

        # Add match stage for additional filters
        if query_filter:
            pipeline.append({"$match": query_filter})

        # Add score metadata
        pipeline.append(
            {"$addFields": {"search_score": {"$meta": "searchScore"}}}
        )

        # Count total matching documents
        count_pipeline = pipeline.copy()
        count_pipeline.append({"$count": "total"})
        count_result = await collection.aggregate(count_pipeline).to_list(length=1)
        total_count = count_result[0]["total"] if count_result else 0

        # Sort
        if sort_by == "relevance":
            pipeline.append({"$sort": {"search_score": -1}})
        else:
            pipeline.append({"$sort": {"publication_date": -1}})

        # Pagination
        pipeline.append({"$skip": skip})
        pipeline.append({"$limit": page_size})

        results = await collection.aggregate(pipeline).to_list(length=page_size)

        data = [
            RegulationSummary(
                document_id=doc["document_id"],
                title_english=doc["title_english"],
                title_hindi=doc.get("title_hindi"),
                category=doc["category"],
                publication_date=doc["publication_date"],
                reference_number=doc.get("reference_number"),
                department=doc.get("department"),
                applicability=doc.get("applicability"),
                language=doc.get("language"),
                processing_status=doc["processing_status"],
            )
            for doc in results
        ]
    else:
        # Standard Beanie query without text search
        find_query = RegulationDocument.find(query_filter)

        total_count = await find_query.count()

        # Sort by publication_date descending (default)
        find_query = find_query.sort("-publication_date")

        # Apply pagination
        results = await find_query.skip(skip).limit(page_size).to_list()

        data = [
            RegulationSummary(
                document_id=doc.document_id,
                title_english=doc.title_english,
                title_hindi=doc.title_hindi,
                category=doc.category,
                publication_date=doc.publication_date,
                reference_number=doc.reference_number,
                department=doc.department,
                applicability=doc.applicability,
                language=doc.language,
                processing_status=doc.processing_status,
                pdf_url=doc.pdf_url,
                line_of_business=doc.line_of_business,
                summary=doc.summary,
                enriched=doc.enriched,
            )
            for doc in results
        ]

    total_pages = math.ceil(total_count / page_size) if total_count > 0 else 0

    return PaginatedResponse(
        data=data,
        page=page,
        page_size=page_size,
        total_count=total_count,
        total_pages=total_pages,
    )


@router.get("/regulations/{id}", response_model=RegulationDetail)
async def get_regulation(id: str) -> RegulationDetail:
    """Return the full detail view of a single regulation document."""
    doc = await RegulationDocument.find_one({"document_id": id})
    if doc is None:
        raise DocumentNotFoundError(f"Regulation with document_id '{id}' not found")

    return RegulationDetail(
        document_id=doc.document_id,
        title_english=doc.title_english,
        title_hindi=doc.title_hindi,
        category=doc.category,
        publication_date=doc.publication_date,
        reference_number=doc.reference_number,
        pdf_url=doc.pdf_url,
        department=doc.department,
        applicability=doc.applicability,
        language=doc.language,
        processing_status=doc.processing_status,
        full_text=doc.full_text,
        page_count=doc.page_count,
        created_at=doc.created_at,
        updated_at=doc.updated_at,
        regulator=doc.regulator,
        date_of_applicability=doc.date_of_applicability,
        line_of_business=doc.line_of_business,
        applicability_entities=doc.applicability_entities,
        action_items=doc.action_items,
        repealed=doc.repealed,
        repealed_by=doc.repealed_by,
        repeals_regulation=doc.repeals_regulation,
        summary=doc.summary,
        enriched=doc.enriched,
    )


@router.get("/regulations/{id}/download")
async def download_pdf(id: str) -> StreamingResponse:
    """Stream the original PDF binary from GridFS."""
    doc = await RegulationDocument.find_one({"document_id": id})
    if doc is None:
        raise DocumentNotFoundError(f"Regulation with document_id '{id}' not found")

    if not doc.gridfs_file_id:
        raise DocumentNotFoundError("No stored PDF available for this document")

    db = get_database()
    fs = AsyncIOMotorGridFSBucket(db)

    grid_out = await fs.open_download_stream(ObjectId(doc.gridfs_file_id))

    async def stream_file():
        while True:
            chunk = await grid_out.read(64 * 1024)  # Read 64KB at a time
            if not chunk:
                break
            yield chunk

    filename = f"{doc.document_id}.pdf"
    return StreamingResponse(
        stream_file(),
        media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="{filename}"'},
    )


@router.post("/regulations/{id}/reprocess", status_code=202, response_model=ReprocessResponse)
async def reprocess_document(
    id: str, background_tasks: BackgroundTasks
) -> ReprocessResponse:
    """Trigger reprocessing of a single document (re-download, extract, chunk)."""
    doc = await RegulationDocument.find_one({"document_id": id})
    if doc is None:
        raise DocumentNotFoundError(f"Regulation with document_id '{id}' not found")

    if not doc.pdf_url:
        raise DocumentNotProcessedError(
            "Cannot reprocess document: no source PDF URL available"
        )

    background_tasks.add_task(_reprocess_document_task, doc)

    return ReprocessResponse(
        document_id=doc.document_id,
        status="reprocessing",
        message=f"Document '{doc.document_id}' has been queued for reprocessing",
    )


async def _reprocess_document_task(doc: RegulationDocument) -> None:
    """Background task: re-download PDF, extract text, and chunk."""
    try:
        from app.services.scraper import ScraperService

        scraper = ScraperService()
        await scraper._process_document(doc)
        logger.info("Reprocessing completed for document %s", doc.document_id)
    except Exception:
        logger.exception(
            "Reprocessing failed for document %s", doc.document_id
        )
