"""Agent endpoints for RAG-based question answering, summarization, and comparison."""

import logging

from fastapi import APIRouter

from app.models.schemas import (
    AgentQueryResponse,
    CompareRequest,
    ComparisonResponse,
    QueryRequest,
    SummaryResponse,
)
from app.services.agent import AgentService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/agent", tags=["agent"])


@router.post("/query", response_model=AgentQueryResponse)
async def agent_query(request: QueryRequest) -> AgentQueryResponse:
    """Answer a natural language question about IRDAI regulations using RAG.

    Retrieves relevant regulation chunks via vector search and generates
    an answer using the LLM with retrieved context.
    """
    agent = AgentService()
    return await agent.query(question=request.question, top_k=request.top_k)


@router.post("/summarize/{id}", response_model=SummaryResponse)
async def agent_summarize(id: str) -> SummaryResponse:
    """Generate a structured summary of a regulation document.

    Retrieves up to 50 chunks for the specified document and produces a
    summary with key provisions, applicability, effective date, and
    compliance requirements.

    Raises:
        DocumentNotFoundError: 404 if the document does not exist.
        DocumentNotProcessedError: 422 if the document has not been processed.
    """
    agent = AgentService()
    return await agent.summarize(document_id=id.strip())


@router.post("/compare", response_model=ComparisonResponse)
async def agent_compare(request: CompareRequest) -> ComparisonResponse:
    """Compare two regulation documents.

    Retrieves up to 50 chunks per document and produces a structured
    comparison including common provisions, differences, superseded clauses,
    and effective date changes.

    Raises:
        DocumentNotFoundError: 404 if either document does not exist.
        DocumentNotProcessedError: 422 if either document has not been processed.
    """
    agent = AgentService()
    return await agent.compare(
        document_id_1=request.document_id_1,
        document_id_2=request.document_id_2,
    )
