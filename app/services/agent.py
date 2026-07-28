"""Agent service for RAG-based question answering over IRDAI regulations."""

import logging
import re
from datetime import datetime, timedelta, timezone

import openai

from app.core.config import get_settings
from app.core.database import get_database
from app.core.exceptions import (
    DocumentNotFoundError,
    DocumentNotProcessedError,
    LLMTimeoutError,
)
from app.models.documents import RegulationChunk, RegulationDocument, ScraperState
from app.models.enums import Language, ProcessingStatus
from app.models.schemas import (
    AgentQueryResponse,
    ComparisonResponse,
    FreshnessMetadata,
    SourceCitation,
    StructuredComparison,
    StructuredSummary,
    SummaryResponse,
)
from app.prompts.regulation_qa import (
    COMPARE_PROMPT,
    CONTEXT_TEMPLATE,
    SUMMARIZE_PROMPT,
    SYSTEM_PROMPT,
)

logger = logging.getLogger(__name__)


class AgentService:
    """RAG-based AI agent for answering questions about IRDAI regulations."""

    def __init__(self) -> None:
        settings = get_settings()
        self._client = openai.AsyncOpenAI(
            api_key=settings.DEEPSEEK_API_KEY,
            base_url=settings.LLM_BASE_URL,
        )
        self._model = settings.LLM_MODEL
        self._temperature = settings.LLM_TEMPERATURE
        self._similarity_threshold = settings.SIMILARITY_THRESHOLD
        self._default_top_k = settings.TOP_K

    async def query(
        self, question: str, top_k: int = 10
    ) -> AgentQueryResponse:
        """Answer a natural language question using RAG pipeline.

        Detects query language, retrieves relevant chunks via vector search,
        builds a prompt with context, calls the LLM, and returns the answer
        with source citations and freshness metadata.

        Args:
            question: The user's natural language question.
            top_k: Number of top chunks to retrieve.

        Returns:
            AgentQueryResponse with answer, sources, language, and freshness.

        Raises:
            LLMTimeoutError: If the LLM does not respond within 45 seconds.
        """
        # Detect query language
        language = self._detect_query_language(question)

        # Retrieve relevant chunks
        chunks = await self._retrieve_chunks(
            query=question,
            top_k=top_k,
            threshold=self._similarity_threshold,
        )

        # If no relevant chunks found, return early
        if not chunks:
            freshness = await self._get_freshness_metadata()
            return AgentQueryResponse(
                answer="No relevant regulations found for the given query."
                if language == Language.ENGLISH
                else "दिए गए प्रश्न के लिए कोई प्रासंगिक नियम नहीं मिला।",
                sources=[],
                language=language,
                freshness=freshness,
            )

        # Build RAG prompt
        prompt = self._build_query_prompt(question, chunks, language)

        # Call LLM
        answer = await self._call_llm(prompt, question)

        # Extract unique source citations
        sources = await self._extract_source_citations(chunks)

        # Get freshness metadata
        freshness = await self._get_freshness_metadata()

        return AgentQueryResponse(
            answer=answer,
            sources=sources,
            language=language,
            freshness=freshness,
        )

    async def summarize(self, document_id: str) -> SummaryResponse:
        """Generate a structured summary of a regulation document.

        Retrieves up to 50 chunks for the document, builds a summarization
        prompt, calls the LLM, and parses the response into structured sections.

        Args:
            document_id: The IRDAI document ID to summarize.

        Returns:
            SummaryResponse with structured summary and partial_document flag.

        Raises:
            DocumentNotFoundError: If the document does not exist.
            DocumentNotProcessedError: If the document has no extracted text.
            LLMTimeoutError: If the LLM does not respond within 60 seconds.
        """
        # Look up document
        doc = await RegulationDocument.find_one({"document_id": document_id})
        if not doc:
            raise DocumentNotFoundError(
                detail=f"Document not found: {document_id}"
            )

        # Check if document has been processed
        if doc.processing_status not in (
            ProcessingStatus.EXTRACTED,
            ProcessingStatus.CHUNKED,
        ):
            raise DocumentNotProcessedError(
                detail=f"Document '{document_id}' has not completed text extraction"
            )

        # Retrieve chunks ordered by chunk_index, limited to 50
        db = get_database()
        collection = db["regulation_chunks"]
        total_chunks = await collection.count_documents(
            {"document_id": document_id}
        )
        partial_document = total_chunks > 50

        cursor = collection.find(
            {"document_id": document_id}
        ).sort("chunk_index", 1).limit(50)

        chunks = []
        async for chunk_doc in cursor:
            chunks.append(chunk_doc)

        # Build summarization prompt
        chunk_texts = [chunk["chunk_text"] for chunk in chunks]
        context = "\n\n".join(chunk_texts)

        language_name = (
            "Hindi" if doc.language == Language.HINDI else "English"
        )
        system_prompt = SUMMARIZE_PROMPT.format(language=language_name)
        user_content = f"--- Document Text ---\n{context}\n--- End Document Text ---"

        # Call LLM with 60 second timeout (JSON mode)
        response_text = await self._call_llm_with_timeout(
            system_prompt, user_content, timeout=60, json_mode=True
        )

        # Parse JSON response into structured summary
        summary = self._parse_summary_response(response_text)

        return SummaryResponse(
            document_id=document_id,
            title=doc.title_english,
            summary=summary,
            partial_document=partial_document,
        )

    async def compare(
        self, document_id_1: str, document_id_2: str
    ) -> ComparisonResponse:
        """Compare two regulation documents.

        Retrieves up to 50 chunks per document, builds a comparison prompt,
        calls the LLM, and parses the response into structured sections.

        Args:
            document_id_1: The first document ID to compare.
            document_id_2: The second document ID to compare.

        Returns:
            ComparisonResponse with structured comparison and partial_documents list.

        Raises:
            DocumentNotFoundError: If either document does not exist.
            DocumentNotProcessedError: If either document has no extracted text.
            LLMTimeoutError: If the LLM does not respond within 60 seconds.
        """
        # Look up both documents
        doc1 = await RegulationDocument.find_one(
            {"document_id": document_id_1}
        )
        if not doc1:
            raise DocumentNotFoundError(
                detail=f"Document not found: {document_id_1}"
            )

        doc2 = await RegulationDocument.find_one(
            {"document_id": document_id_2}
        )
        if not doc2:
            raise DocumentNotFoundError(
                detail=f"Document not found: {document_id_2}"
            )

        # Check processing status for both
        if doc1.processing_status not in (
            ProcessingStatus.EXTRACTED,
            ProcessingStatus.CHUNKED,
        ):
            raise DocumentNotProcessedError(
                detail=f"Document '{document_id_1}' has not completed text extraction"
            )

        if doc2.processing_status not in (
            ProcessingStatus.EXTRACTED,
            ProcessingStatus.CHUNKED,
        ):
            raise DocumentNotProcessedError(
                detail=f"Document '{document_id_2}' has not completed text extraction"
            )

        # Retrieve chunks for each document (max 50 per document)
        db = get_database()
        collection = db["regulation_chunks"]

        total_chunks_1 = await collection.count_documents(
            {"document_id": document_id_1}
        )
        total_chunks_2 = await collection.count_documents(
            {"document_id": document_id_2}
        )

        partial_documents: list[str] = []
        if total_chunks_1 > 50:
            partial_documents.append(document_id_1)
        if total_chunks_2 > 50:
            partial_documents.append(document_id_2)

        cursor1 = collection.find(
            {"document_id": document_id_1}
        ).sort("chunk_index", 1).limit(50)
        chunks_1 = []
        async for chunk_doc in cursor1:
            chunks_1.append(chunk_doc)

        cursor2 = collection.find(
            {"document_id": document_id_2}
        ).sort("chunk_index", 1).limit(50)
        chunks_2 = []
        async for chunk_doc in cursor2:
            chunks_2.append(chunk_doc)

        # Build comparison prompt
        text_1 = "\n\n".join(chunk["chunk_text"] for chunk in chunks_1)
        text_2 = "\n\n".join(chunk["chunk_text"] for chunk in chunks_2)

        # Determine response language (use doc1's language, default English)
        language_name = "English"
        if doc1.language == Language.HINDI and doc2.language == Language.HINDI:
            language_name = "Hindi"

        system_prompt = COMPARE_PROMPT.format(language=language_name)
        user_content = (
            f"--- Document 1: {doc1.title_english} ---\n{text_1}\n"
            f"--- End Document 1 ---\n\n"
            f"--- Document 2: {doc2.title_english} ---\n{text_2}\n"
            f"--- End Document 2 ---"
        )

        # Call LLM with 60 second timeout (JSON mode)
        response_text = await self._call_llm_with_timeout(
            system_prompt, user_content, timeout=60, json_mode=True
        )

        # Parse JSON response into structured comparison
        comparison = self._parse_comparison_response(response_text)

        return ComparisonResponse(
            document_id_1=document_id_1,
            document_id_2=document_id_2,
            comparison=comparison,
            partial_documents=partial_documents,
        )

    async def _retrieve_chunks(
        self, query: str, top_k: int, threshold: float
    ) -> list[dict]:
        """Retrieve semantically similar chunks via Atlas $vectorSearch.

        Uses MongoDB Atlas $vectorSearch aggregation pipeline. Atlas
        Automated Embedding handles the query text embedding at query-time.

        Args:
            query: The search query text.
            top_k: Maximum number of chunks to return.
            threshold: Minimum similarity score threshold.

        Returns:
            List of matching chunk documents with scores.
        """
        db = get_database()
        collection = db["regulation_chunks"]

        pipeline = [
            {
                "$vectorSearch": {
                    "index": "regulation_chunks_vector_index",
                    "path": "chunk_text",
                    "query": query,
                    "model": "voyage-4",
                    "numCandidates": top_k * 10,
                    "limit": top_k,
                }
            },
            {
                "$addFields": {
                    "score": {"$meta": "vectorSearchScore"}
                }
            },
            {
                "$match": {
                    "score": {"$gte": threshold}
                }
            },
            {
                "$project": {
                    "document_id": 1,
                    "chunk_text": 1,
                    "chunk_index": 1,
                    "language": 1,
                    "score": 1,
                }
            },
        ]

        results = []
        async for doc in collection.aggregate(pipeline):
            results.append(doc)

        logger.info(
            "Vector search retrieved %d chunks above threshold %.2f for query",
            len(results),
            threshold,
        )
        return results

    def _detect_query_language(self, text: str) -> Language:
        """Detect query language using Devanagari character percentage.

        Same logic as ParserService.detect_language with additional rules:
        - If text has fewer than 10 characters, default to English.
        - If Devanagari percentage is between 5% and 30%, default to English
          (ambiguous range).

        Args:
            text: The query text to analyze.

        Returns:
            Detected Language enum value.
        """
        non_whitespace = "".join(text.split())

        # Short text defaults to English
        if len(non_whitespace) < 10:
            return Language.ENGLISH

        devanagari_count = sum(
            1 for ch in non_whitespace if "\u0900" <= ch <= "\u097f"
        )
        percentage = devanagari_count / len(non_whitespace)

        if percentage > 0.30:
            return Language.HINDI
        elif percentage < 0.05:
            return Language.ENGLISH
        else:
            # Ambiguous range (5-30%): default to English
            return Language.ENGLISH

    def _build_query_prompt(
        self,
        question: str,
        chunks: list[dict],
        language: Language,
    ) -> str:
        """Construct RAG prompt with retrieved context and language instruction.

        Args:
            question: The user's question.
            chunks: Retrieved chunk documents.
            language: Detected language for response.

        Returns:
            The formatted system prompt string.
        """
        # Join chunk texts with separators
        chunk_texts = []
        for chunk in chunks:
            chunk_texts.append(chunk["chunk_text"])
        context = "\n\n---\n\n".join(chunk_texts)

        # Format context template
        context_block = CONTEXT_TEMPLATE.format(context=context)

        # Determine language instruction
        language_name = "Hindi" if language == Language.HINDI else "English"

        # Format system prompt with language
        system_prompt = SYSTEM_PROMPT.format(language=language_name)

        return f"{system_prompt}\n\n{context_block}"

    async def _call_llm(self, system_prompt: str, user_question: str) -> str:
        """Call DeepSeek-V4 via OpenAI-compatible API.

        Args:
            system_prompt: The system prompt with context.
            user_question: The user's original question.

        Returns:
            The LLM-generated answer text.

        Raises:
            LLMTimeoutError: If the request times out after 45 seconds.
        """
        try:
            response = await self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_question},
                ],
                temperature=self._temperature,
                timeout=45,
            )
            return response.choices[0].message.content or ""
        except openai.APITimeoutError as e:
            logger.error("LLM request timed out: %s", e)
            raise LLMTimeoutError(
                detail="LLM request timed out after 45 seconds"
            ) from e

    async def _extract_source_citations(
        self, chunks: list[dict]
    ) -> list[SourceCitation]:
        """Extract unique source citations from retrieved chunks.

        Queries the regulations collection to get title and reference_number
        for each unique document_id found in the chunks.

        Args:
            chunks: List of retrieved chunk documents.

        Returns:
            List of SourceCitation objects (one per unique source document).
        """
        # Collect unique document IDs
        unique_doc_ids: list[str] = []
        seen: set[str] = set()
        for chunk in chunks:
            doc_id = chunk["document_id"]
            if doc_id not in seen:
                seen.add(doc_id)
                unique_doc_ids.append(doc_id)

        # Query regulation documents for metadata
        citations = []
        for doc_id in unique_doc_ids:
            doc = await RegulationDocument.find_one(
                RegulationDocument.document_id == doc_id
            )
            if doc:
                citations.append(
                    SourceCitation(
                        document_id=doc.document_id,
                        title=doc.title_english,
                        reference_number=doc.reference_number,
                        pdf_url=doc.pdf_url,
                    )
                )
            else:
                # Fallback if document not found (shouldn't happen normally)
                citations.append(
                    SourceCitation(
                        document_id=doc_id,
                        title="Unknown",
                        reference_number=None,
                        pdf_url=None,
                    )
                )

        return citations

    async def _get_freshness_metadata(self) -> FreshnessMetadata:
        """Get data freshness metadata from ScraperState.

        Queries the ScraperState singleton for last_successful_scrape and
        total_documents. Sets a stale_warning if the last successful scrape
        was more than 48 hours ago.

        Returns:
            FreshnessMetadata with scrape timestamp, doc count, and optional warning.
        """
        state = await ScraperState.find_one()

        if state is None:
            return FreshnessMetadata(
                last_successful_scrape=None,
                total_documents=0,
                stale_warning="No scrape has been completed yet.",
            )

        stale_warning = None
        if state.last_successful_scrape:
            # Ensure timezone-aware comparison
            last_scrape = state.last_successful_scrape
            if last_scrape.tzinfo is None:
                last_scrape = last_scrape.replace(tzinfo=timezone.utc)

            threshold = datetime.now(timezone.utc) - timedelta(hours=48)
            if last_scrape < threshold:
                stale_warning = (
                    "Regulation data may not be current. "
                    "Last successful scrape was more than 48 hours ago."
                )
        else:
            stale_warning = "No successful scrape has been completed yet."

        return FreshnessMetadata(
            last_successful_scrape=state.last_successful_scrape,
            total_documents=state.total_documents,
            stale_warning=stale_warning,
        )

    async def _call_llm_with_timeout(
        self, system_prompt: str, user_content: str, timeout: int = 60,
        json_mode: bool = False
    ) -> str:
        """Call DeepSeek-V4 via OpenAI-compatible API with configurable timeout.

        Args:
            system_prompt: The system prompt with instructions.
            user_content: The user content (document text).
            timeout: Timeout in seconds for the LLM request.
            json_mode: If True, request JSON output format.

        Returns:
            The LLM-generated response text.

        Raises:
            LLMTimeoutError: If the request times out.
        """
        try:
            kwargs = {
                "model": self._model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
                "temperature": self._temperature,
                "timeout": timeout,
            }
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}

            response = await self._client.chat.completions.create(**kwargs)
            return response.choices[0].message.content or ""
        except openai.APITimeoutError as e:
            logger.error("LLM request timed out after %d seconds: %s", timeout, e)
            raise LLMTimeoutError(
                detail=f"LLM request timed out after {timeout} seconds"
            ) from e

    def _parse_summary_response(self, response_text: str) -> StructuredSummary:
        """Parse LLM JSON response into a StructuredSummary.

        Args:
            response_text: Raw LLM response text (should be JSON).

        Returns:
            StructuredSummary with parsed fields.
        """
        import json

        try:
            data = json.loads(response_text)
            return StructuredSummary(
                key_provisions=data.get("key_provisions") or response_text.strip(),
                applicability=data.get("applicability"),
                effective_date=data.get("effective_date"),
                compliance_requirements=data.get("compliance_requirements"),
            )
        except (json.JSONDecodeError, TypeError):
            # Fallback: use regex parsing if JSON fails
            key_provisions = self._extract_section(response_text, r"Key\s*Provisions")
            applicability = self._extract_section(response_text, r"Applicability")
            effective_date = self._extract_section(response_text, r"Effective\s*Date")
            compliance_requirements = self._extract_section(response_text, r"Compliance\s*Requirements")

            if not key_provisions:
                key_provisions = response_text.strip()

            return StructuredSummary(
                key_provisions=key_provisions,
                applicability=applicability or None,
                effective_date=effective_date or None,
                compliance_requirements=compliance_requirements or None,
            )

    def _parse_comparison_response(self, response_text: str) -> StructuredComparison:
        """Parse LLM JSON response into a StructuredComparison.

        Args:
            response_text: Raw LLM response text (should be JSON).

        Returns:
            StructuredComparison with parsed fields.
        """
        import json

        try:
            data = json.loads(response_text)
            return StructuredComparison(
                common_provisions=data.get("common_provisions") or "",
                differences=data.get("differences") or "",
                superseded_clauses=data.get("superseded_clauses"),
                effective_date_changes=data.get("effective_date_changes"),
            )
        except (json.JSONDecodeError, TypeError):
            # Fallback: use regex parsing if JSON fails
            common_provisions = self._extract_section(response_text, r"Common\s*Provisions")
            differences = self._extract_section(response_text, r"Differences")
            superseded_clauses = self._extract_section(response_text, r"Superseded\s*Clauses")
            effective_date_changes = self._extract_section(response_text, r"Effective\s*Date\s*Changes")

            if not common_provisions:
                common_provisions = response_text.strip()
            if not differences:
                differences = ""

            return StructuredComparison(
                common_provisions=common_provisions,
                differences=differences,
                superseded_clauses=superseded_clauses or None,
                effective_date_changes=effective_date_changes or None,
            )

    def _extract_section(self, text: str, header_pattern: str) -> str | None:
        """Extract a section from text by looking for a header pattern.

        Finds content between the specified header and the next numbered
        section header (e.g., "1.", "2.", "3.", "4.") or end of text.

        Args:
            text: The full response text to search.
            header_pattern: Regex pattern for the section header.

        Returns:
            The section content stripped of whitespace, or None if not found.
        """
        # Look for the header with optional numbering prefix (e.g., "1. Key Provisions")
        pattern = rf"(?:^|\n)\s*(?:\d+[\.\)]\s*)?(?:\*\*)?{header_pattern}(?:\*\*)?[\s:]*(?:\n|$)"
        match = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
        if not match:
            return None

        # Get text after the header
        start = match.end()

        # Find the next section header (numbered header pattern)
        next_header = re.search(
            r"\n\s*\d+[\.\)]\s*(?:\*\*)?(?:Key\s*Provisions|Applicability|Effective\s*Date|Compliance\s*Requirements|Common\s*Provisions|Differences|Superseded\s*Clauses|Effective\s*Date\s*Changes)",
            text[start:],
            re.IGNORECASE,
        )

        if next_header:
            content = text[start : start + next_header.start()]
        else:
            content = text[start:]

        content = content.strip()
        return content if content else None
