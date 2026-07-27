"""Tests for AgentService summarize() and compare() methods."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.core.exceptions import DocumentNotFoundError, DocumentNotProcessedError
from app.models.enums import Language, ProcessingStatus
from app.models.schemas import StructuredComparison, StructuredSummary
from app.services.agent import AgentService


# --- Parsing helper tests (synchronous) ---


class TestParseSummaryResponse:
    """Tests for _parse_summary_response."""

    def setup_method(self):
        """Create AgentService with mocked settings."""
        with patch("app.services.agent.get_settings") as mock_settings:
            mock_settings.return_value = MagicMock(
                DEEPSEEK_API_KEY="test-key",
                LLM_BASE_URL="http://localhost",
                LLM_MODEL="test-model",
                SIMILARITY_THRESHOLD=0.5,
                TOP_K=10,
            )
            self.service = AgentService()

    def test_parses_all_sections(self):
        """Parses all four sections from a well-formatted response."""
        response = (
            "1. Key Provisions\n"
            "This regulation establishes capital requirements.\n\n"
            "2. Applicability\n"
            "Applies to all life insurance companies.\n\n"
            "3. Effective Date\n"
            "April 1, 2024.\n\n"
            "4. Compliance Requirements\n"
            "Companies must submit reports quarterly."
        )
        result = self.service._parse_summary_response(response)

        assert isinstance(result, StructuredSummary)
        assert "capital requirements" in result.key_provisions
        assert "life insurance" in result.applicability
        assert "April 1, 2024" in result.effective_date
        assert "quarterly" in result.compliance_requirements

    def test_missing_optional_sections(self):
        """Sets missing optional sections to None."""
        response = (
            "1. Key Provisions\n"
            "This regulation covers premium calculations.\n"
        )
        result = self.service._parse_summary_response(response)

        assert "premium calculations" in result.key_provisions
        assert result.applicability is None
        assert result.effective_date is None
        assert result.compliance_requirements is None

    def test_fallback_when_no_sections_found(self):
        """Uses full response as key_provisions when no headers found."""
        response = "This is just plain text without section headers."
        result = self.service._parse_summary_response(response)

        assert result.key_provisions == response
        assert result.applicability is None
        assert result.effective_date is None
        assert result.compliance_requirements is None

    def test_handles_bold_markdown_headers(self):
        """Parses sections with markdown bold headers."""
        response = (
            "1. **Key Provisions**\n"
            "Establishes new solvency margins.\n\n"
            "2. **Applicability**\n"
            "Non-life insurers only.\n"
        )
        result = self.service._parse_summary_response(response)

        assert "solvency margins" in result.key_provisions
        assert "Non-life insurers" in result.applicability


class TestParseComparisonResponse:
    """Tests for _parse_comparison_response."""

    def setup_method(self):
        """Create AgentService with mocked settings."""
        with patch("app.services.agent.get_settings") as mock_settings:
            mock_settings.return_value = MagicMock(
                DEEPSEEK_API_KEY="test-key",
                LLM_BASE_URL="http://localhost",
                LLM_MODEL="test-model",
                SIMILARITY_THRESHOLD=0.5,
                TOP_K=10,
            )
            self.service = AgentService()

    def test_parses_all_sections(self):
        """Parses all four comparison sections."""
        response = (
            "1. Common Provisions\n"
            "Both require quarterly reporting.\n\n"
            "2. Differences\n"
            "Doc 1 requires monthly filing; Doc 2 is quarterly.\n\n"
            "3. Superseded Clauses\n"
            "Clause 5.2 of the older circular is superseded.\n\n"
            "4. Effective Date Changes\n"
            "Changed from Jan 2023 to Apr 2024."
        )
        result = self.service._parse_comparison_response(response)

        assert isinstance(result, StructuredComparison)
        assert "quarterly reporting" in result.common_provisions
        assert "monthly filing" in result.differences
        assert "Clause 5.2" in result.superseded_clauses
        assert "Apr 2024" in result.effective_date_changes

    def test_missing_optional_sections(self):
        """Sets missing optional sections to None."""
        response = (
            "1. Common Provisions\n"
            "Both require capital adequacy.\n\n"
            "2. Differences\n"
            "Different thresholds apply.\n"
        )
        result = self.service._parse_comparison_response(response)

        assert "capital adequacy" in result.common_provisions
        assert "thresholds" in result.differences
        assert result.superseded_clauses is None
        assert result.effective_date_changes is None

    def test_fallback_when_no_sections_found(self):
        """Uses full response as common_provisions when no headers found."""
        response = "Plain comparison text without structure."
        result = self.service._parse_comparison_response(response)

        assert result.common_provisions == response
        assert result.differences == ""
        assert result.superseded_clauses is None
        assert result.effective_date_changes is None


# --- Async method tests ---


@pytest.mark.asyncio
async def test_summarize_document_not_found():
    """summarize() raises DocumentNotFoundError for nonexistent document."""
    with patch("app.services.agent.get_settings") as mock_settings:
        mock_settings.return_value = MagicMock(
            DEEPSEEK_API_KEY="test-key",
            LLM_BASE_URL="http://localhost",
            LLM_MODEL="test-model",
            SIMILARITY_THRESHOLD=0.5,
            TOP_K=10,
        )
        service = AgentService()

    with patch(
        "app.services.agent.RegulationDocument.find_one",
        new_callable=AsyncMock,
        return_value=None,
    ):
        with pytest.raises(DocumentNotFoundError) as exc_info:
            await service.summarize("nonexistent-id")
        assert "nonexistent-id" in str(exc_info.value.detail)


@pytest.mark.asyncio
async def test_summarize_document_not_processed():
    """summarize() raises DocumentNotProcessedError for unprocessed document."""
    with patch("app.services.agent.get_settings") as mock_settings:
        mock_settings.return_value = MagicMock(
            DEEPSEEK_API_KEY="test-key",
            LLM_BASE_URL="http://localhost",
            LLM_MODEL="test-model",
            SIMILARITY_THRESHOLD=0.5,
            TOP_K=10,
        )
        service = AgentService()

    mock_doc = MagicMock()
    mock_doc.document_id = "test-doc"
    mock_doc.processing_status = ProcessingStatus.PENDING

    with patch(
        "app.services.agent.RegulationDocument.find_one",
        new_callable=AsyncMock,
        return_value=mock_doc,
    ):
        with pytest.raises(DocumentNotProcessedError) as exc_info:
            await service.summarize("test-doc")
        assert "test-doc" in str(exc_info.value.detail)


@pytest.mark.asyncio
async def test_compare_first_document_not_found():
    """compare() raises DocumentNotFoundError when first doc is missing."""
    with patch("app.services.agent.get_settings") as mock_settings:
        mock_settings.return_value = MagicMock(
            DEEPSEEK_API_KEY="test-key",
            LLM_BASE_URL="http://localhost",
            LLM_MODEL="test-model",
            SIMILARITY_THRESHOLD=0.5,
            TOP_K=10,
        )
        service = AgentService()

    with patch(
        "app.services.agent.RegulationDocument.find_one",
        new_callable=AsyncMock,
        return_value=None,
    ):
        with pytest.raises(DocumentNotFoundError) as exc_info:
            await service.compare("missing-doc-1", "doc-2")
        assert "missing-doc-1" in str(exc_info.value.detail)


@pytest.mark.asyncio
async def test_compare_second_document_not_found():
    """compare() raises DocumentNotFoundError when second doc is missing."""
    with patch("app.services.agent.get_settings") as mock_settings:
        mock_settings.return_value = MagicMock(
            DEEPSEEK_API_KEY="test-key",
            LLM_BASE_URL="http://localhost",
            LLM_MODEL="test-model",
            SIMILARITY_THRESHOLD=0.5,
            TOP_K=10,
        )
        service = AgentService()

    mock_doc1 = MagicMock()
    mock_doc1.document_id = "doc-1"
    mock_doc1.processing_status = ProcessingStatus.CHUNKED

    async def find_one_side_effect(query):
        # Return doc1 on first call, None on second
        if hasattr(find_one_side_effect, "_called"):
            return None
        find_one_side_effect._called = True
        return mock_doc1

    with patch(
        "app.services.agent.RegulationDocument.find_one",
        new_callable=AsyncMock,
        side_effect=find_one_side_effect,
    ):
        with pytest.raises(DocumentNotFoundError) as exc_info:
            await service.compare("doc-1", "missing-doc-2")
        assert "missing-doc-2" in str(exc_info.value.detail)


@pytest.mark.asyncio
async def test_compare_document_not_processed():
    """compare() raises DocumentNotProcessedError for unprocessed document."""
    with patch("app.services.agent.get_settings") as mock_settings:
        mock_settings.return_value = MagicMock(
            DEEPSEEK_API_KEY="test-key",
            LLM_BASE_URL="http://localhost",
            LLM_MODEL="test-model",
            SIMILARITY_THRESHOLD=0.5,
            TOP_K=10,
        )
        service = AgentService()

    mock_doc1 = MagicMock()
    mock_doc1.document_id = "doc-1"
    mock_doc1.processing_status = ProcessingStatus.CHUNKED

    mock_doc2 = MagicMock()
    mock_doc2.document_id = "doc-2"
    mock_doc2.processing_status = ProcessingStatus.DOWNLOADED

    call_count = 0

    async def find_one_side_effect(query):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return mock_doc1
        return mock_doc2

    with patch(
        "app.services.agent.RegulationDocument.find_one",
        new_callable=AsyncMock,
        side_effect=find_one_side_effect,
    ):
        with pytest.raises(DocumentNotProcessedError) as exc_info:
            await service.compare("doc-1", "doc-2")
        assert "doc-2" in str(exc_info.value.detail)
