"""Tests for the ParserService."""

import pytest

from app.models.enums import Language
from app.services.parser import ParserService


@pytest.fixture
def parser_service() -> ParserService:
    """Create a ParserService instance for testing."""
    return ParserService()


class TestNeedsOcrFallback:
    """Tests for ParserService._needs_ocr_fallback."""

    def test_returns_true_when_avg_chars_below_threshold(self, parser_service: ParserService):
        # 40 chars across 1 page → avg 40 < 50
        text = "a" * 40
        assert parser_service._needs_ocr_fallback(text, 1) is True

    def test_returns_false_when_avg_chars_above_threshold(self, parser_service: ParserService):
        # 100 chars across 1 page → avg 100 >= 50
        text = "a" * 100
        assert parser_service._needs_ocr_fallback(text, 1) is False

    def test_returns_true_for_empty_text(self, parser_service: ParserService):
        assert parser_service._needs_ocr_fallback("", 5) is True

    def test_returns_false_at_exact_threshold(self, parser_service: ParserService):
        # 50 chars across 1 page → avg = 50, not < 50
        text = "a" * 50
        assert parser_service._needs_ocr_fallback(text, 1) is False

    def test_handles_zero_page_count(self, parser_service: ParserService):
        # max(0, 1) = 1 → 30/1 = 30 < 50
        text = "a" * 30
        assert parser_service._needs_ocr_fallback(text, 0) is True

    def test_multi_page_sparse_text(self, parser_service: ParserService):
        # 100 chars across 10 pages → avg 10 < 50
        text = "a" * 100
        assert parser_service._needs_ocr_fallback(text, 10) is True

    def test_multi_page_dense_text(self, parser_service: ParserService):
        # 5000 chars across 10 pages → avg 500 >= 50
        text = "a" * 5000
        assert parser_service._needs_ocr_fallback(text, 10) is False


class TestDetectLanguage:
    """Tests for ParserService.detect_language."""

    def test_empty_text_returns_english(self, parser_service: ParserService):
        assert parser_service.detect_language("") is Language.ENGLISH

    def test_whitespace_only_returns_english(self, parser_service: ParserService):
        assert parser_service.detect_language("   \t\n  ") is Language.ENGLISH

    def test_pure_english_returns_english(self, parser_service: ParserService):
        text = "This is a regulation document about insurance policies."
        assert parser_service.detect_language(text) is Language.ENGLISH

    def test_pure_hindi_returns_hindi(self, parser_service: ParserService):
        # Pure Devanagari text (100% > 30%)
        text = "यह एक बीमा नियमन दस्तावेज़ है"
        assert parser_service.detect_language(text) is Language.HINDI

    def test_high_devanagari_percentage_returns_hindi(self, parser_service: ParserService):
        # ~40% Devanagari characters (above 30% threshold)
        english_chars = "a" * 60
        hindi_chars = "अ" * 40  # 40% Devanagari
        text = english_chars + hindi_chars
        assert parser_service.detect_language(text) is Language.HINDI

    def test_low_devanagari_percentage_returns_english(self, parser_service: ParserService):
        # 3% Devanagari (below 5% threshold)
        english_chars = "a" * 97
        hindi_chars = "अ" * 3
        text = english_chars + hindi_chars
        assert parser_service.detect_language(text) is Language.ENGLISH

    def test_mid_devanagari_percentage_returns_bilingual(self, parser_service: ParserService):
        # 15% Devanagari (between 5% and 30%)
        english_chars = "a" * 85
        hindi_chars = "अ" * 15
        text = english_chars + hindi_chars
        assert parser_service.detect_language(text) is Language.BILINGUAL

    def test_exactly_5_percent_returns_bilingual(self, parser_service: ParserService):
        # 5% Devanagari → not < 5%, so goes to else → Bilingual
        english_chars = "a" * 95
        hindi_chars = "अ" * 5
        text = english_chars + hindi_chars
        assert parser_service.detect_language(text) is Language.BILINGUAL

    def test_whitespace_is_excluded_from_calculation(self, parser_service: ParserService):
        # After stripping whitespace: 50 english + 50 hindi = 50% > 30% → Hindi
        text = "a " * 50 + "अ " * 50
        assert parser_service.detect_language(text) is Language.HINDI


class TestExtractWithPymupdf:
    """Tests for ParserService._extract_with_pymupdf using a minimal PDF."""

    def test_extracts_text_from_single_page_pdf(self, parser_service: ParserService):
        """Create a minimal PDF in memory and extract text."""
        import fitz

        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 72), "Hello World")
        pdf_bytes = doc.tobytes()
        doc.close()

        text, page_count = parser_service._extract_with_pymupdf(pdf_bytes)

        assert "Hello World" in text
        assert page_count == 1

    def test_multi_page_pdf_has_formfeed_separators(self, parser_service: ParserService):
        """Multi-page PDF should have form-feed separators between pages."""
        import fitz

        doc = fitz.open()
        page1 = doc.new_page()
        page1.insert_text((72, 72), "Page One")
        page2 = doc.new_page()
        page2.insert_text((72, 72), "Page Two")
        pdf_bytes = doc.tobytes()
        doc.close()

        text, page_count = parser_service._extract_with_pymupdf(pdf_bytes)

        assert page_count == 2
        assert "\f" in text
        parts = text.split("\f")
        assert len(parts) == 2
        assert "Page One" in parts[0]
        assert "Page Two" in parts[1]

    def test_empty_pdf_returns_empty_text(self, parser_service: ParserService):
        """A PDF with no text content should return empty-ish text."""
        import fitz

        doc = fitz.open()
        doc.new_page()  # blank page
        pdf_bytes = doc.tobytes()
        doc.close()

        text, page_count = parser_service._extract_with_pymupdf(pdf_bytes)

        assert page_count == 1
        # Text might be empty or whitespace only
        assert text.strip() == ""
