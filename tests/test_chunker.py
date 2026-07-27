"""Unit tests for ChunkerService."""

import pytest

from app.models.enums import Language
from app.services.chunker import ChunkerService


class TestCountTokens:
    """Tests for _count_tokens method."""

    def test_simple_text(self):
        chunker = ChunkerService()
        assert chunker._count_tokens("hello world foo bar") == 4

    def test_empty_text(self):
        chunker = ChunkerService()
        assert chunker._count_tokens("") == 0

    def test_single_word(self):
        chunker = ChunkerService()
        assert chunker._count_tokens("hello") == 1

    def test_multiple_spaces(self):
        chunker = ChunkerService()
        # split() handles multiple spaces
        assert chunker._count_tokens("hello   world") == 2


class TestFindSplitPoint:
    """Tests for _find_split_point method."""

    def test_paragraph_break_preferred(self):
        chunker = ChunkerService()
        text = "First paragraph content here.\n\nSecond paragraph starts here and continues."
        # max_pos in the middle area
        result = chunker._find_split_point(text, 40)
        # Should split at the paragraph break: rfind("\n\n") returns 29, +2 = 31
        assert result == 31

    def test_sentence_boundary(self):
        chunker = ChunkerService()
        text = "First sentence ends here. Second sentence starts and goes on for a while."
        result = chunker._find_split_point(text, 30)
        # Should split after the period + space
        assert result == 26

    def test_word_boundary_fallback(self):
        chunker = ChunkerService()
        text = "abcdefghij klmnopqrst uvwxyz"
        # No sentence boundaries, no paragraph breaks
        result = chunker._find_split_point(text, 15)
        # Should find the last space before 15
        assert text[result - 1] == " " or result == 11

    def test_max_pos_beyond_text(self):
        chunker = ChunkerService()
        text = "short"
        result = chunker._find_split_point(text, 100)
        assert result == len(text)


class TestSplitText:
    """Tests for _split_text method."""

    def test_short_text_single_chunk(self):
        chunker = ChunkerService(max_tokens=500, overlap_tokens=100)
        text = "This is a simple short text that fits in one chunk."
        result = chunker._split_text(text, Language.ENGLISH)
        assert len(result) == 1
        assert result[0]["chunk_index"] == 0
        assert result[0]["token_count"] == 11
        assert result[0]["page_range_start"] == 1
        assert result[0]["page_range_end"] == 1

    def test_paragraph_boundaries_respected(self):
        chunker = ChunkerService(max_tokens=10, overlap_tokens=2)
        text = "Word one two three four.\n\nFive six seven eight nine ten."
        result = chunker._split_text(text, Language.ENGLISH)
        # Should split at paragraph boundary
        assert len(result) >= 2
        # First chunk should contain words from first paragraph
        assert "one" in result[0]["text"]

    def test_multiple_chunks_with_overlap(self):
        chunker = ChunkerService(max_tokens=5, overlap_tokens=2)
        # Create text with multiple paragraphs
        text = "Alpha beta gamma delta.\n\nEpsilon zeta eta theta."
        result = chunker._split_text(text, Language.ENGLISH)
        assert len(result) >= 2
        # Each chunk should have at most max_tokens
        for chunk in result:
            assert chunk["token_count"] <= 5

    def test_page_tracking_with_formfeed(self):
        chunker = ChunkerService(max_tokens=500, overlap_tokens=100)
        text = "Page one content.\f\n\nPage two content."
        result = chunker._split_text(text, Language.ENGLISH)
        # Should track page transition
        assert result[-1]["page_range_end"] >= 2

    def test_large_paragraph_splits_at_sentences(self):
        chunker = ChunkerService(max_tokens=10, overlap_tokens=2)
        # Single paragraph with multiple sentences exceeding max_tokens
        text = (
            "This is sentence one of the paragraph. "
            "This is sentence two of the paragraph. "
            "This is sentence three of the paragraph."
        )
        result = chunker._split_text(text, Language.ENGLISH)
        # Should produce multiple chunks
        assert len(result) >= 2
        for chunk in result:
            assert chunk["token_count"] <= 10

    def test_very_long_sentence_splits_at_words(self):
        chunker = ChunkerService(max_tokens=5, overlap_tokens=1)
        # A single sentence with no period that exceeds max_tokens
        text = "word1 word2 word3 word4 word5 word6 word7 word8 word9 word10"
        result = chunker._split_text(text, Language.ENGLISH)
        # Should produce multiple chunks - each <= max_tokens
        assert len(result) >= 2
        for chunk in result:
            assert chunk["token_count"] <= 5

    def test_empty_text(self):
        chunker = ChunkerService(max_tokens=500, overlap_tokens=100)
        text = ""
        result = chunker._split_text(text, Language.ENGLISH)
        assert len(result) == 0

    def test_chunk_indices_sequential(self):
        chunker = ChunkerService(max_tokens=5, overlap_tokens=1)
        text = "One two three four five.\n\nSix seven eight nine ten.\n\nEleven twelve."
        result = chunker._split_text(text, Language.ENGLISH)
        for i, chunk in enumerate(result):
            assert chunk["chunk_index"] == i

    def test_multiple_formfeed_page_tracking(self):
        chunker = ChunkerService(max_tokens=500, overlap_tokens=100)
        text = "Page 1 text.\f\n\nPage 2 text.\f\n\nPage 3 text."
        result = chunker._split_text(text, Language.ENGLISH)
        # With all text fitting in one chunk, page range should span 1 to 3
        assert result[0]["page_range_start"] == 1
        assert result[0]["page_range_end"] == 3

    def test_hindi_language_param(self):
        chunker = ChunkerService(max_tokens=500, overlap_tokens=100)
        text = "Some text content here."
        result = chunker._split_text(text, Language.HINDI)
        # Language param doesn't change splitting behavior, just metadata
        assert len(result) == 1

    def test_whitespace_only_paragraphs_skipped(self):
        chunker = ChunkerService(max_tokens=500, overlap_tokens=100)
        text = "Real content.\n\n   \n\nMore content."
        result = chunker._split_text(text, Language.ENGLISH)
        # Whitespace-only paragraphs should be skipped
        assert len(result) == 1
        assert "Real" in result[0]["text"]
        assert "More" in result[0]["text"]


class TestSplitAtWordBoundaries:
    """Tests for _split_at_word_boundaries method."""

    def test_exact_max_tokens(self):
        chunker = ChunkerService(max_tokens=5, overlap_tokens=1)
        tokens = ["a", "b", "c", "d", "e"]
        result = chunker._split_at_word_boundaries(tokens)
        assert len(result) == 1
        assert result[0] == tokens

    def test_exceeds_max_tokens(self):
        chunker = ChunkerService(max_tokens=3, overlap_tokens=1)
        tokens = ["a", "b", "c", "d", "e", "f", "g"]
        result = chunker._split_at_word_boundaries(tokens)
        assert len(result) == 3  # 3 + 3 + 1
        assert result[0] == ["a", "b", "c"]
        assert result[1] == ["d", "e", "f"]
        assert result[2] == ["g"]


class TestSplitLargeParagraph:
    """Tests for _split_large_paragraph method."""

    def test_multiple_sentences(self):
        chunker = ChunkerService()
        text = "First sentence. Second sentence! Third sentence?"
        result = chunker._split_large_paragraph(text, 1)
        assert len(result) == 3
        assert result[0] == ["First", "sentence."]
        assert result[1] == ["Second", "sentence!"]
        assert result[2] == ["Third", "sentence?"]

    def test_single_sentence(self):
        chunker = ChunkerService()
        text = "Just one long sentence without end punctuation"
        result = chunker._split_large_paragraph(text, 1)
        assert len(result) == 1
