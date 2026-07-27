"""Chunker service for splitting extracted text into semantically meaningful chunks."""

import logging
import re
from datetime import datetime

from app.core.database import get_database
from app.models.documents import RegulationChunk, RegulationDocument
from app.models.enums import Language, ProcessingStatus

logger = logging.getLogger(__name__)


class ChunkerService:
    """Splits extracted document text into chunks respecting semantic boundaries."""

    def __init__(self, max_tokens: int = 500, overlap_tokens: int = 100):
        """Initialize with configurable chunk parameters.

        Args:
            max_tokens: Maximum number of tokens per chunk.
            overlap_tokens: Number of tokens to overlap between consecutive chunks.
        """
        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens

    async def chunk_document(
        self, document: RegulationDocument
    ) -> list[RegulationChunk]:
        """Split document text into chunks and persist them.

        Args:
            document: The RegulationDocument with extracted full_text.

        Returns:
            List of created RegulationChunk records.
        """
        if not document.full_text:
            raise ValueError(
                f"Document {document.document_id} has no extracted text to chunk."
            )

        language = document.language or Language.ENGLISH

        # Split text into chunk data dicts
        chunk_data_list = self._split_text(document.full_text, language)

        # Create RegulationChunk records
        chunks: list[RegulationChunk] = []
        for chunk_data in chunk_data_list:
            chunk = RegulationChunk(
                document_id=document.document_id,
                chunk_index=chunk_data["chunk_index"],
                chunk_text=chunk_data["text"],
                page_range_start=chunk_data["page_range_start"],
                page_range_end=chunk_data["page_range_end"],
                language=language,
                token_count=chunk_data["token_count"],
                created_at=datetime.utcnow(),
            )
            chunks.append(chunk)

        # Check if there are existing chunks (reprocessing scenario)
        existing_count = await RegulationChunk.find(
            RegulationChunk.document_id == document.document_id
        ).count()

        if existing_count > 0:
            # Use atomic replacement for reprocessing
            await self._atomic_replace_chunks(document.document_id, chunks)
        else:
            # Fresh insert
            if chunks:
                await RegulationChunk.insert_many(chunks)

        # Update document processing status
        document.processing_status = ProcessingStatus.CHUNKED
        document.updated_at = datetime.utcnow()
        await document.save()

        logger.info(
            f"Chunked document {document.document_id} into {len(chunks)} chunks"
        )
        return chunks

    def _split_text(self, text: str, language: Language) -> list[dict]:
        """Split text respecting paragraph/section boundaries.

        Algorithm:
        1. Split text into paragraphs (double newline separators)
        2. Accumulate paragraphs into a chunk until max_tokens would be exceeded
        3. When a chunk is full, finalize it and start new chunk with overlap
        4. If a single paragraph exceeds max_tokens, split at sentence boundaries
        5. If a single sentence exceeds max_tokens, split at word boundaries
        6. Track page numbers via form-feed characters

        Args:
            text: The full text to split.
            language: The detected language of the text.

        Returns:
            List of dicts with: text, chunk_index, page_range_start,
            page_range_end, token_count
        """
        # Split into paragraphs on double newlines (or newline + whitespace + newline)
        paragraphs = re.split(r"\n\s*\n", text)

        chunks: list[dict] = []
        current_tokens: list[str] = []
        current_page = 1
        chunk_start_page = 1
        current_page_for_chunk_end = 1

        for para in paragraphs:
            # Track page breaks within this paragraph via form-feed characters
            page_breaks_in_para = para.count("\f")

            # Clean form-feed chars from paragraph text for tokenization
            # but track page transitions
            para_clean = para.replace("\f", "")
            if not para_clean.strip():
                # Update page tracking even for empty paragraphs
                current_page += page_breaks_in_para
                current_page_for_chunk_end = current_page
                continue

            para_tokens = para_clean.split()

            if not para_tokens:
                current_page += page_breaks_in_para
                current_page_for_chunk_end = current_page
                continue

            # Case: paragraph fits within remaining chunk capacity
            if len(current_tokens) + len(para_tokens) <= self.max_tokens:
                current_tokens.extend(para_tokens)
                current_page += page_breaks_in_para
                current_page_for_chunk_end = current_page
            else:
                # Case: current chunk has content - finalize it first
                if current_tokens:
                    chunks.append(
                        self._finalize_chunk(
                            current_tokens,
                            len(chunks),
                            chunk_start_page,
                            current_page_for_chunk_end,
                        )
                    )
                    # Start new chunk with overlap from previous
                    overlap = (
                        current_tokens[-self.overlap_tokens :]
                        if len(current_tokens) > self.overlap_tokens
                        else current_tokens[:]
                    )
                    current_tokens = list(overlap)
                    chunk_start_page = current_page

                # Now handle the current paragraph
                if len(para_tokens) <= self.max_tokens:
                    # Paragraph fits in a new/overlap chunk
                    if len(current_tokens) + len(para_tokens) <= self.max_tokens:
                        current_tokens.extend(para_tokens)
                    else:
                        # Even with overlap, paragraph doesn't fit -
                        # finalize overlap chunk and start fresh
                        if current_tokens:
                            chunks.append(
                                self._finalize_chunk(
                                    current_tokens,
                                    len(chunks),
                                    chunk_start_page,
                                    current_page_for_chunk_end,
                                )
                            )
                        current_tokens = list(para_tokens)
                        chunk_start_page = current_page
                else:
                    # Single paragraph exceeds max_tokens - split at sentences
                    sentence_chunks = self._split_large_paragraph(
                        para_clean, current_page
                    )
                    for sc_tokens in sentence_chunks:
                        if (
                            len(current_tokens) + len(sc_tokens)
                            <= self.max_tokens
                        ):
                            current_tokens.extend(sc_tokens)
                        else:
                            if current_tokens:
                                chunks.append(
                                    self._finalize_chunk(
                                        current_tokens,
                                        len(chunks),
                                        chunk_start_page,
                                        current_page_for_chunk_end,
                                    )
                                )
                                overlap = (
                                    current_tokens[-self.overlap_tokens :]
                                    if len(current_tokens) > self.overlap_tokens
                                    else current_tokens[:]
                                )
                                current_tokens = list(overlap)
                                chunk_start_page = current_page

                            # If sentence chunk itself exceeds max_tokens,
                            # split at word boundaries
                            if len(sc_tokens) > self.max_tokens:
                                word_chunks = self._split_at_word_boundaries(
                                    sc_tokens
                                )
                                for wc in word_chunks:
                                    if (
                                        len(current_tokens) + len(wc)
                                        <= self.max_tokens
                                    ):
                                        current_tokens.extend(wc)
                                    else:
                                        if current_tokens:
                                            chunks.append(
                                                self._finalize_chunk(
                                                    current_tokens,
                                                    len(chunks),
                                                    chunk_start_page,
                                                    current_page_for_chunk_end,
                                                )
                                            )
                                            # No overlap when splitting
                                            # at word boundaries (last resort)
                                            current_tokens = []
                                            chunk_start_page = current_page
                                        current_tokens.extend(wc)
                            else:
                                current_tokens.extend(sc_tokens)

                current_page += page_breaks_in_para
                current_page_for_chunk_end = current_page

        # Finalize any remaining tokens
        if current_tokens:
            chunks.append(
                self._finalize_chunk(
                    current_tokens,
                    len(chunks),
                    chunk_start_page,
                    current_page_for_chunk_end,
                )
            )

        return chunks

    def _split_large_paragraph(
        self, text: str, current_page: int
    ) -> list[list[str]]:
        """Split a large paragraph into sentence-level token groups.

        Args:
            text: The paragraph text exceeding max_tokens.
            current_page: Current page number for tracking.

        Returns:
            List of token lists, one per sentence.
        """
        # Split at sentence boundaries: period, exclamation, question mark
        # followed by whitespace or end of string
        sentences = re.split(r"(?<=[.!?])(?:\s+|\Z)", text)
        result: list[list[str]] = []

        for sentence in sentences:
            sentence = sentence.strip()
            if sentence:
                result.append(sentence.split())

        return result

    def _split_at_word_boundaries(
        self, tokens: list[str]
    ) -> list[list[str]]:
        """Split a token list at word boundaries when a sentence exceeds max_tokens.

        This is the last resort split - breaks at max_tokens boundaries.

        Args:
            tokens: List of word tokens from a single sentence.

        Returns:
            List of token sublists, each at most max_tokens long.
        """
        result: list[list[str]] = []
        for i in range(0, len(tokens), self.max_tokens):
            result.append(tokens[i : i + self.max_tokens])
        return result

    def _finalize_chunk(
        self,
        tokens: list[str],
        chunk_index: int,
        page_start: int,
        page_end: int,
    ) -> dict:
        """Create a chunk data dictionary from accumulated tokens.

        Args:
            tokens: The accumulated word tokens for this chunk.
            chunk_index: The sequential index of this chunk.
            page_start: Starting page number.
            page_end: Ending page number.

        Returns:
            Dict with text, chunk_index, page_range_start, page_range_end, token_count.
        """
        text = " ".join(tokens)
        return {
            "text": text,
            "chunk_index": chunk_index,
            "page_range_start": page_start,
            "page_range_end": page_end,
            "token_count": len(tokens),
        }

    def _find_split_point(self, text: str, max_pos: int) -> int:
        """Find the best split point near max_pos.

        Priority: paragraph break > sentence end > word boundary.

        Args:
            text: The text to find a split point in.
            max_pos: The maximum character position to look up to.

        Returns:
            The character index of the best split point.
        """
        if max_pos >= len(text):
            return len(text)

        # Look for paragraph break (double newline) near max_pos
        # Search backwards from max_pos
        search_text = text[:max_pos]

        # Try paragraph break
        para_break = search_text.rfind("\n\n")
        if para_break > max_pos * 0.5:  # Only use if in latter half
            return para_break + 2  # Position after the break

        # Try sentence boundary (. ! ? followed by space or newline)
        sentence_match = None
        for match in re.finditer(r"[.!?][\s\n]", search_text):
            sentence_match = match

        if sentence_match and sentence_match.end() > max_pos * 0.5:
            return sentence_match.end()

        # Fall back to word boundary (last space before max_pos)
        space_pos = search_text.rfind(" ")
        if space_pos > 0:
            return space_pos + 1

        # Absolute fallback: split at max_pos
        return max_pos

    def _count_tokens(self, text: str) -> int:
        """Simple whitespace-based token counting.

        This is a reasonable approximation for chunking purposes.

        Args:
            text: The text to count tokens for.

        Returns:
            Number of whitespace-separated tokens.
        """
        return len(text.split())

    async def _atomic_replace_chunks(
        self, document_id: str, new_chunks: list[RegulationChunk]
    ) -> None:
        """Atomically replace all existing chunks for a document with new chunks.

        Strategy:
        1. Insert new chunks with a _pending flag
        2. Delete old chunks (without _pending flag) for this document_id
        3. Unset the _pending flag on new chunks
        4. If anything fails, clean up pending chunks to avoid orphans

        Uses Motor's bulk operations for efficiency.

        Args:
            document_id: The document ID whose chunks are being replaced.
            new_chunks: The new chunks to insert.
        """
        db = get_database()
        collection = db[RegulationChunk.Settings.name]

        try:
            # Step 1: Insert new chunks with _pending flag
            if new_chunks:
                docs_to_insert = []
                for chunk in new_chunks:
                    doc = chunk.model_dump(by_alias=True)
                    doc["_pending"] = True
                    # Remove the beanie id if present to let MongoDB generate new ones
                    doc.pop("_id", None)
                    docs_to_insert.append(doc)

                await collection.insert_many(docs_to_insert)

            # Step 2: Delete old chunks (those without _pending flag)
            await collection.delete_many(
                {
                    "document_id": document_id,
                    "_pending": {"$ne": True},
                }
            )

            # Step 3: Unset the _pending flag on new chunks
            await collection.update_many(
                {
                    "document_id": document_id,
                    "_pending": True,
                },
                {"$unset": {"_pending": ""}},
            )

            logger.info(
                f"Atomically replaced chunks for document {document_id} "
                f"with {len(new_chunks)} new chunks"
            )

        except Exception as e:
            # Clean up: remove any pending chunks to avoid orphans
            logger.error(
                f"Error during atomic chunk replacement for {document_id}: {e}"
            )
            try:
                await collection.delete_many(
                    {
                        "document_id": document_id,
                        "_pending": True,
                    }
                )
                logger.info(
                    f"Cleaned up pending chunks for document {document_id}"
                )
            except Exception as cleanup_error:
                logger.error(
                    f"Failed to clean up pending chunks for {document_id}: "
                    f"{cleanup_error}"
                )
            raise
