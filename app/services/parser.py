"""Parser service for extracting text from PDF documents stored in GridFS."""

import logging
import platform
from datetime import datetime

import fitz  # PyMuPDF
import pytesseract
from motor.motor_asyncio import AsyncIOMotorGridFSBucket
from PIL import Image

from app.core.database import get_database
from app.core.exceptions import ExtractionFailedError
from app.models.documents import RegulationDocument
from app.models.enums import Language, ProcessingStatus

# Configure Tesseract path for Windows
if platform.system() == "Windows":
    pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

logger = logging.getLogger(__name__)


class ParserService:
    """Extracts text from PDF binaries and detects document language."""

    async def extract_text(self, document: RegulationDocument) -> str:
        """Extract text from PDF stored in GridFS. Falls back to OCR if needed.

        Reads the PDF binary from GridFS, attempts PyMuPDF extraction first,
        and falls back to Tesseract OCR if the average characters per page is
        below the threshold.

        Args:
            document: The RegulationDocument with a gridfs_file_id reference.

        Returns:
            The extracted full text.

        Raises:
            ExtractionFailedError: If both extraction methods fail.
        """
        try:
            # Read PDF binary from GridFS
            from bson import ObjectId

            db = get_database()
            fs_bucket = AsyncIOMotorGridFSBucket(db)
            # Convert string file_id to ObjectId for GridFS lookup
            file_id = ObjectId(document.gridfs_file_id)
            grid_out = await fs_bucket.open_download_stream(file_id)
            pdf_bytes = await grid_out.read()

            # Try PyMuPDF extraction first
            text, page_count = self._extract_with_pymupdf(pdf_bytes)

            # Fall back to Tesseract if text is too sparse
            if self._needs_ocr_fallback(text, page_count):
                logger.info(
                    "PyMuPDF extraction sparse for document %s, "
                    "falling back to Tesseract OCR",
                    document.document_id,
                )
                text, page_count = self._extract_with_tesseract(pdf_bytes)

            # Detect language
            language = self.detect_language(text)

            # Update document record
            document.full_text = text
            document.language = language
            document.page_count = page_count
            document.processing_status = ProcessingStatus.EXTRACTED
            document.updated_at = datetime.utcnow()
            await document.save()

            logger.info(
                "Text extraction complete for document %s: "
                "%d pages, language=%s",
                document.document_id,
                page_count,
                language.value,
            )
            return text

        except ExtractionFailedError:
            raise
        except Exception as e:
            error_msg = f"Text extraction failed for document {document.document_id}: {e}"
            logger.error(error_msg)
            document.processing_status = ProcessingStatus.EXTRACTION_FAILED
            document.error_message = error_msg
            document.updated_at = datetime.utcnow()
            await document.save()
            raise ExtractionFailedError(detail=error_msg) from e

    def _extract_with_pymupdf(self, pdf_bytes: bytes) -> tuple[str, int]:
        """Primary extraction using PyMuPDF (fitz).

        Extracts text from all pages and preserves form-feed characters
        between pages as page separators.

        Args:
            pdf_bytes: Raw PDF binary data.

        Returns:
            Tuple of (extracted_text, page_count).
        """
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        try:
            page_count = len(doc)
            pages_text = []
            for page in doc:
                pages_text.append(page.get_text())
            text = "\f".join(pages_text)
            return text, page_count
        finally:
            doc.close()

    def _extract_with_tesseract(self, pdf_bytes: bytes) -> tuple[str, int]:
        """OCR fallback using Tesseract.

        Converts PDF pages to images using PyMuPDF (render as pixmap),
        then runs Tesseract OCR on each image.

        Args:
            pdf_bytes: Raw PDF binary data.

        Returns:
            Tuple of (extracted_text, page_count).
        """
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        try:
            page_count = len(doc)
            pages_text = []
            for page in doc:
                # Render page to pixmap at 300 DPI for good OCR quality
                mat = fitz.Matrix(300 / 72, 300 / 72)
                pix = page.get_pixmap(matrix=mat)
                img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                ocr_text = pytesseract.image_to_string(img, lang="eng+hin")
                pages_text.append(ocr_text)
            text = "\f".join(pages_text)
            return text, page_count
        finally:
            doc.close()

    def _needs_ocr_fallback(self, text: str, page_count: int) -> bool:
        """Determine if OCR fallback is needed based on text density.

        Returns True if the average character count per page is below 50,
        indicating that PyMuPDF likely failed to extract meaningful text
        (e.g., scanned PDF without embedded text).

        Args:
            text: Text extracted by PyMuPDF.
            page_count: Number of pages in the PDF.

        Returns:
            True if OCR fallback should be used.
        """
        return len(text) / max(page_count, 1) < 50

    def detect_language(self, text: str) -> Language:
        """Detect document language via Devanagari Unicode character percentage.

        Algorithm:
        1. Strip all whitespace from text
        2. Count characters in Devanagari Unicode range U+0900–U+097F
        3. Calculate percentage: devanagari_count / len(non_whitespace_text)
        4. Classify:
           - >30% → Hindi
           - <5% → English
           - 5-30% → Bilingual
        5. Empty text → English

        Args:
            text: The document text to analyze.

        Returns:
            Detected Language enum value.
        """
        non_whitespace = "".join(text.split())
        if not non_whitespace:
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
            return Language.BILINGUAL
