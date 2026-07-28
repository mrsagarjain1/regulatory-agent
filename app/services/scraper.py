"""Scraper service for discovering and downloading IRDAI regulation documents.

Navigates the IRDAI website using Playwright, extracts document metadata
using configured selectors, downloads PDFs to GridFS, and triggers the
downstream parser/chunker pipeline.
"""

import asyncio
import hashlib
import logging
import re
import uuid
from datetime import date, datetime, timezone
from typing import Optional
from urllib.parse import parse_qs, urlparse

import httpx
from motor.motor_asyncio import AsyncIOMotorGridFSBucket
from playwright.async_api import Page, async_playwright

from app.core.config import get_settings
from app.core.database import get_database
from app.models.documents import (
    ErrorDetail,
    RegulationDocument,
    ScrapeJob,
    ScrapeJobFilters,
    ScraperState,
)
from app.models.enums import (
    Applicability,
    Category,
    JobStatus,
    ProcessingStatus,
)
from app.services.scraper_config import (
    ListingPageConfig,
    ScrapeConfig,
    compute_config_hash,
    load_scrape_config,
)

logger = logging.getLogger(__name__)


class DocumentMetadata:
    """Extracted metadata for a single document from a listing page."""

    def __init__(
        self,
        document_id: str,
        title_english: str,
        title_hindi: Optional[str] = None,
        category: Optional[Category] = None,
        publication_date: Optional[date] = None,
        reference_number: Optional[str] = None,
        pdf_url: Optional[str] = None,
        department: Optional[str] = None,
        applicability: Optional[Applicability] = None,
    ):
        self.document_id = document_id
        self.title_english = title_english
        self.title_hindi = title_hindi
        self.category = category
        self.publication_date = publication_date
        self.reference_number = reference_number
        self.pdf_url = pdf_url
        self.department = department
        self.applicability = applicability


async def retry_with_backoff(
    func,
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
):
    """Retry an async callable with exponential backoff.

    Delays: base_delay * 2^attempt (1s, 2s, 4s, ...) capped at max_delay.

    Args:
        func: Async callable (no arguments) to retry.
        max_retries: Maximum number of attempts.
        base_delay: Initial delay in seconds.
        max_delay: Maximum delay cap in seconds.

    Returns:
        The result of the callable on success.

    Raises:
        The last exception if all retries are exhausted.
    """
    for attempt in range(max_retries):
        try:
            return await func()
        except Exception as e:
            if attempt == max_retries - 1:
                raise
            delay = min(base_delay * (2 ** attempt), max_delay)
            logger.warning(
                "Attempt %d/%d failed: %s. Retrying in %.1fs",
                attempt + 1,
                max_retries,
                str(e),
                delay,
            )
            await asyncio.sleep(delay)


class ScraperService:
    """Service for scraping IRDAI regulation documents.

    Orchestrates page navigation, metadata extraction, PDF downloading,
    and pipeline triggering. Tracks job progress metrics and updates
    scraper state on completion/failure.
    """

    def __init__(self):
        self._settings = get_settings()

    async def run_scrape_job(
        self,
        year: Optional[int] = None,
        month: Optional[int] = None,
        category: Optional[Category] = None,
        existing_job_id: Optional[str] = None,
    ) -> ScrapeJob:
        """Execute a full scrape job with optional filters.

        Creates a ScrapeJob record (or uses existing one), navigates pages,
        extracts metadata, downloads PDFs, and updates job status/timestamps.

        Args:
            year: Optional year filter for publication_date.
            month: Optional month filter for publication_date.
            category: Optional category filter.
            existing_job_id: If provided, use this existing job instead of creating a new one.

        Returns:
            The completed ScrapeJob record.
        """
        # Load and hash the scrape config
        config_path = self._settings.SCRAPE_CONFIG_PATH
        config = load_scrape_config(config_path)
        config_hash = compute_config_hash(config_path)

        logger.info(
            "Starting scrape job",
            extra={
                "config_path": config_path,
                "config_hash": config_hash,
                "filters": {"year": year, "month": month, "category": category},
            },
        )

        # Use existing job or create a new one
        if existing_job_id:
            job = await ScrapeJob.find_one(ScrapeJob.job_id == existing_job_id)
            if job:
                job.status = JobStatus.RUNNING
                job.config_path = config_path
                job.config_hash = config_hash
                await job.save()
            else:
                # Fallback: create new if not found
                job = ScrapeJob(
                    job_id=existing_job_id,
                    status=JobStatus.RUNNING,
                    filters=ScrapeJobFilters(year=year, month=month, category=category),
                    started_at=datetime.now(timezone.utc),
                    config_path=config_path,
                    config_hash=config_hash,
                )
                await job.insert()
        else:
            job = ScrapeJob(
                job_id=str(uuid.uuid4()),
                status=JobStatus.RUNNING,
                filters=ScrapeJobFilters(year=year, month=month, category=category),
                started_at=datetime.now(timezone.utc),
                config_path=config_path,
                config_hash=config_hash,
            )
            await job.insert()

        try:
            # Determine which listing pages to scrape
            listing_pages = config.listing_pages
            if category is not None:
                listing_pages = [
                    lp for lp in listing_pages if lp.category == category
                ]

            all_metadata: list[DocumentMetadata] = []

            async with async_playwright() as p:
                browser = await p.chromium.launch(headless=True)
                try:
                    page = await browser.new_page(
                        user_agent=config.request_config.user_agent
                    )
                    page.set_default_timeout(config.request_config.timeout_ms)

                    for listing_page_config in listing_pages:
                        try:
                            metadata_list = await self._navigate_and_extract(
                                page=page,
                                config=config,
                                listing_config=listing_page_config,
                                year=year,
                                month=month,
                            )
                            all_metadata.extend(metadata_list)
                        except Exception as e:
                            logger.error(
                                "Failed to scrape listing page for category %s: %s",
                                listing_page_config.category,
                                str(e),
                            )
                            job.errors_count += 1
                            job.error_details.append(
                                ErrorDetail(
                                    error=str(e),
                                    stage="navigation",
                                )
                            )
                finally:
                    await browser.close()

            job.documents_discovered = len(all_metadata)

            # Process each discovered document
            for doc_meta in all_metadata:
                try:
                    await self._process_discovered_document(doc_meta, job)
                except Exception as e:
                    logger.error(
                        "Error processing document %s: %s",
                        doc_meta.document_id,
                        str(e),
                    )
                    job.errors_count += 1
                    job.error_details.append(
                        ErrorDetail(
                            document_id=doc_meta.document_id,
                            error=str(e),
                            stage="processing",
                        )
                    )

            # Job completed successfully
            job.status = JobStatus.COMPLETED
            job.completed_at = datetime.now(timezone.utc)
            await job.save()

            # Update last_successful_scrape
            await self._update_scraper_state(success=True)

            logger.info(
                "Scrape job completed",
                extra={
                    "job_id": job.job_id,
                    "discovered": job.documents_discovered,
                    "downloaded": job.documents_downloaded,
                    "skipped": job.documents_skipped,
                    "errors": job.errors_count,
                },
            )

        except Exception as e:
            # Job failed
            logger.error("Scrape job failed: %s", str(e))
            job.status = JobStatus.FAILED
            job.completed_at = datetime.now(timezone.utc)
            job.error_details.append(
                ErrorDetail(error=str(e), stage="job_execution")
            )
            await job.save()

            # Update last_failed_scrape
            await self._update_scraper_state(success=False)

        return job

    async def _navigate_and_extract(
        self,
        page: Page,
        config: ScrapeConfig,
        listing_config: ListingPageConfig,
        year: Optional[int] = None,
        month: Optional[int] = None,
    ) -> list[DocumentMetadata]:
        """Navigate listing pages and extract document metadata.

        Uses Playwright to load pages and extract data using configured
        CSS selectors. Handles JS-based pagination by clicking the Next
        button up to the configured max_pages limit.

        Args:
            page: Playwright Page instance.
            config: Top-level scrape configuration.
            listing_config: Configuration for this specific listing page category.
            year: Optional year filter.
            month: Optional month filter.

        Returns:
            List of extracted DocumentMetadata objects.
        """
        documents: list[DocumentMetadata] = []
        selectors = listing_config.selectors
        pagination = listing_config.pagination
        base_url = config.base_url.rstrip("/")

        # Navigate to the listing page (initial load)
        page_url = base_url + listing_config.url_template

        try:
            await retry_with_backoff(
                lambda: page.goto(page_url, wait_until="domcontentloaded"),
                max_retries=3,
                base_delay=1.0,
            )
        except Exception as e:
            logger.error(
                "Failed to navigate to %s after retries: %s",
                page_url,
                str(e),
            )
            return documents

        # Wait for JS content to render
        await page.wait_for_timeout(3000)

        # Wait for the table to appear (categories may load async)
        if selectors.document_row:
            try:
                await page.wait_for_selector(selectors.document_row, timeout=10000)
            except Exception:
                # Table might not exist for this category — proceed anyway
                logger.info(
                    "Document row selector '%s' not found within timeout for %s",
                    selectors.document_row,
                    listing_config.category.value,
                )

        current_page_num = 0
        seen_ids: set[str] = set()  # Track IDs within this scrape to detect infinite loops
        consecutive_empty_pages = 0  # Track consecutive pages with no new docs

        while current_page_num < pagination.max_pages:
            # Get page HTML size for validation
            page_content = await page.content()
            page_html_size = len(page_content.encode("utf-8"))

            # Extract document rows
            if not selectors.document_row:
                logger.warning("No document_row selector configured")
                break

            rows = await page.query_selector_all(selectors.document_row)
            page_docs: list[DocumentMetadata] = []

            # Log row count for monitoring
            if rows:
                first_row_text = await rows[0].inner_text()
                logger.info(
                    "Found %d rows on page %d of %s. First row preview: %s",
                    len(rows),
                    current_page_num + 1,
                    listing_config.category.value,
                    first_row_text[:120].replace('\n', ' | '),
                )

            null_count = 0
            exception_count = 0
            first_exception = None
            for idx, row in enumerate(rows):
                try:
                    doc_meta = await self._extract_row_metadata(
                        row, selectors, listing_config.category, base_url
                    )
                    if doc_meta is None:
                        null_count += 1
                        continue

                    page_docs.append(doc_meta)
                except Exception as e:
                    exception_count += 1
                    if first_exception is None:
                        first_exception = f"row[{idx}]: {type(e).__name__}: {str(e)[:200]}"
                    continue

            if exception_count > 0:
                logger.warning(
                    "Page %d of %s: %d/%d rows threw exceptions. First: %s",
                    current_page_num + 1,
                    listing_config.category.value,
                    exception_count,
                    len(rows),
                    first_exception,
                )

            # Validate extraction result
            self._validate_extraction_result(page_html_size, len(page_docs))

            # Early exit: if page 1 yields 0 docs, the selectors don't match this category's DOM
            if current_page_num == 0 and len(page_docs) == 0:
                logger.warning(
                    "First page of %s yielded 0 documents — selectors may not match DOM structure. Skipping pagination.",
                    listing_config.category.value,
                )
                break

            # Dedup: detect infinite pagination loops (same docs repeated)
            new_docs = [d for d in page_docs if d.document_id not in seen_ids]
            if current_page_num > 0 and len(new_docs) == 0 and len(page_docs) > 0:
                logger.info(
                    "All %d docs on page %d already seen — pagination loop detected for %s, stopping",
                    len(page_docs),
                    current_page_num + 1,
                    listing_config.category.value,
                )
                break

            # Early exit if consecutive pages return 0 new docs
            if current_page_num > 0 and len(new_docs) == 0:
                consecutive_empty_pages += 1
                if consecutive_empty_pages >= 2:
                    logger.info(
                        "2 consecutive empty pages for %s — stopping pagination",
                        listing_config.category.value,
                    )
                    break
            else:
                consecutive_empty_pages = 0

            for d in page_docs:
                seen_ids.add(d.document_id)

            # Apply year/month filter AFTER pagination decisions.
            # This keeps pagination working (uses unfiltered page_docs for dedup/empty detection)
            # but only returns matching docs to avoid holding all history in RAM.
            if year is not None or month is not None:
                new_docs = [
                    d for d in new_docs
                    if self._matches_date_filter(d.publication_date, year, month)
                ]
                # Smart early-stop: IRDAI tables are sorted newest-first.
                # If we extracted docs but NONE match the date filter, all subsequent
                # pages will be even older — no point continuing.
                if len(page_docs) > 0 and len(new_docs) == 0:
                    logger.info(
                        "Page %d of %s: no docs match year=%s — stopping (table sorted newest-first)",
                        current_page_num + 1,
                        listing_config.category.value,
                        year,
                    )
                    break

            documents.extend(new_docs)
            logger.info(
                "Page %d of %s: %d extracted, %d kept (after dedup + date filter)",
                current_page_num + 1,
                listing_config.category.value,
                len(page_docs),
                len(new_docs),
            )

            # Try to navigate to next page via JS pagination
            current_page_num += 1
            if current_page_num >= pagination.max_pages:
                break

            # Click the pagination "Next" link within the table's pagination controls.
            # IRDAI uses Liferay's pagination bar with real URLs (not javascript:).
            # The "Next" link has href="https://irdai.gov.in/circulars?...cur=2" etc.

            has_next = await self._click_next_page(page, pagination.next_selector)
            if not has_next:
                logger.info("No next page found for %s, stopping", listing_config.category.value)
                break

            # Wait for the page to settle after navigation.
            # _click_next_page uses page.goto() for regular URLs (which already
            # waits for domcontentloaded), so we just need extra time for JS rendering.
            await page.wait_for_timeout(3000)

            # Re-verify table rows exist after pagination
            if selectors.document_row:
                try:
                    await page.wait_for_selector(selectors.document_row, timeout=10000)
                except Exception:
                    logger.info(
                        "Table rows not found after pagination for %s, stopping",
                        listing_config.category.value,
                    )
                    break

        return documents

    async def _click_next_page(self, page: Page, next_selector: str) -> bool:
        """Navigate to the next pagination page.

        IRDAI uses Liferay's pagination which renders "Next" as a regular <a> tag
        with a full URL (e.g., href="https://irdai.gov.in/circulars?...cur=2").
        When on the first/last page, the link's parent <li> has class "disabled"
        and the href is "javascript:;" (a no-op).

        Strategy:
        1. Find the "Next" link in pagination containers
        2. If parent is disabled → last page, return False
        3. If href is a real URL → page.goto() directly (most reliable)
        4. If href is javascript: → eval() as fallback

        Args:
            page: Playwright Page instance.
            next_selector: CSS selector string from pagination config (unused, kept for API compat).

        Returns:
            True if navigation to next page succeeded, False if no next page.
        """
        try:
            # Extract the Next link's href and disabled status from the DOM
            result = await page.evaluate("""() => {
                // Search pagination containers for the "Next" link
                const containers = document.querySelectorAll(
                    '.lfr-pagination-buttons, ' +
                    '.taglib-search-iterator-page-iterator-bottom, ' +
                    '.taglib-search-iterator-page-iterator-top, ' +
                    '.search-container .pagination, ' +
                    '.pagination, ' +
                    '.pager'
                );
                
                for (const container of containers) {
                    const links = container.querySelectorAll('a');
                    for (const link of links) {
                        const text = link.textContent.trim();
                        if (text === 'Next' || text === 'Next →' || text === '»') {
                            // Check if disabled (parent <li> has class "disabled")
                            const parent = link.parentElement;
                            if (parent && parent.classList.contains('disabled')) {
                                return {status: 'disabled'};
                            }
                            if (link.getAttribute('aria-disabled') === 'true') {
                                return {status: 'disabled'};
                            }
                            const href = link.getAttribute('href') || '';
                            // javascript:; is a no-op (disabled state without class)
                            if (href === 'javascript:;' || href === 'javascript:void(0)') {
                                return {status: 'disabled'};
                            }
                            return {status: 'found', href: href};
                        }
                    }
                }
                
                // Fallback: search all links near pagination context
                const allLinks = document.querySelectorAll('a');
                for (const link of allLinks) {
                    const text = link.textContent.trim();
                    if (text === 'Next') {
                        const paginationParent = link.closest(
                            '.pagination, .pager, [class*="page-iterator"], .lfr-pagination-buttons'
                        );
                        if (paginationParent) {
                            const parent = link.parentElement;
                            if (parent && parent.classList.contains('disabled')) {
                                return {status: 'disabled'};
                            }
                            const href = link.getAttribute('href') || '';
                            if (href === 'javascript:;' || href === 'javascript:void(0)') {
                                return {status: 'disabled'};
                            }
                            return {status: 'found', href: href};
                        }
                    }
                }
                
                return {status: 'not_found'};
            }""")

            if result.get("status") == "disabled":
                logger.info("Next button is disabled — last page reached")
                return False
            elif result.get("status") == "not_found":
                return False

            href = result.get("href", "")
            logger.info("Pagination Next href: %s", href[:150])

            # If it's a real URL, navigate directly with page.goto()
            # This is the primary case for IRDAI — "Next" links are full URLs
            if href and not href.startswith("javascript:"):
                # Ensure it's an absolute URL
                if not href.startswith("http"):
                    base = page.url.split("?")[0].rsplit("/", 1)[0]
                    href = base + "/" + href.lstrip("/")
                try:
                    await page.goto(href, wait_until="domcontentloaded")
                except Exception as e:
                    logger.warning("page.goto for pagination failed: %s", str(e)[:100])
                    return False
                return True

            # Fallback: javascript: href — evaluate it in the page context
            if href and href.startswith("javascript:"):
                code = href[len("javascript:"):]
                if code and code != ";" and code != "void(0)":
                    try:
                        await page.evaluate(f"() => {{ {code} }}")
                    except Exception:
                        # Navigation may destroy page context — that's fine
                        pass
                    return True

            return False

        except Exception as e:
            logger.info("Pagination failed: %s", str(e)[:100])
            return False

    async def _extract_row_metadata(
        self, row, selectors, category: Category, base_url: str
    ) -> Optional[DocumentMetadata]:
        """Extract metadata from a single table row element.

        Handles the IRDAI Liferay portal table structure where:
        - Document IDs are in row text as 'file-check_NNNN' or in data attributes
        - Title is in the configured column (typically col 3)
        - Date is in the configured column (col 4 for Acts/Rules/Notifications, col 5 for Circulars)
        - PDF links are direct /documents/ URLs in the last column

        Args:
            row: Playwright ElementHandle for the table row.
            selectors: PageSelectors configuration.
            category: The category for this listing page.
            base_url: Base URL for resolving relative links.

        Returns:
            DocumentMetadata or None if extraction fails.
        """
        # Try to get document_id from row attributes or inner text
        document_id: Optional[str] = None
        row_text = await row.inner_text()

        # Look for file-check_NNNN pattern in the row text
        id_match = re.search(r'file-check[_\s]+(\d+)', row_text)
        if id_match:
            document_id = id_match.group(1)

        # Also check the row's innerHTML for file-check (may be in attribute, not visible text)
        if document_id is None:
            row_html = await row.evaluate("el => el.innerHTML")
            id_match = re.search(r'file-check[_-](\d+)', row_html)
            if id_match:
                document_id = id_match.group(1)

        # Also try data attributes on the row itself
        if document_id is None:
            row_id = await row.get_attribute("data-id")
            if row_id:
                document_id = row_id

        # Extract title from configured selector
        title_english = ""
        if selectors.title_english:
            title_el = await row.query_selector(selectors.title_english)
            if title_el:
                title_english = (await title_el.inner_text()).strip()

        # If no title from configured selector, try adjacent columns
        # (column indexes can shift after pagination when checkbox column disappears)
        if not title_english:
            for alt_selector in ["td:nth-child(2)", "td:nth-child(4)"]:
                alt_el = await row.query_selector(alt_selector)
                if alt_el:
                    alt_text = (await alt_el.inner_text()).strip()
                    # Skip known non-title values
                    if alt_text and alt_text not in ("Non-Archived", "Archived") and len(alt_text) > 10:
                        title_english = alt_text
                        break

        # Final fallback: find the longest text cell (most likely the title)
        if not title_english:
            cells = await row.query_selector_all("td")
            longest_text = ""
            for cell in cells:
                cell_text = (await cell.inner_text()).strip()
                # Skip short values, status values, and dates
                if (cell_text
                    and cell_text not in ("Non-Archived", "Archived", "")
                    and len(cell_text) > len(longest_text)
                    and len(cell_text) > 10):
                    longest_text = cell_text
            if longest_text:
                title_english = longest_text

        if not title_english:
            return None

        # Extract PDF URL - look for actual PDF download links (not document-detail pages)
        pdf_url: Optional[str] = None
        detail_url: Optional[str] = None

        # First: find all links in the row
        all_links = await row.query_selector_all("a[href]")
        for link in all_links:
            href = await link.get_attribute("href")
            if not href:
                continue

            full_href = href if href.startswith("http") else base_url + "/" + href.lstrip("/")

            # Actual PDF file links contain /documents/ or end with .pdf
            if "/documents/" in href or href.lower().endswith(".pdf"):
                pdf_url = full_href
            # document-detail links are for extracting document_id only
            elif "document-detail" in href:
                detail_url = full_href

        # If no direct PDF link found, try the configured selector
        if pdf_url is None and selectors.pdf_link:
            for selector in selectors.pdf_link.split(", "):
                pdf_el = await row.query_selector(selector.strip())
                if pdf_el:
                    href = await pdf_el.get_attribute("href")
                    if href and ("/documents/" in href or href.lower().endswith(".pdf")):
                        pdf_url = href if href.startswith("http") else base_url + "/" + href.lstrip("/")
                        break

        # Extract document_id from detail URL or PDF URL
        if document_id is None and detail_url:
            document_id = self._extract_document_id_from_url(detail_url)
        if document_id is None and pdf_url:
            document_id = self._extract_document_id_from_url(pdf_url)

        # Extract publication date
        publication_date: Optional[date] = None
        if selectors.publication_date:
            date_el = await row.query_selector(selectors.publication_date)
            if date_el:
                date_text = (await date_el.inner_text()).strip()
                publication_date = self._parse_date(date_text)

        # Fallback: try to find date from all cells
        if publication_date is None:
            cells = await row.query_selector_all("td")
            for cell in cells:
                cell_text = (await cell.inner_text()).strip()
                parsed = self._parse_date(cell_text)
                if parsed:
                    publication_date = parsed
                    break

        # Generate fallback ID if needed
        if document_id is None:
            if publication_date:
                document_id = self._generate_fallback_id(
                    title_english, publication_date
                )
                logger.warning(
                    "Using fallback ID for document: %s (title=%s)",
                    document_id[:12],
                    title_english[:50],
                )
            else:
                # Use title + today as last resort
                document_id = self._generate_fallback_id(
                    title_english, date.today()
                )
                logger.warning(
                    "Using fallback ID with today's date for document: %s",
                    title_english[:50],
                )

        # Extract reference number
        reference_number: Optional[str] = None
        if selectors.reference_number:
            ref_el = await row.query_selector(selectors.reference_number)
            if ref_el:
                reference_number = (await ref_el.inner_text()).strip() or None

        # Extract department
        department: Optional[str] = None
        if selectors.department:
            dept_el = await row.query_selector(selectors.department)
            if dept_el:
                department = (await dept_el.inner_text()).strip() or None

        # Extract applicability
        applicability: Optional[Applicability] = None
        if selectors.applicability:
            app_el = await row.query_selector(selectors.applicability)
            if app_el:
                app_text = (await app_el.inner_text()).strip()
                applicability = self._parse_applicability(app_text)

        return DocumentMetadata(
            document_id=document_id,
            title_english=title_english,
            category=category,
            publication_date=publication_date,
            reference_number=reference_number,
            pdf_url=pdf_url,
            department=department,
            applicability=applicability,
        )

    async def _download_pdf(
        self,
        pdf_url: str,
        document_id: str,
        retries: int = 3,
    ) -> Optional[str]:
        """Download a PDF file and store it in GridFS.

        Uses httpx with exponential backoff (1s, 2s, 4s delays)
        for retries on failure.

        Args:
            pdf_url: URL of the PDF to download.
            document_id: Document identifier for GridFS metadata.
            retries: Maximum retry attempts.

        Returns:
            GridFS file_id as string, or None on failure after all retries.
        """

        async def _do_download():
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(60.0),
                follow_redirects=True,
            ) as client:
                response = await client.get(pdf_url)
                response.raise_for_status()
                return response.content

        try:
            pdf_bytes = await retry_with_backoff(
                _do_download,
                max_retries=retries,
                base_delay=1.0,
            )
        except Exception as e:
            logger.error(
                "PDF download failed after %d retries for %s: %s",
                retries,
                document_id,
                str(e),
            )
            return None

        # Store in GridFS
        try:
            db = get_database()
            fs = AsyncIOMotorGridFSBucket(db)
            file_id = await fs.upload_from_stream(
                filename=f"{document_id}.pdf",
                source=pdf_bytes,
                metadata={
                    "document_id": document_id,
                    "source_url": pdf_url,
                    "downloaded_at": datetime.now(timezone.utc).isoformat(),
                },
            )
            return str(file_id)
        except Exception as e:
            logger.error(
                "Failed to store PDF in GridFS for %s: %s",
                document_id,
                str(e),
            )
            return None

    async def _process_document(self, doc: RegulationDocument) -> None:
        """Orchestrate single-document pipeline: download → parse → chunk.

        Runs the full synchronous pipeline for a single document:
        1. Download PDF to GridFS
        2. Extract text using ParserService
        3. Chunk text using ChunkerService

        Args:
            doc: The RegulationDocument record to process.
        """
        if not doc.pdf_url:
            logger.warning(
                "No PDF URL for document %s, skipping download",
                doc.document_id,
            )
            return

        # Download PDF to GridFS
        file_id = await self._download_pdf(doc.pdf_url, doc.document_id)

        if file_id:
            doc.gridfs_file_id = file_id
            doc.processing_status = ProcessingStatus.DOWNLOADED
            doc.updated_at = datetime.now(timezone.utc)
            await doc.save()
            logger.info(
                "Document %s downloaded successfully (gridfs_id=%s)",
                doc.document_id,
                file_id,
            )

            # Step 2: Extract text from PDF
            try:
                from app.services.parser import ParserService

                parser = ParserService()
                await parser.extract_text(doc)
                logger.info(
                    "Document %s text extracted (%d pages, lang=%s)",
                    doc.document_id,
                    doc.page_count or 0,
                    doc.language.value if doc.language else "unknown",
                )
            except Exception as e:
                logger.error(
                    "Text extraction failed for document %s: %s",
                    doc.document_id,
                    str(e),
                )
                return  # Don't proceed to chunking if extraction fails

            # Step 3: Chunk the extracted text
            try:
                from app.services.chunker import ChunkerService

                chunker = ChunkerService(
                    max_tokens=self._settings.CHUNK_MAX_TOKENS,
                    overlap_tokens=self._settings.CHUNK_OVERLAP_TOKENS,
                )
                chunks = await chunker.chunk_document(doc)
                logger.info(
                    "Document %s chunked into %d chunks",
                    doc.document_id,
                    len(chunks),
                )
            except Exception as e:
                logger.error(
                    "Chunking failed for document %s: %s",
                    doc.document_id,
                    str(e),
                )
                return

            # Step 4: Enrich with LLM-extracted metadata
            try:
                from app.services.enrichment import EnrichmentService

                enricher = EnrichmentService()
                await enricher.enrich_document(doc)
                logger.info(
                    "Document %s enriched",
                    doc.document_id,
                )
            except Exception as e:
                logger.warning(
                    "Enrichment failed for document %s (non-blocking): %s",
                    doc.document_id,
                    str(e),
                )

            # Parser trigger placeholder - will be implemented in task 3.1
            # await parser_service.extract_text(doc)

            # Chunker trigger placeholder - will be implemented in task 3.2
            # await chunker_service.chunk_document(doc)
        else:
            doc.processing_status = ProcessingStatus.DOWNLOAD_FAILED
            doc.error_message = f"PDF download failed for URL: {doc.pdf_url}"
            doc.updated_at = datetime.now(timezone.utc)
            await doc.save()
            logger.error(
                "Document %s download failed, marked as download_failed",
                doc.document_id,
            )

    def _generate_fallback_id(self, title: str, pub_date: date) -> str:
        """Generate a deterministic fallback document ID.

        Produces SHA-256 hex digest from the concatenation of
        title and publication date ISO format string.

        Args:
            title: Document title string.
            pub_date: Publication date.

        Returns:
            SHA-256 hex digest string.
        """
        content = f"{title}{pub_date.isoformat()}"
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    def _validate_extraction_result(
        self, page_html_size: int, docs_found: int
    ) -> None:
        """Emit warning if large HTML page yields zero documents.

        Indicates potential site structure change requiring config update.

        Args:
            page_html_size: Size of the page HTML in bytes.
            docs_found: Number of documents extracted from the page.
        """
        if page_html_size > 5120 and docs_found == 0:
            logger.warning(
                "Site structure may have changed: HTML size=%d bytes "
                "but zero documents extracted. Check Scrape_Config selectors.",
                page_html_size,
            )

    def _extract_document_id_from_url(self, url: str) -> Optional[str]:
        """Extract IRDAI document ID from a URL.

        Handles URLs like "?documentId=9681522" or similar patterns.

        Args:
            url: URL string to parse.

        Returns:
            Document ID string if found, else None.
        """
        try:
            parsed = urlparse(url)
            params = parse_qs(parsed.query)

            # Try common parameter names
            for param_name in ("documentId", "documentid", "id", "docId"):
                if param_name in params:
                    return params[param_name][0]

            # Try case-insensitive match
            for key, values in params.items():
                if key.lower() == "documentid":
                    return values[0]

            return None
        except Exception:
            return None

    def _matches_date_filter(
        self,
        pub_date: Optional[date],
        year: Optional[int],
        month: Optional[int],
    ) -> bool:
        """Check if a publication date matches the year/month filter.

        If no filter is provided, all dates match. If a date cannot be
        determined, the document is included (benefit of the doubt).

        Args:
            pub_date: Document publication date (may be None).
            year: Year filter (may be None).
            month: Month filter (may be None).

        Returns:
            True if the document matches the filter.
        """
        # No filter provided - include all
        if year is None and month is None:
            return True

        # No date available - include by default
        if pub_date is None:
            return True

        # Check year filter
        if year is not None and pub_date.year != year:
            return False

        # Check month filter
        if month is not None and pub_date.month != month:
            return False

        return True

    def _parse_date(self, date_text: str) -> Optional[date]:
        """Parse a date string from the IRDAI website.

        Tries multiple common date formats.

        Args:
            date_text: Raw date text from the page.

        Returns:
            Parsed date or None if parsing fails.
        """
        # Clean the date text
        date_text = date_text.strip()
        if not date_text:
            return None

        # Try common formats
        formats = [
            "%d/%m/%Y",
            "%d-%m-%Y",
            "%Y-%m-%d",
            "%d %b %Y",
            "%d %B %Y",
            "%b %d, %Y",
            "%B %d, %Y",
            "%d.%m.%Y",
        ]

        for fmt in formats:
            try:
                return datetime.strptime(date_text, fmt).date()
            except ValueError:
                continue

        logger.warning("Could not parse date: %s", date_text)
        return None

    def _parse_applicability(self, text: str) -> Optional[Applicability]:
        """Parse applicability value from text.

        Args:
            text: Raw applicability text from the page.

        Returns:
            Applicability enum value or None.
        """
        if not text:
            return None

        text_lower = text.strip().lower()
        mapping = {
            "life": Applicability.LIFE,
            "non-life": Applicability.NON_LIFE,
            "non life": Applicability.NON_LIFE,
            "health": Applicability.HEALTH,
            "all": Applicability.ALL,
        }

        for key, value in mapping.items():
            if key in text_lower:
                return value

        return None

    async def _process_discovered_document(
        self, doc_meta: DocumentMetadata, job: ScrapeJob
    ) -> None:
        """Process a single discovered document: check existence, create, download.

        Args:
            doc_meta: Extracted document metadata.
            job: The current ScrapeJob for metrics tracking.
        """
        # Skip if document already exists
        existing = await RegulationDocument.find_one(
            RegulationDocument.document_id == doc_meta.document_id
        )
        if existing:
            job.documents_skipped += 1
            await job.save()
            return

        # Create new RegulationDocument record with status=pending
        doc = RegulationDocument(
            document_id=doc_meta.document_id,
            title_english=doc_meta.title_english,
            title_hindi=doc_meta.title_hindi,
            category=doc_meta.category or Category.CIRCULAR,
            publication_date=doc_meta.publication_date or date.today(),
            reference_number=doc_meta.reference_number,
            pdf_url=doc_meta.pdf_url,
            department=doc_meta.department,
            applicability=doc_meta.applicability,
            processing_status=ProcessingStatus.PENDING,
            created_at=datetime.now(timezone.utc),
            updated_at=datetime.now(timezone.utc),
        )
        await doc.insert()

        # Process the document (download PDF)
        await self._process_document(doc)

        if doc.processing_status == ProcessingStatus.DOWNLOADED:
            job.documents_downloaded += 1
        elif doc.processing_status == ProcessingStatus.DOWNLOAD_FAILED:
            job.errors_count += 1
            job.error_details.append(
                ErrorDetail(
                    document_id=doc.document_id,
                    error=doc.error_message or "Download failed",
                    stage="download",
                )
            )

        await job.save()

    async def _update_scraper_state(self, success: bool) -> None:
        """Update the global ScraperState singleton.

        Args:
            success: True if the job completed successfully, False if it failed.
        """
        state = await ScraperState.find_one()
        if state is None:
            state = ScraperState()
            await state.insert()

        now = datetime.now(timezone.utc)
        if success:
            state.last_successful_scrape = now
            # Update total document count
            total = await RegulationDocument.count()
            state.total_documents = total
        else:
            state.last_failed_scrape = now

        await state.save()
