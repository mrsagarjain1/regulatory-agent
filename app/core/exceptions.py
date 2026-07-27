"""Application error hierarchy for structured API error responses."""


class AppError(Exception):
    """Base application error with error_code and HTTP status_code."""

    error_code: str = "INTERNAL_ERROR"
    status_code: int = 500

    def __init__(self, detail: str = "An unexpected error occurred"):
        self.detail = detail
        super().__init__(detail)


class DocumentNotFoundError(AppError):
    """Raised when a requested document does not exist."""

    error_code: str = "DOCUMENT_NOT_FOUND"
    status_code: int = 404

    def __init__(self, detail: str = "Document not found"):
        super().__init__(detail)


class DocumentNotProcessedError(AppError):
    """Raised when a document has not completed processing."""

    error_code: str = "DOCUMENT_NOT_PROCESSED"
    status_code: int = 422

    def __init__(self, detail: str = "Document has not completed processing"):
        super().__init__(detail)


class ScraperConflictError(AppError):
    """Raised when a scrape job is already running."""

    error_code: str = "SCRAPER_JOB_RUNNING"
    status_code: int = 409

    def __init__(self, detail: str = "A scrape job is already running"):
        super().__init__(detail)


class InvalidParameterError(AppError):
    """Raised when a request parameter is invalid."""

    error_code: str = "INVALID_PARAMETER"
    status_code: int = 400

    def __init__(self, detail: str = "Invalid parameter"):
        super().__init__(detail)


class ExtractionFailedError(AppError):
    """Raised when text extraction from a document fails."""

    error_code: str = "EXTRACTION_FAILED"
    status_code: int = 500

    def __init__(self, detail: str = "Text extraction failed"):
        super().__init__(detail)


class LLMTimeoutError(AppError):
    """Raised when the LLM service does not respond within the time limit."""

    error_code: str = "LLM_TIMEOUT"
    status_code: int = 504

    def __init__(self, detail: str = "LLM request timed out"):
        super().__init__(detail)
