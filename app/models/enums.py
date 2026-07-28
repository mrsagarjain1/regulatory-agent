"""Enum definitions for the IRDAI Regulation Agent."""

from enum import Enum


class Category(str, Enum):
    """Classification of a regulation document."""

    CIRCULAR = "Circular"
    NOTIFICATION = "Notification"
    GUIDELINE = "Guideline"
    MASTER_CIRCULAR = "Master_Circular"
    EXPOSURE_DRAFT = "Exposure_Draft"
    ORDER = "Order"
    ACT = "Act"
    RULE = "Rule"
    REGULATION = "Regulation"
    NOTICE = "Notice"
    AML_CFT = "AML_CFT"


class Applicability(str, Enum):
    """Insurance sector a regulation applies to."""

    LIFE = "Life"
    NON_LIFE = "Non-Life"
    HEALTH = "Health"
    ALL = "All"


class Language(str, Enum):
    """Detected language of a regulation document."""

    ENGLISH = "English"
    HINDI = "Hindi"
    BILINGUAL = "Bilingual"


class ProcessingStatus(str, Enum):
    """State of a regulation document in the ingestion pipeline."""

    PENDING = "pending"
    DOWNLOAD_FAILED = "download_failed"
    DOWNLOADED = "downloaded"
    EXTRACTION_FAILED = "extraction_failed"
    EXTRACTED = "extracted"
    CHUNKED = "chunked"


class JobStatus(str, Enum):
    """Status of a scrape job."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
