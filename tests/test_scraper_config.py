"""Tests for the scrape configuration loader and validation."""

import hashlib
import json
import tempfile
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.services.scraper_config import (
    ScrapeConfig,
    compute_config_hash,
    load_scrape_config,
)


VALID_CONFIG = {
    "base_url": "https://irdai.gov.in/",
    "listing_pages": [
        {
            "category": "Circular",
            "url_template": "/circulars?page={page}",
            "selectors": {
                "document_row": "table.views-table tbody tr",
                "title_english": "td.views-field-title a",
                "publication_date": "td.views-field-field-date",
                "reference_number": "td.views-field-field-reference-number",
                "pdf_link": "td.views-field-field-attachment a",
                "department": "td.views-field-field-department",
                "applicability": "td.views-field-field-applicability",
            },
            "pagination": {
                "next_selector": "li.pager__item--next a",
                "max_pages": 100,
            },
        }
    ],
    "request_config": {
        "timeout_ms": 30000,
        "user_agent": "IRDAIRegulationBot/1.0",
    },
}


@pytest.fixture
def valid_config_file(tmp_path: Path) -> Path:
    """Create a temporary valid config file."""
    config_file = tmp_path / "scrape_config.json"
    config_file.write_text(json.dumps(VALID_CONFIG), encoding="utf-8")
    return config_file


class TestLoadScrapeConfig:
    """Tests for load_scrape_config function."""

    def test_loads_valid_config(self, valid_config_file: Path):
        config = load_scrape_config(str(valid_config_file))

        assert isinstance(config, ScrapeConfig)
        assert config.base_url == "https://irdai.gov.in/"
        assert len(config.listing_pages) == 1
        assert config.listing_pages[0].category.value == "Circular"
        assert config.listing_pages[0].url_template == "/circulars?page={page}"
        assert config.listing_pages[0].selectors.document_row == "table.views-table tbody tr"
        assert config.listing_pages[0].pagination.next_selector == "li.pager__item--next a"
        assert config.listing_pages[0].pagination.max_pages == 100
        assert config.request_config.timeout_ms == 30000
        assert config.request_config.user_agent == "IRDAIRegulationBot/1.0"

    def test_raises_file_not_found_for_missing_file(self):
        with pytest.raises(FileNotFoundError, match="not found at"):
            load_scrape_config("/nonexistent/path/config.json")

    def test_raises_validation_error_for_invalid_schema(self, tmp_path: Path):
        config_file = tmp_path / "bad_config.json"
        config_file.write_text(json.dumps({"invalid": "data"}), encoding="utf-8")

        with pytest.raises(ValidationError):
            load_scrape_config(str(config_file))

    def test_raises_validation_error_for_invalid_category(self, tmp_path: Path):
        bad_config = VALID_CONFIG.copy()
        bad_config["listing_pages"] = [
            {
                "category": "InvalidCategory",
                "url_template": "/test",
                "selectors": {},
                "pagination": {"next_selector": "a.next", "max_pages": 10},
            }
        ]
        config_file = tmp_path / "bad_category.json"
        config_file.write_text(json.dumps(bad_config), encoding="utf-8")

        with pytest.raises(ValidationError):
            load_scrape_config(str(config_file))

    def test_handles_optional_selectors(self, tmp_path: Path):
        minimal_config = {
            "base_url": "https://example.com",
            "listing_pages": [
                {
                    "category": "Notification",
                    "url_template": "/notifications?page={page}",
                    "selectors": {},
                    "pagination": {"next_selector": "a.next", "max_pages": 50},
                }
            ],
            "request_config": {"timeout_ms": 5000, "user_agent": "TestBot/1.0"},
        }
        config_file = tmp_path / "minimal_config.json"
        config_file.write_text(json.dumps(minimal_config), encoding="utf-8")

        config = load_scrape_config(str(config_file))

        assert config.listing_pages[0].selectors.document_row is None
        assert config.listing_pages[0].selectors.title_english is None
        assert config.listing_pages[0].selectors.pdf_link is None

    def test_multiple_listing_pages(self, tmp_path: Path):
        multi_config = VALID_CONFIG.copy()
        multi_config["listing_pages"] = [
            {
                "category": "Circular",
                "url_template": "/circulars?page={page}",
                "selectors": {"document_row": "tr"},
                "pagination": {"next_selector": "a.next", "max_pages": 100},
            },
            {
                "category": "Guideline",
                "url_template": "/guidelines?page={page}",
                "selectors": {"document_row": "div.row"},
                "pagination": {"next_selector": "a.next", "max_pages": 50},
            },
        ]
        config_file = tmp_path / "multi_config.json"
        config_file.write_text(json.dumps(multi_config), encoding="utf-8")

        config = load_scrape_config(str(config_file))

        assert len(config.listing_pages) == 2
        assert config.listing_pages[0].category.value == "Circular"
        assert config.listing_pages[1].category.value == "Guideline"


class TestComputeConfigHash:
    """Tests for compute_config_hash function."""

    def test_computes_correct_sha256(self, valid_config_file: Path):
        expected_hash = hashlib.sha256(
            valid_config_file.read_bytes()
        ).hexdigest()

        result = compute_config_hash(str(valid_config_file))

        assert result == expected_hash

    def test_raises_file_not_found_for_missing_file(self):
        with pytest.raises(FileNotFoundError, match="not found at"):
            compute_config_hash("/nonexistent/path/config.json")

    def test_same_content_produces_same_hash(self, tmp_path: Path):
        content = json.dumps(VALID_CONFIG)
        file1 = tmp_path / "config1.json"
        file2 = tmp_path / "config2.json"
        file1.write_text(content, encoding="utf-8")
        file2.write_text(content, encoding="utf-8")

        assert compute_config_hash(str(file1)) == compute_config_hash(str(file2))

    def test_different_content_produces_different_hash(self, tmp_path: Path):
        file1 = tmp_path / "config1.json"
        file2 = tmp_path / "config2.json"
        file1.write_text(json.dumps(VALID_CONFIG), encoding="utf-8")

        modified = VALID_CONFIG.copy()
        modified["base_url"] = "https://different.url/"
        file2.write_text(json.dumps(modified), encoding="utf-8")

        assert compute_config_hash(str(file1)) != compute_config_hash(str(file2))
