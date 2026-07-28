"""Enrichment service for extracting structured metadata from regulation documents using LLM."""

import json
import logging
from datetime import datetime

import openai

from app.core.config import get_settings
from app.models.documents import RegulationDocument

logger = logging.getLogger(__name__)

ENRICHMENT_PROMPT = """You are an expert on IRDAI (Insurance Regulatory and Development Authority of India) regulations.

Analyze the following regulation document text and extract structured metadata. Return a JSON object with these exact fields:

{{
  "date_of_applicability": "The date when this regulation comes into force/effect (e.g., '01-04-2024'). Return null if not mentioned.",
  "line_of_business": ["Array of applicable lines: choose from 'Life', 'General', 'Health', 'Motor', 'Marine', 'Fire', 'Reinsurance', 'All'. Return ['All'] if it applies to all."],
  "applicability_entities": "Specific entities this applies to (e.g., 'All life insurers', 'General insurance companies', 'Insurance brokers'). Return null if not clear.",
  "action_items": ["Array of specific actions regulated entities must take. Each item should be a short sentence. Return empty array if none."],
  "repeals_regulation": "If this document supersedes/replaces/repeals another regulation, provide that regulation's name or reference number. Return null if it doesn't repeal anything.",
  "summary": "A 2-3 sentence summary of the regulation's purpose and key requirements."
}}

Rules:
- Return ONLY valid JSON, no other text
- Use null for fields where information is not available in the document
- Be concise and factual
- Extract only what is explicitly stated in the text"""


class EnrichmentService:
    """Extracts structured metadata from regulation documents using LLM."""

    def __init__(self):
        settings = get_settings()
        self._client = openai.AsyncOpenAI(
            api_key=settings.DEEPSEEK_API_KEY,
            base_url=settings.LLM_BASE_URL,
        )
        self._model = settings.LLM_MODEL
        self._temperature = settings.LLM_TEMPERATURE

    async def enrich_document(self, doc: RegulationDocument) -> RegulationDocument:
        """Extract and store enriched metadata for a regulation document.

        Args:
            doc: RegulationDocument with full_text available.

        Returns:
            Updated RegulationDocument with enriched fields.
        """
        if not doc.full_text:
            logger.warning("Cannot enrich document %s: no full_text", doc.document_id)
            return doc

        # Use first 3000 tokens worth of text to stay within limits
        text_for_enrichment = doc.full_text[:12000]  # ~3000 tokens

        try:
            response = await self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": ENRICHMENT_PROMPT},
                    {"role": "user", "content": f"Document Title: {doc.title_english}\nCategory: {doc.category.value}\n\n--- Document Text ---\n{text_for_enrichment}\n--- End ---"},
                ],
                temperature=self._temperature,
                response_format={"type": "json_object"},
                timeout=30,
            )

            response_text = response.choices[0].message.content or "{}"
            data = json.loads(response_text)

            # Update document fields
            doc.date_of_applicability = data.get("date_of_applicability")
            doc.line_of_business = data.get("line_of_business") or []
            doc.applicability_entities = data.get("applicability_entities")
            doc.action_items = data.get("action_items") or []
            doc.repeals_regulation = data.get("repeals_regulation")
            doc.summary = data.get("summary")

            # If this doc repeals something, mark it
            if doc.repeals_regulation:
                doc.repealed = False  # This doc is NOT repealed, it repeals another

            doc.enriched = True
            doc.updated_at = datetime.utcnow()
            await doc.save()

            logger.info(
                "Enriched document %s: line_of_business=%s, actions=%d",
                doc.document_id,
                doc.line_of_business,
                len(doc.action_items),
            )

        except json.JSONDecodeError as e:
            logger.error("Failed to parse enrichment JSON for %s: %s", doc.document_id, e)
        except openai.APITimeoutError:
            logger.error("Enrichment LLM timeout for %s", doc.document_id)
        except Exception as e:
            logger.error("Enrichment failed for %s: %s", doc.document_id, e)

        return doc
