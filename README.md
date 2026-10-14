# IRDAI Regulation AI Agent

AI-powered backend that scrapes, indexes, and provides intelligent access to regulations published by the Insurance Regulatory and Development Authority of India (IRDAI).

> **Frontend UI**: This is the backend API. For the web interface, see [ui-regulatory-agent](https://github.com/mrsagarjain1/ui-regulatory-agent).

## What it does

- **Scrapes** regulation documents (circulars, notifications, guidelines, orders, exposure drafts, regulations, acts, rules, notices) from [irdai.gov.in](https://irdai.gov.in/)
- **Downloads and stores** PDF files in MongoDB GridFS
- **Extracts text** from PDFs using PyMuPDF (with Tesseract OCR fallback for scanned documents)
- **Chunks and embeds** text using MongoDB Atlas Automated Embedding (Voyage-4)
- **Enriches** documents with LLM-extracted metadata (line of business, action items, applicability)
- **AI Agent** answers natural language questions about IRDAI regulations using RAG (DeepSeek-V4)
- **Scheduled scraping** keeps the database current with new publications.

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Backend | FastAPI (Python 3.11+) |
| Database | MongoDB Atlas |
| Vector Search | MongoDB Atlas Vector Search + Automated Embedding (Voyage-4) |
| Full-Text Search | MongoDB Atlas Search (Lucene) |
| File Storage | MongoDB GridFS |
| LLM | DeepSeek-V4 (OpenAI-compatible API) |
| Scraper | Playwright (headless Chromium) |
| PDF Parsing | PyMuPDF + Tesseract OCR |
| Scheduler | APScheduler |
| ODM | Beanie (async, Pydantic-native) |

## Quick Start

### Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) (Python package manager)
- MongoDB Atlas account (free M0 tier works)
- DeepSeek API key
- Tesseract OCR (for scanned PDFs)

### Setup

```bash
# Clone
git clone <repo-url>
cd regulatory-agent

# Install dependencies
uv sync

# Install Playwright browsers
uv run playwright install chromium

# Configure environment
cp .env.example .env
# Edit .env with your MongoDB URI and DeepSeek API key

# Run
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### Docker

```bash
docker-compose up
```

## API Endpoints

### Regulations
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/v1/regulations` | List regulations (filter by year, month, category) |
| GET | `/api/v1/regulations/{id}` | Get regulation detail |
| GET | `/api/v1/regulations/{id}/download` | Download original PDF |
| POST | `/api/v1/regulations/{id}/reprocess` | Reprocess a document |

### Scraper
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/v1/scraper/trigger` | Trigger a scrape job |
| GET | `/api/v1/scraper/status` | Get scraper status |
| GET | `/api/v1/scraper/history` | Scrape job history |
| POST | `/api/v1/scraper/reprocess-failed` | Reprocess all failed documents |

### AI Agent
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/v1/agent/query` | Ask a question about regulations |
| POST | `/api/v1/agent/summarize/{id}` | Summarize a regulation |
| POST | `/api/v1/agent/compare` | Compare two regulations |

### Health
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check |

## API Request/Response Examples

### Ask a question
```bash
curl -X POST http://localhost:8000/api/v1/agent/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the IRDAI cyber security guidelines?", "top_k": 5}'
```

Response:
```json
{
  "answer": "...",
  "citations": [
    {
      "document_id": "9189223",
      "title": "IRDAI Information and Cybersecurity Guidelines, 2026",
      "category": "Guideline",
      "publication_date": "2026-03-04"
    }
  ]
}
```

### Summarize a document
```bash
curl -X POST http://localhost:8000/api/v1/agent/summarize/9658463
```

No request body needed. The document ID is in the URL path.

Response:
```json
{
  "document_id": "9658463",
  "title": "Circular - Clarifications on implementation of Indian Accounting Standards",
  "summary": {
    "key_provisions": "...",
    "applicability": "...",
    "effective_date": "...",
    "compliance_requirements": "..."
  },
  "partial_document": false
}
```

### Compare two documents
```bash
curl -X POST http://localhost:8000/api/v1/agent/compare \
  -H "Content-Type: application/json" \
  -d '{"document_id_1": "9658463", "document_id_2": "9122615"}'
```

Response:
```json
{
  "document_id_1": "9658463",
  "document_id_2": "9122615",
  "title_1": "...",
  "title_2": "...",
  "comparison": {
    "common_provisions": "...",
    "differences": "...",
    "superseded_clauses": "...",
    "effective_date_changes": "..."
  },
  "partial_documents": []
}
```

### Trigger a scrape
```bash
curl -X POST http://localhost:8000/api/v1/scraper/trigger \
  -H "Content-Type: application/json" \
  -d '{"year": 2026}'
```

Optional filters: `year`, `month`, `category`. Omit body for a full scrape.

### List regulations
```bash
curl "http://localhost:8000/api/v1/regulations?category=Circular&year=2026"
```

## Scraped Categories

| Category | URL Path | Description |
|----------|----------|-------------|
| Circular | `/circulars` | Regulatory circulars |
| Notification | `/notifications` | Official notifications |
| Guideline | `/guidelines` | Industry guidelines |
| Exposure_Draft | `/exposure-drafts` | Consultation papers and draft regulations |
| Order | `/orders1` | Regulatory orders |
| Act | `/acts` | Insurance acts |
| Rule | `/rules` | Insurance rules |
| Regulation | `/consolidated-gazette-notified-regulations` | Gazette-notified regulations |
| Notice | `/notices1` | Public notices |

The scraper uses CSS class-based selectors (`td.table-col-shortDesc`, `td.table-col-lastUpdated`, `td.table-col-documents`) and direct URL-based pagination via Playwright.

## Configuration

All configuration is via environment variables (`.env` file). See `.env.example` for all options.

Key variables:
- `MONGODB_URI` — MongoDB Atlas connection string
- `DEEPSEEK_API_KEY` — DeepSeek API key
- `LLM_MODEL` — LLM model name (default: `deepseek-chat`)
- `LLM_TEMPERATURE` — Response creativity (default: 0.3, use 0.0 for factual)
- `SCRAPE_INTERVAL_HOURS` — Auto-scrape interval (default: 24)
- `SIMILARITY_THRESHOLD` — Vector search minimum score (default: 0.3)
- `CHUNK_MAX_TOKENS` — Max tokens per chunk (default: 500)
- `TESSERACT_CMD` — Path to Tesseract binary (default: `C:\Program Files\Tesseract-OCR\tesseract.exe`)

## Atlas Setup

1. Create an M0 (free) cluster
2. Create Atlas Search index on `regulations` collection (`regulations_search_index`)
3. Create Atlas Vector Search index with Automated Embedding on `regulation_chunks` collection (`regulation_chunks_vector_index`)

See docs for detailed index JSON definitions.

## Architecture

```
Client → FastAPI → Agent Service (RAG)
                 → Scraper Service → IRDAI Website (Playwright)
                 → Parser Service → PyMuPDF/Tesseract
                 → Chunker Service → MongoDB
                 → Enrichment Service → DeepSeek (metadata extraction)
                 ↕
           MongoDB Atlas (metadata + GridFS + Vector Search + Atlas Search)
                 ↕
           DeepSeek-V4 (LLM)
```

## Pipeline Flow

```
Scrape → Download PDF → Extract Text → Chunk → Enrich (LLM) → Store
                                                                  ↓
                                          Query → Vector Search → RAG → Answer
```

## Related Repositories

| Repository | Description |
|-----------|-------------|
| [ui-regulatory-agent](https://github.com/mrsagarjain1/ui-regulatory-agent) | Next.js frontend — chat, browse regulations, compare, and administer scraping |
| [regulatory-agent](https://github.com/mrsagarjain1/regulatory-agent) | This repo — FastAPI backend, scraper, AI agent |

## Running the Full Stack

```bash
# Terminal 1 — Backend
cd regulatory-agent
cp .env.example .env   # configure MongoDB URI + DeepSeek key
uv sync
uv run playwright install chromium
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000

# Terminal 2 — Frontend
cd ui-regulatory-agent
npm install
echo "NEXT_PUBLIC_API_BASE_URL=http://localhost:8000" > .env
npm run dev
```

Then open [http://localhost:3000](http://localhost:3000).

## License

MIT
