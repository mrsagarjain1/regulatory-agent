# IRDAI Regulation AI Agent

AI-powered backend that scrapes, indexes, and provides intelligent access to regulations published by the Insurance Regulatory and Development Authority of India (IRDAI).

## What it does

- **Scrapes** regulation documents (circulars, notifications, guidelines, orders, exposure drafts) from [irdai.gov.in](https://irdai.gov.in/)
- **Downloads and stores** PDF files in MongoDB GridFS
- **Extracts text** from PDFs using PyMuPDF (with Tesseract OCR fallback for scanned documents)
- **Chunks and embeds** text using MongoDB Atlas Automated Embedding (Voyage-4)
- **AI Agent** answers natural language questions about IRDAI regulations using RAG (DeepSeek-V4)
- **Scheduled scraping** keeps the database current with new publications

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

## Usage Examples

### Ask a question
```bash
curl -X POST http://localhost:8000/api/v1/agent/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the IRDAI cyber security guidelines?"}'
```

### Trigger a scrape (filtered)
```bash
curl -X POST http://localhost:8000/api/v1/scraper/trigger \
  -H "Content-Type: application/json" \
  -d '{"category": "Circular", "year": 2026, "month": 7}'
```

### List regulations
```bash
curl "http://localhost:8000/api/v1/regulations?category=Circular&year=2026"
```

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

## Atlas Setup

1. Create an M0 (free) cluster
2. Create Atlas Search index on `regulations` collection (`regulations_search_index`)
3. Create Atlas Vector Search index with Automated Embedding on `regulation_chunks` collection (`regulation_chunks_vector_index`)

See docs for detailed index JSON definitions.

## Architecture

```
Client → FastAPI → Agent Service (RAG)
                 → Scraper Service → IRDAI Website
                 → Parser Service → PyMuPDF/Tesseract
                 → Chunker Service → MongoDB
                 ↕
           MongoDB Atlas (metadata + GridFS + Vector Search + Atlas Search)
                 ↕
           DeepSeek-V4 (LLM)
```

## License

MIT
