# AI Observability & Conversation Intelligence Platform V2

A schema-driven conversation intelligence and analytics engine built to ingest, classify, reconstruct, and analyze multi-turn LLM agent execution traces from LangSmith.

---

## 📖 Core Philosophy & Architecture

Raw execution traces from LLM architectures are noisy, highly variable, and platform-dependent. The primary challenge is not the analysis itself, but representing this data in a standardized, reusable structure. 

This platform uses a **two-tiered schema hierarchy** to normalize execution data before any downstream analysis runs:
1. **Node Schemas**: Atomic components representing individual actions (`LLM`, `Retriever`, `Tool`, `API`, `Router`, `Classifier`, `Post-Processor`, etc.).
2. **Trace Schemas**: Multi-node structural patterns representing the architecture of the execution thread (e.g., `RAG_QA`, `Linear_Agent`, `Iterative_Agent`, `Simple_Chat`).

By mapping messy, unstructured execution sequences to standard schemas, the platform's analytical pipelines (intent, outcome, failure analysis) can run universally on any agent or application trace.

---

## 🚀 Key Features

* **Resilient Dual-Provider LLM Orchestrator**: Uses **Groq** (`llama-3.3-70b-versatile`) as the primary analysis engine with a fully automatic fallback to **OpenRouter** (`openai/gpt-oss-120b:free`).
* **Instant Provider Bailout**: Detects `401 Unauthorized` or invalid API keys immediately and bails out to the fallback provider without wasting retry quotas.
* **JSON Resilience**: Includes a custom JSON sanitizing and markdown-cleaning engine to extract valid structured payloads from free-tier models.
* **Schema-Driven Pipeline Execution**: Performs targeted analysis (Intent, Outcome, Failure, Friction, Retrieval Quality, Tool Health, Root Cause) depending on the trace schema.
* **Automated Batch Processing & Report Extraction**: Periodically processes new runs, aggregates metrics, generates Engineering Insights & Product Analytics reports, and saves them to MongoDB.
* **Production-Ready FastAPI Routing**: Implements the complete set of specification endpoints with robust filtering and sub-resource expansion.

---

## 🛠️ Setup & Installation

### 1. Prerequisites
* Python 3.10+
* MongoDB running locally or a MongoDB Atlas connection string.

### 2. Install Dependencies
Clone the repository and install the requirements:
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Environment Variables
Create a `.env` file in the root directory:
```env
# LangSmith Configuration
LANGSMITH_API_KEY=your_langsmith_api_key
LANGSMITH_PROJECT_NAME=qa
LANGSMITH_BASE_URL=https://api.smith.langchain.com

# LLM Providers (Groq with OpenRouter Fallback)
GROQ_API_KEY=your_groq_api_key
OPENROUTER_API_KEY=your_openrouter_api_key

# MongoDB Connection
MONGODB_URI=mongodb://localhost:27017
MONGODB_DB_NAME=v2_ai_observability

# Platform Config
BATCH_INTERVAL_HOURS=24
THREAD_GAP_MINUTES=30
LOG_LEVEL=INFO
```

---

## 💻 Running the Platform

### Start the FastAPI Web Server
```bash
uvicorn main:app --reload
```

### Run the Smoke Test Suite
The smoke test verifies MongoDB connectivity, indexes, schema registry, trace ingestion, analysis pipelines, metrics extraction, and API endpoints:
```bash
python scripts/smoke_test.py
```

---

## 📡 API Reference

### Jobs & Ingestion
* `POST /api/v1/jobs/run` - Manually trigger the batch trace ingestion, classification, analysis, and report generation pipeline.

### Threads & Execution Views
* `GET /api/v1/threads` - List classified conversation threads. Supports filters: `trace_schema_id`, `status`, `outcome`, and `limit`.
* `GET /api/v1/threads/{thread_id}` - Fetch detailed metadata, turns, and nodes for a specific thread.
* `GET /api/v1/threads/{thread_id}/nodes` - Fetch the execution view (classified nodes list) of a thread.
* `GET /api/v1/threads/{thread_id}/turns` - Fetch the conversational view (turns and roles list) of a thread.

### Metrics & Analytics
* `GET /api/v1/metrics/summary` - Get global aggregate metrics.
* `GET /api/v1/metrics/{thread_id}` - Get execution metrics (token usage, latency breakdown by node type, error rates) for a specific thread.

### Reports
* `GET /api/v1/reports/latest` - Fetch the latest combined engineering and product executive reports.
* `GET /api/v1/reports/engineering` - Get the engineering-focused report.
* `GET /api/v1/reports/product` - Get the product-focused report.
* `GET /api/v1/reports/trends` - Alias for `/reports/latest` returning recent operational trends.

### Registry
* `GET /api/v1/schemas/traces` - List registered trace schemas.
* `GET /api/v1/schemas/nodes` - List registered node types.
* `GET /health` - Health check.
