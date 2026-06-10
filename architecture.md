# System Architecture and Execution Walkthrough

This document provides a detailed, in-depth guide to the architecture, data flow, and execution pipelines of the AI Observability & Conversation Intelligence Platform (V2). It serves as a dry run manual and debugging guide for engineers.

---

## 🏗️ 1. High-Level Architectural Concepts

The platform's core design revolves around a **two-tiered normalization hierarchy** to standardize messy, highly variable LLM execution traces from LangSmith before executing any downstream analysis:

1. **Node Schemas**: Mapping atomic trace executions (e.g., individual tool calls, API calls, LLM invocations, or routing steps) into standard types (`NodeType`).
2. **Trace Schemas**: Structuring sequence patterns of these nodes into execution schemas (`TraceSchemaId`), such as retrieval-augmented generation (RAG) QA, linear agents, or iterative routing pipelines.

Standardizing traces into normalized schemas allows analytical engines (intent detection, failure analysis, friction monitoring) to execute uniformly across different agent systems.

```mermaid
graph TD
    A[Raw LangSmith Traces] --> B[Thread Builder & Heuristics]
    B --> C[Node-Level Classifier]
    C --> D[Trace-Level Pattern Classifier]
    D --> E[Normalized ClassifiedThread Schema]
    E --> F[Schema-Aware Analysis Orchestrator]
    E --> G[Operational Metrics Extractor]
    F --> H[MongoDB: classified_threads & analysis_results]
    G --> I[MongoDB: thread_metrics]
    H & I --> J[Aggregator & Report Generator]
    J --> K[MongoDB: reports]
```

---

## 🔄 2. End-to-End Data Ingestion & Analysis Flow (The Dry Run)

This section maps out a dry run of the system, stepping through the codebase sequentially as a batch job executes.

### 📅 Stage A: Job Triggering
* **Automatic Schedule**: Managed by `lifespan` in [main.py](main.py#L23-L61) using `AsyncIOScheduler`. Runs `run_batch_job` periodically based on the `BATCH_INTERVAL_HOURS` environment variable.
* **Manual Request**: Triggered via `POST /api/v1/jobs/run` in [main.py](main.py#L89-L103). It schedules an immediate job execution using a `DateTrigger`.

---

### 📥 Stage B: Ingesting & Grouping Raw Runs
1. **Fetching Runs**: In [scheduler/batch_job.py](scheduler/batch_job.py#L89), the system calls `fetch_completed_runs` from [ingestion/sources/langsmith_source.py](ingestion/sources/langsmith_source.py#L134-L167).
   - Authenticates with LangSmith API using `LANGSMITH_API_KEY` and `LANGSMITH_BASE_URL`.
   - Fetches completed runs from the target `LANGSMITH_PROJECT_NAME` within the timeframe (`hours_back`).
   - Normalizes raw payload shapes (inputs, outputs, latency, tags, child runs) using `_convert_run`.
2. **Grouping into Threads**: In [scheduler/batch_job.py](scheduler/batch_job.py#L92), `group_runs_by_thread` in [ingestion/thread_builder.py](ingestion/thread_builder.py#L42-L97) groups runs:
   - **Primary**: Groups runs sharing a `thread_id` or `trace_id` metadata tag.
   - **Heuristic fallback**: If IDs are missing, runs are grouped by `session_id`. Within a session, runs are sorted chronologically and split into synthetic threads if a gap of more than `settings.thread_gap_minutes` (e.g. 30 minutes) occurs.

---

### 🏷️ Stage C: Normalization & Classification
For each identified thread group:

1. **Node Classification**: In [scheduler/batch_job.py](scheduler/batch_job.py#L102), the system classifies every node in the thread via `classify_nodes` in [ingestion/classifier/node_classifier.py](ingestion/classifier/node_classifier.py#L443-L490).
   - **Rule-Based Pass**: Uses `RULE_BASED_NODE_CLASSIFICATION` matching rules (conditions on `run_type`, name keywords, and child structures) to determine a `NodeType` (e.g., `llm`, `retriever`, `tool`, `api`, `router`).
   - **LLM Disambiguation Fallback**: If a node's classification confidence is below the threshold (`settings.node_classification_confidence_threshold`), it is sent to `disambiguate_nodes` in [ingestion/classifier/llm_disambiguator.py](ingestion/classifier/llm_disambiguator.py#L78-L118). This queries the LLM (Groq / OpenRouter) to determine the canonical node type based on input/output summaries.
2. **Trace Classification**: In [scheduler/batch_job.py](scheduler/batch_job.py#L106), the ordered list of classified nodes is evaluated by `classify_trace` in [ingestion/classifier/trace_classifier.py](ingestion/classifier/trace_classifier.py#L115-L149).
   - **Pattern Matching Score**: Evaluates the presence of required node types and the absence of forbidden ones using `TRACE_SCHEMA_DEFINITIONS` in [schema_registry/trace_schemas.py](schema_registry/trace_schemas.py#L38-L119).
   - **LLM Trace Disambiguation Fallback**: If pattern-match scores fall below `settings.trace_classification_confidence_threshold`, the node types and name sequence are sent to `disambiguate_trace` in [ingestion/classifier/llm_disambiguator.py](ingestion/classifier/llm_disambiguator.py#L121-L150) for final LLM classification.
3. **Thread Construction & Insertion**:
   - `build_thread` from [ingestion/thread_builder.py](ingestion/thread_builder.py#L178-L248) builds the consolidated `ClassifiedThread` document (extracts conversation turns, identifies user goals, lists tool calls, captures timing data).
   - Saves it to MongoDB collection `classified_threads` via `insert_thread` in [storage/repositories/thread_repo.py](storage/repositories/thread_repo.py#L14-L32).

---

### 🧠 Stage D: Schema-Aware Analysis Execution
In [scheduler/batch_job.py](scheduler/batch_job.py#L122), the thread is sent to `run_analysis` in [analysis/orchestrator.py](analysis/orchestrator.py#L157-L258).

1. **Pipeline Routing**: The active trace schema determines which analysis pipelines are executed based on `PIPELINE_ROUTING`:
   ```python
   PIPELINE_ROUTING = {
       "rag_qa": ["intent", "outcome", "failure", "retrieval_quality"],
       "simple_chat": ["intent", "outcome", "failure"],
       "iterative_agent": ["intent", "outcome", "failure", "tool_health", "friction", "root_cause"],
       # ...
   }
   ```
2. **Analysis Execution**:
   - **Intent Analysis** (`analyze_intent` in [analysis/pipelines/intent_pipeline.py](analysis/pipelines/intent_pipeline.py#L37-L80)): Extracts intent categories, description, language, and confidence. Note: If the trace schema is `intent_router`, it bypasses the LLM and extracts intents directly from the classification nodes.
   - **Outcome Analysis** (`analyze_outcome` in [analysis/pipelines/outcome_pipeline.py](analysis/pipelines/outcome_pipeline.py#L55-L69)): Classifies the session outcome as `success`, `partial_success`, `failed`, `abandoned`, or `unknown`.
   - **Failure Detection** (`analyze_failure` in [analysis/pipelines/failure_pipeline.py](analysis/pipelines/failure_pipeline.py#L77-L90)): Evaluates whether errors, degradation, or hallucinations occurred.
   - **Friction Detection** (`analyze_friction` in [analysis/pipelines/friction_pipeline.py](analysis/pipelines/friction_pipeline.py#L54-L68)): Captures interaction points indicating user frustration or communication breakdowns.
   - **Root Cause Analysis** (`analyze_root_cause` in [analysis/pipelines/root_cause_pipeline.py](analysis/pipelines/root_cause_pipeline.py#L54-L78)): Runs **only if** the failure pipeline detected a failure. Isolates the failing component and issue type.
3. **Summary Generation**: Queries the LLM using `SYSTEM_SUMMARY_PROMPT` to summarize the findings. If LLM execution fails, `_build_fallback_summary` builds a programmatic summary.
4. **Analysis Persistence**: Inserts the final `AnalysisResult` document into MongoDB collection `analysis_results` via `insert_analysis` in [storage/repositories/analysis_repo.py](storage/repositories/analysis_repo.py#L14-L32).

---

### 📊 Stage E: Metrics & Reporting
1. **Metrics Ingestion**: In [scheduler/batch_job.py](scheduler/batch_job.py#L125), `extract_metrics` from [metrics/extractor.py](metrics/extractor.py#L14-L146) extracts numeric latency breakdowns, token totals, tool timeouts, and error counts. Persists to MongoDB collection `thread_metrics`.
2. **Aggregated Reports**: Once all threads are processed, [scheduler/batch_job.py](scheduler/batch_job.py#L143) triggers `_generate_and_save_reports(days_back=7)`:
   - `compute_aggregated_insights` in [aggregation/aggregator.py](aggregation/aggregator.py#L25-L200) executes MongoDB queries to compile aggregate metrics (abandonment rates, error distributions, model metrics).
   - `generate_reports` in [reports/report_generator.py](reports/report_generator.py#L66-L74) structures two distinct, executive reports:
     - **Engineering Insights**: Focused on latency, error rates, failing tool nodes, and API bottlenecks.
     - **Product Insights**: Focused on user intent distribution, friction points, model costs, and abandonment rates.
   - Saves the final output to MongoDB collection `reports` using `insert_report`.

---

## 🛡️ 3. Resilient Dual-Provider LLM Client

All analytical queries are routed through `call_groq` in [analysis/groq_client.py](analysis/groq_client.py#L138-L214). This client implements a robust fallback strategy:

```mermaid
flowchart TD
    Start([LLM Call Triggered]) --> GroqAPIKeyCheck{Is GROQ_API_KEY Set?}
    GroqAPIKeyCheck -- Yes --> TryGroq[Try Groq: llama-3.3-70b-versatile]
    GroqAPIKeyCheck -- No --> CheckORKey
    
    TryGroq --> GroqSuccess{Success?}
    TryGroq -- Permanent Error e.g., 401 --> SwitchOR[Switch to Fallback Immediately]
    TryGroq -- Rate Limit e.g., 429 --> SleepRetry[Sleep & Retry up to 3 times]
    
    SleepRetry --> RetrySuccess{Success?}
    RetrySuccess -- Yes --> Success([Return Result])
    RetrySuccess -- No --> SwitchOR
    
    GroqSuccess -- Yes --> Success
    GroqSuccess -- No --> SwitchOR
    
    SwitchOR --> CheckORKey{Is OPENROUTER_API_KEY Set?}
    CheckORKey -- Yes --> TryOpenRouter[Try OpenRouter: openai/gpt-oss-120b:free]
    CheckORKey -- No --> RaiseError[Raise GroqAnalysisError]
    
    TryOpenRouter --> ORSuccess{Success?}
    TryOpenRouter -- Transient Error --> ORRetry[Retry up to 3 times]
    
    ORRetry --> ORRetrySuccess{Success?}
    ORRetrySuccess -- Yes --> Success
    ORRetrySuccess -- No --> RaiseError
    
    ORSuccess -- Yes --> Success
    ORSuccess -- No --> RaiseError
```

### JSON Robustness & Fallback Modes
* **JSON Validation Failures**: If Groq returns a `json_validate_failed` exception, the client automatically retries by disabling `json_object` response format constraints.
* **JSON Sanitization**: `_clean_json` parses free-form string completions, stripping markdown code block backticks (e.g. ` ```json ` and ` ``` `) and extracting the outermost `{ ... }` block to ensure JSON parsing succeeds even when models ignore formatting instructions.
* **OpenRouter Constraints**: Free models on OpenRouter often do not support structured JSON mode natively. When calling the fallback provider, the client disables `use_json_mode` and relies entirely on custom system prompt enforcement + `_clean_json` parsing.

---

## 🛠️ 4. Debugging & Troubleshooting Playbook

When errors arise in production, use this structured list to identify, locate, and fix failures.

### A. Core Platform & API Routing Issues
* **Symptoms**:
  - FastAPI fails to start.
  - Health check endpoint `/health` returns `{"status": "degraded", "db": "unreachable"}`.
  - Ingestion trigger returns internal server errors.
* **Verification Steps**:
  1. Check `.env` configuration. Verify `MONGODB_URI` and `MONGODB_DB_NAME` are correctly set.
  2. Verify if MongoDB is running locally or if Atlas connections are open.
  3. Verify index creation logs. Indexing logic executes during start-up in [storage/indexes.py](storage/indexes.py#L10-L60). If it fails, start-up aborts.

### B. Ingestion / LangSmith Connector Issues
* **Symptoms**:
  - Batch job runs successfully but `processed_threads` remains `0` while `skipped_threads` and `failed_threads` are also `0`.
  - Fetch errors logged under `fetch_completed_runs`.
* **Verification Steps**:
  1. Verify `LANGSMITH_API_KEY` and `LANGSMITH_PROJECT_NAME` match your active LangSmith project.
  2. Check if runs have been registered in LangSmith within the `BATCH_INTERVAL_HOURS` window.
  3. Ensure target runs have concluded (`end_time` must be present). The platform ignores active or pending runs.
  4. Inspect [ingestion/sources/langsmith_source.py](ingestion/sources/langsmith_source.py). Run `python scripts/smoke_test.py` and review the output of **Step 04** (Fetch real runs) and **Step 08** (Group runs into threads).

### C. Classification Failures
* **Symptoms**:
  - Nodes categorized as `NodeType.UNKNOWN`.
  - Traces fall back to `TraceSchemaId.UNKNOWN` or report low confidence.
* **Verification Steps**:
  1. Check rule-based keywords in [ingestion/classifier/node_classifier.py](ingestion/classifier/node_classifier.py#L65-L166). If your orchestration framework uses custom chain names (e.g. `collect_metrics_v2` instead of `postprocess`), the rules may miss it. Add appropriate keywords to `RULE_BASED_NODE_CLASSIFICATION`.
  2. Check for LLM classification failures in [ingestion/classifier/llm_disambiguator.py](ingestion/classifier/llm_disambiguator.py#L78-L150). Verify that prompts have not been truncated and check API keys.

### D. LLM & Fallback Provider Errors
* **Symptoms**:
  - Logs show repeated `GroqAnalysisError: Both Groq and OpenRouter failed`.
  - Analyses are falling back to default objects (empty results).
* **Verification Steps**:
  1. Inspect the log files for specific HTTP response status codes.
  2. **Code 401 (Unauthorized)**: Inspect `GROQ_API_KEY` or `OPENROUTER_API_KEY`. The platform immediately switches to OpenRouter if Groq returns a 401.
  3. **Code 429 (Rate Limit / TPD Limit)**: The client waits for 8 seconds before retrying. Check your model usage limits.
  4. Check response payload sanitation. If model completions contain preamble chat text alongside JSON payloads, test the parsing of `_clean_json` in [analysis/groq_client.py](analysis/groq_client.py#L49-L64).

### E. Database Schema & Migration Issues
* **Collections & Key Indexes**:
  - `classified_threads`: Unique index on `thread_id`. Sorted query index on `[("started_at", -1), ("status", 1)]`.
  - `analysis_results`: Unique index on `thread_id`. Key indices on `failure.detected`, `outcome.result`, and `intent.category`.
  - `thread_metrics`: Unique index on `thread_id`. Indices on `started_at` and `total_duration_ms`.
* **Verification Steps**:
  - If unique index violations occur, check whether `thread_id` collisions exist in the incoming source logs.
  - If queries are slow, check if the query parameters match the indexes defined in [storage/indexes.py](storage/indexes.py#L10-L60).

---

## 🚀 5. How to Run the Validation Suite
The repository includes a comprehensive validation tool (`smoke_test.py`) that tests the entire architecture end-to-end: MongoDB connectivity, indexes, LangSmith connectivity, classifications, LLM analysis, metrics, and API endpoints.

To execute the validation suite:
```bash
python scripts/smoke_test.py
```
Review the step-by-step console outputs. Steps 1-20 should all output `PASS`. If a step outputs `FAIL`, refer to the checklist in Section 4 above to locate the bug.
