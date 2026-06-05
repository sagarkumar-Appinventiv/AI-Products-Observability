"""Smoke test script for AI observability platform."""

import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx

# Allow script execution from ai-observability/scripts
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import settings
from aggregation.aggregator import compute_aggregated_insights
from analysis.orchestrator import run_analysis
from ingestion.classifier.node_classifier import classify_nodes
from ingestion.classifier.trace_classifier import classify_trace
from ingestion.sources.langsmith_source import fetch_completed_runs
from ingestion.thread_builder import build_thread, group_runs_by_thread
from metrics.extractor import extract_metrics
from reports.report_generator import generate_reports
from schema_registry.registry import registry
from storage.indexes import create_all_indexes
from storage.mongo_client import connect_db, disconnect_db, get_database
from storage.repositories.analysis_repo import get_analysis, insert_analysis
from storage.repositories.metrics_repo import get_metrics, insert_metrics
from storage.repositories.thread_repo import get_thread, insert_thread

API_BASE_URL = "http://127.0.0.1:8000"


def _print_step(step: int, description: str, success: bool, detail: str | None = None) -> None:
    status = "PASS" if success else "FAIL"
    print(f"Step {step:02d}: {description} -> {status}")
    if detail:
        print(f"  {detail}")


def _get_field_names(raw_run: dict[str, Any]) -> list[str]:
    return sorted(raw_run.keys())


async def _test_api(path: str, params: dict[str, Any] | None = None) -> tuple[bool, Any]:
    async with httpx.AsyncClient(base_url=API_BASE_URL, timeout=30.0) as client:
        response = await client.get(path, params=params or {})
        return response.status_code == 200, response


async def main() -> None:
    passed = 0
    step = 1

    # Step 1: MongoDB connectivity
    try:
        await connect_db()
        db = get_database()
        await db.command("ping")
        _print_step(step, "Load settings, connect MongoDB, ping", True, f"MongoDB URI={settings.mongodb_uri}")
        passed += 1
    except Exception as exc:
        _print_step(step, "Load settings, connect MongoDB, ping", False, str(exc))
        print(f"{passed}/20 steps PASSED")
        try:
            await disconnect_db()
        except Exception:
            pass
        return
    step += 1

    # Step 2: create indexes
    try:
        await create_all_indexes()
        _print_step(step, "create_all_indexes()", True)
        passed += 1
    except Exception as exc:
        _print_step(step, "create_all_indexes()", False, str(exc))
    step += 1

    # Step 3: schema registry
    try:
        node_types = registry.list_node_types()
        trace_schemas = registry.list_trace_schemas()
        node_values = [node_type.value.lower() for node_type in node_types]
        schema_values = [schema.schema_id.value.lower() for schema in trace_schemas]
        has_required_nodes = all(
            expected.lower() in node_values
            for expected in ["CLASSIFIER", "POST_PROCESSOR", "HUMAN_HANDOFF"]
        )
        has_required_traces = all(
            expected.lower() in schema_values
            for expected in ["INTENT_ROUTER", "CLASSIFIER_PIPELINE"]
        )
        detail = (
            f"NodeTypes={len(node_types)}, TraceSchemas={len(trace_schemas)}"
            f" | CLASSIFIER={has_required_nodes} POST_PROCESSOR={has_required_nodes} HUMAN_HANDOFF={has_required_nodes}"
            f" | INTENT_ROUTER={has_required_traces} CLASSIFIER_PIPELINE={has_required_traces}"
        )
        success = has_required_nodes and has_required_traces
        _print_step(step, "Verify schema registry", success, detail)
        if success:
            passed += 1
        print(f"  NodeTypes: {[node_type.value for node_type in node_types]}")
        print(f"  TraceSchemas: {[schema.schema_id.value for schema in trace_schemas]}")
    except Exception as exc:
        _print_step(step, "Verify schema registry", False, str(exc))
    step += 1

    # Step 4: fetch runs
    runs: list[dict[str, Any]] = []
    try:
        runs = fetch_completed_runs(hours_back=24, limit=50)
        fetched_ids = [run.get("id") for run in runs[:10]]
        success = len(runs) >= 10
        _print_step(step, "Fetch 10 real runs from LangSmith", success, f"Fetched {len(runs)} runs")
        if success:
            passed += 1
        print(f"  run_ids={fetched_ids}")
    except Exception as exc:
        _print_step(step, "Fetch 10 real runs from LangSmith", False, str(exc))
    step += 1

    if not runs:
        _print_step(step, "Skipping remaining steps due to missing runs", False)
        print(f"{passed}/20 steps PASSED")
        await disconnect_db()
        return

    # Step 5: raw field names for first run
    first_run = runs[0]
    try:
        field_names = _get_field_names(first_run)
        success = "thread_id" in field_names
        _print_step(step, "Print raw node field names for first run", success, f"Fields={field_names}")
        if success:
            passed += 1
    except Exception as exc:
        _print_step(step, "Print raw node field names for first run", False, str(exc))
    step += 1

    # Step 6: classify first 3 runs
    classified_nodes = []
    try:
        sample_runs = runs[:3]
        classified_nodes = await classify_nodes(sample_runs)
        for node in classified_nodes:
            print(
                f"  {node.run_id} | {node.node_type.value} | {node.classification_method} | {node.confidence:.2f} | {node.name}"
            )
        _print_step(step, "Classify nodes for first 3 runs", True)
        passed += 1
    except Exception as exc:
        _print_step(step, "Classify nodes for first 3 runs", False, str(exc))
    step += 1

    # Step 7: any LLM disambiguator nodes
    try:
        disambiguated_count = sum(1 for node in classified_nodes if node.classification_method == "llm_assisted")
        _print_step(step, "Check any nodes went to LLM disambiguator", True, f"Count={disambiguated_count}")
        passed += 1
    except Exception as exc:
        _print_step(step, "Check any nodes went to LLM disambiguator", False, str(exc))
    step += 1

    # Step 8: group runs into threads
    first_thread_id = None
    thread_group_counts = {"thread_id": 0, "trace_id": 0, "heuristic": 0}
    thread_map = {}
    try:
        grouped = group_runs_by_thread(runs)
        thread_map = grouped
        for thread_id, (_, method) in grouped.items():
            if method in thread_group_counts:
                thread_group_counts[method] += 1
        first_thread_id = next(iter(grouped))
        detail = (
            f"N_threads={len(grouped)}, thread_id={thread_group_counts['thread_id']}, "
            f"trace_id={thread_group_counts['trace_id']}, heuristic={thread_group_counts['heuristic']}"
        )
        _print_step(step, "Group runs into threads", True, detail)
        passed += 1
    except Exception as exc:
        _print_step(step, "Group runs into threads", False, str(exc))
    step += 1

    if not first_thread_id:
        _print_step(step, "No first thread available for later steps", False)
        print(f"{passed}/20 steps PASSED")
        await disconnect_db()
        return

    # Step 9: classify_trace for first thread
    thread_data, thread_method = thread_map[first_thread_id]
    first_thread_classified_nodes = []
    trace_schema_id = None
    trace_confidence = 0.0
    trace_method = None
    try:
        first_thread_classified_nodes = await classify_nodes(thread_data)
        trace_schema_id, trace_confidence, trace_method = await classify_trace(first_thread_classified_nodes)
        _print_step(
            step,
            "classify_trace for first thread",
            True,
            f"schema_id={trace_schema_id.value} confidence={trace_confidence:.2f} method={trace_method}",
        )
        passed += 1
    except Exception as exc:
        _print_step(step, "classify_trace for first thread", False, str(exc))
    step += 1

    # Step 10: detected intents if INTENT_ROUTER or CLASSIFIER_PIPELINE
    try:
        detected_intents = []
        if trace_schema_id and trace_schema_id.value in {"INTENT_ROUTER", "CLASSIFIER_PIPELINE"}:
            thread_obj = build_thread(
                first_thread_id,
                thread_data,
                first_thread_classified_nodes,
                trace_schema_id,
                trace_confidence,
                trace_method,
                thread_method,
            )
            detected_intents = thread_obj.get("detected_intents", [])
        _print_step(
            step,
            "Check INTENT_ROUTER or CLASSIFIER_PIPELINE detected_intents",
            True,
            f"schema={trace_schema_id.value if trace_schema_id else 'unknown'} detected_intents={detected_intents}",
        )
        passed += 1
    except Exception as exc:
        _print_step(step, "Check INTENT_ROUTER or CLASSIFIER_PIPELINE detected_intents", False, str(exc))
    step += 1

    # Step 11: build_thread for first thread
    thread_object = None
    smoke_thread_id = f"{first_thread_id}-smoke-test-{int(time.time())}"
    try:
        thread_object = build_thread(
            smoke_thread_id,
            thread_data,
            first_thread_classified_nodes,
            trace_schema_id,
            trace_confidence,
            trace_method,
            thread_method,
        )
        _print_step(
            step,
            "build_thread for first thread",
            True,
            f"thread_id={thread_object['thread_id']} turns={len(thread_object['turns'])} nodes={len(thread_object['classified_nodes'])} user_goal={thread_object['user_goal']!r} detected_intents={thread_object['detected_intents']}",
        )
        passed += 1
    except Exception as exc:
        _print_step(step, "build_thread for first thread", False, str(exc))
    step += 1

    if thread_object is None:
        _print_step(step, "No thread object available for analysis", False)
        print(f"{passed}/20 steps PASSED")
        await disconnect_db()
        return

    # Step 12: run_analysis on first thread
    analysis_result = None
    pipeline_timings = {}
    try:
        analysis_result, pipeline_timings = await run_analysis(thread_object)
        _print_step(step, "run_analysis on first thread", True, f"pipelines={list(pipeline_timings.keys())}")
        passed += 1
    except Exception as exc:
        _print_step(step, "run_analysis on first thread", False, str(exc))
    step += 1

    # Step 13: print AnalysisResult
    try:
        print(json.dumps(analysis_result, indent=2, default=str))
        _print_step(step, "Print AnalysisResult as JSON", True)
        passed += 1
    except Exception as exc:
        _print_step(step, "Print AnalysisResult as JSON", False, str(exc))
    step += 1

    # Step 14: extract_metrics
    metrics_payload = None
    try:
        metrics_payload = extract_metrics(thread_object, pipeline_timings)
        _print_step(
            step,
            "extract_metrics",
            True,
            f"latency_by_node_type={metrics_payload.get('latency_by_node_type')} tool_error_count={metrics_payload.get('tool_error_count')} total_tokens={metrics_payload.get('total_tokens')}",
        )
        passed += 1
    except Exception as exc:
        _print_step(step, "extract_metrics", False, str(exc))
    step += 1

    # Step 15: insert thread + analysis + metrics
    inserted_ok = False
    if metrics_payload is not None:
        try:
            thread_object["thread_id"] = smoke_thread_id
            analysis_result["thread_id"] = smoke_thread_id
            metrics_payload["thread_id"] = smoke_thread_id
            await insert_thread(thread_object)
            await insert_analysis(analysis_result)
            await insert_metrics(metrics_payload)
            inserted_ok = True
            _print_step(step, "Insert thread + analysis + metrics", True)
            passed += 1
        except Exception as exc:
            _print_step(step, "Insert thread + analysis + metrics", False, str(exc))
    else:
        _print_step(step, "Insert thread + analysis + metrics", False, "Metrics payload unavailable")
    step += 1

    # Step 16: re-fetch each from MongoDB
    try:
        thread_ref = await get_thread(smoke_thread_id)
        analysis_ref = await get_analysis(smoke_thread_id)
        metrics_ref = await get_metrics(smoke_thread_id)
        success = bool(thread_ref and analysis_ref and metrics_ref)
        _print_step(step, "Re-fetch each from MongoDB", success, f"thread_found={bool(thread_ref)} analysis_found={bool(analysis_ref)} metrics_found={bool(metrics_ref)}")
        if success:
            passed += 1
    except Exception as exc:
        _print_step(step, "Re-fetch each from MongoDB", False, str(exc))
    step += 1

    # Step 17: aggregated insights
    try:
        aggregated = await compute_aggregated_insights(days_back=30)
        schema_dist = aggregated.get("trace_schema_distribution", {})
        top_intents = aggregated.get("top_detected_intents", [])
        _print_step(step, "compute_aggregated_insights(days_back=30)", True, f"schema_distribution={schema_dist} top_intents={top_intents[:10]}")
        passed += 1
    except Exception as exc:
        _print_step(step, "compute_aggregated_insights(days_back=30)", False, str(exc))
        aggregated = {}
    step += 1

    # Step 18: generate_reports
    try:
        reports = await generate_reports(aggregated)
        engineering = reports.get("engineering_report", {})
        product = reports.get("product_report", {})
        _print_step(
            step,
            "generate_reports",
            True,
            f"engineering={engineering.get('summary','')[:300]!r} product={product.get('summary','')[:300]!r}",
        )
        passed += 1
    except Exception as exc:
        _print_step(step, "generate_reports", False, str(exc))
    step += 1

    # Step 19: test schemas/traces API
    try:
        ok, response = await _test_api("/api/v1/schemas/traces")
        data = response.json() if ok else None
        has_intent_router = any(item.get("schema_id", "").lower() == "intent_router" for item in data or [])
        has_classifier_pipeline = any(item.get("schema_id", "").lower() == "classifier_pipeline" for item in data or [])
        success = ok and has_intent_router and has_classifier_pipeline
        _print_step(
            step,
            "Test /api/v1/schemas/traces",
            success,
            f"status={response.status_code} count={len(data) if data else 0}",
        )
        if success:
            passed += 1
    except Exception as exc:
        _print_step(step, "Test /api/v1/schemas/traces", False, str(exc))
    step += 1

    # Step 20: test threads endpoint
    try:
        query_schema = trace_schema_id.value if trace_schema_id else ""
        ok, response = await _test_api("/api/v1/threads", {"trace_schema_id": query_schema})
        data = response.json() if ok else None
        success = ok and isinstance(data, list)
        _print_step(
            step,
            "Test /api/v1/threads?trace_schema_id=<detected>",
            success,
            f"status={response.status_code} returned={len(data) if isinstance(data, list) else 'n/a'} trace_schema_id={query_schema}",
        )
        if success:
            passed += 1
    except Exception as exc:
        _print_step(step, "Test /api/v1/threads?trace_schema_id=<detected>", False, str(exc))
    step += 1

    print(f"{passed}/20 steps PASSED")
    await disconnect_db()


if __name__ == "__main__":
    asyncio.run(main())
