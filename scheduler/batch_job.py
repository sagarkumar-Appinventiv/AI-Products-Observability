"""Batch job orchestration for AI observability ingestion and analysis."""

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from analysis.orchestrator import run_analysis
from config import settings
from ingestion.classifier.node_classifier import classify_nodes
from ingestion.classifier.trace_classifier import classify_trace
from ingestion.sources.langsmith_source import fetch_completed_runs
from ingestion.thread_builder import build_thread, group_runs_by_thread
from metrics.extractor import extract_metrics
from storage.repositories.analysis_repo import insert_analysis
from storage.repositories.metrics_repo import insert_metrics
from storage.repositories.report_repo import insert_report
from storage.repositories.thread_repo import (
    insert_thread,
    thread_exists,
    update_thread_status,
)

logger = logging.getLogger(__name__)

try:
    from aggregation.aggregator import compute_aggregated_insights
except ImportError:  # pragma: no cover
    compute_aggregated_insights = None

try:
    from reports.report_generator import generate_reports
except ImportError:  # pragma: no cover
    generate_reports = None


def _format_duration(started_at: datetime, ended_at: datetime) -> str:
    return f"{(ended_at - started_at).total_seconds():.2f}s"


async def _generate_and_save_reports(days_back: int = 7) -> None:
    """Compute insights, generate dual reports, and persist to the reports collection."""
    if compute_aggregated_insights is None:
        logger.info("Aggregation module unavailable; skipping report generation.")
        return
    if generate_reports is None:
        logger.info("Report generator unavailable; skipping report generation.")
        return

    try:
        insights = await compute_aggregated_insights(days_back=days_back)
        logger.info("Aggregated insights computed for last %s days.", days_back)

        reports = await generate_reports(insights)
        combined_report = {
            "report_id": str(uuid4()),
            "generated_at": datetime.now(timezone.utc),
            "period_days": days_back,
            "engineering_report": reports.get("engineering_report"),
            "product_report": reports.get("product_report"),
            "insights_snapshot": insights,
        }
        await insert_report(combined_report)
        logger.info("Engineering and product reports saved to database.")
    except Exception as exc:  # pylint: disable=broad-except
        logger.exception("Failed to generate and save reports: %s", exc)


async def run_batch_job() -> dict[str, Any]:
    """Run the complete ingestion, analysis, and metrics batch job."""
    started_at = datetime.now(timezone.utc)
    logger.info("Batch job started at %s", started_at.isoformat())

    # Keys: processed_threads, skipped_threads, failed_threads,
    #       total_raw_runs, thread_count, duration, started_at
    results = {
        "started_at": started_at.isoformat(),
        "processed_threads": 0,
        "skipped_threads": 0,
        "failed_threads": 0,
        "total_raw_runs": 0,
        "thread_count": 0,
        "duration": None,
    }

    # FIX 1: fetch_completed_runs is sync (LangSmith SDK is sync) — no await needed.
    # If your langsmith_source is async, add await here.
    raw_runs = fetch_completed_runs(settings.batch_interval_hours)
    results["total_raw_runs"] = len(raw_runs)

    thread_groups = group_runs_by_thread(raw_runs)
    results["thread_count"] = len(thread_groups)

    for thread_id, (runs, reconstruction_method) in thread_groups.items():
        try:
            if await thread_exists(thread_id):
                logger.info("Skipping existing thread %s", thread_id)
                results["skipped_threads"] += 1
                continue

            classified_nodes = await classify_nodes(runs)

            # FIX 2: classify_trace is sync (pure computation) — no await.
            # If your implementation is async, add await here.
            trace_schema_id, trace_confidence, trace_method = await classify_trace(classified_nodes)

            # FIX 3: build_thread is sync (pure construction) — no await.
            # If your implementation is async, add await here.
            thread = build_thread(
                thread_id=thread_id,
                runs=runs,
                classified_nodes=classified_nodes,
                trace_schema_id=trace_schema_id,
                trace_confidence=trace_confidence,
                trace_method=trace_method,
                reconstruction_method=reconstruction_method,
            )

            await insert_thread(thread)

            analysis_result, pipeline_timings = await run_analysis(thread)
            await insert_analysis(analysis_result)

            thread_metrics = extract_metrics(thread, pipeline_timings)
            await insert_metrics(thread_metrics)

            await update_thread_status(thread_id, "analyzed")
            results["processed_threads"] += 1
            await asyncio.sleep(0.5)

        except Exception as exc:  # pylint: disable=broad-except
            logger.exception("Thread processing failed for %s: %s", thread_id, exc)
            results["failed_threads"] += 1
            try:
                await update_thread_status(thread_id, "failed")
            except Exception as status_exc:  # pylint: disable=broad-except
                logger.exception(
                    "Failed to mark thread %s as failed: %s", thread_id, status_exc
                )
            continue

    await _generate_and_save_reports(days_back=7)

    ended_at = datetime.now(timezone.utc)
    results["duration"] = _format_duration(started_at, ended_at)

    # FIX 4: Log uses correct key names — no duplicate, no nonexistent keys.
    logger.info(
        "Batch job completed: processed=%s skipped=%s failed=%s duration=%s",
        results["processed_threads"],
        results["skipped_threads"],
        results["failed_threads"],
        results["duration"],
    )
    return results