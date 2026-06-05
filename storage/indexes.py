"""MongoDB index creation on startup."""

import logging

from storage.mongo_client import get_database

logger = logging.getLogger(__name__)


async def create_all_indexes() -> None:
    """Create all MongoDB indexes from MONGODB COLLECTIONS + INDEXES section."""
    db = get_database()

    try:
        # ── classified_threads ──
        classified_threads = db["classified_threads"]
        await classified_threads.create_index("thread_id", unique=True)
        await classified_threads.create_index("started_at")
        await classified_threads.create_index("status")
        await classified_threads.create_index("trace_schema_id")
        await classified_threads.create_index("project_name")
        await classified_threads.create_index("reconstruction_method")
        await classified_threads.create_index(
            [("started_at", -1), ("status", 1)]
        )
        logger.info("Created indexes for classified_threads")

        # ── analysis_results ──
        analysis_results = db["analysis_results"]
        await analysis_results.create_index("thread_id", unique=True)
        await analysis_results.create_index("trace_schema_id")
        await analysis_results.create_index("intent.category")
        await analysis_results.create_index("intent.source")
        await analysis_results.create_index("outcome.result")
        await analysis_results.create_index("failure.category")
        await analysis_results.create_index("failure.detected")
        await analysis_results.create_index("analyzed_at")
        logger.info("Created indexes for analysis_results")

        # ── thread_metrics ──
        thread_metrics = db["thread_metrics"]
        await thread_metrics.create_index("thread_id", unique=True)
        await thread_metrics.create_index("trace_schema_id")
        await thread_metrics.create_index("started_at")
        await thread_metrics.create_index("total_duration_ms")
        await thread_metrics.create_index("tool_error_count")
        await thread_metrics.create_index("abandonment_signal")
        await thread_metrics.create_index("detected_intents")
        logger.info("Created indexes for thread_metrics")

        # ── reports ──
        reports = db["reports"]
        await reports.create_index([("generated_at", -1)])
        logger.info("Created indexes for reports")

        logger.info("All MongoDB indexes created successfully")
    except Exception as e:
        logger.error(f"Failed to create indexes: {e}")
        raise
