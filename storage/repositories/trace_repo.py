"""Trace repository — CRUD operations for classified trace documents."""

import logging
from typing import Optional
from pymongo import DESCENDING
from storage.mongo_client import get_database

logger = logging.getLogger(__name__)


async def get_traces_by_status(
    status: Optional[str] = None,
    workflow_type: Optional[str] = None,
    limit: int = 50,
) -> list[dict]:
    """Fetch traces with optional status and workflow type filters."""
    try:
        db = get_database()
        collection = db["classified_threads"]
        query: dict = {}
        if status:
            query["status"] = status
        if workflow_type:
            query["trace_schema_id"] = workflow_type

        cursor = collection.find(query).sort("started_at", DESCENDING).limit(limit)
        traces = await cursor.to_list(length=limit)
        return traces
    except Exception as e:
        logger.error("Failed to fetch traces: %s", e)
        raise


async def get_trace(trace_id: str) -> Optional[dict]:
    """Fetch a single trace by thread/trace ID."""
    try:
        db = get_database()
        collection = db["classified_threads"]
        trace = await collection.find_one({"thread_id": trace_id})
        return trace
    except Exception as e:
        logger.error("Failed to fetch trace %s: %s", trace_id, e)
        raise
