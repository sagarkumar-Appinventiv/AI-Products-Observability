"""Metrics repository — CRUD operations for ThreadMetrics documents."""

import logging
from typing import Optional
from datetime import datetime, timedelta

from pymongo import DESCENDING

from storage.mongo_client import get_database

logger = logging.getLogger(__name__)


async def insert_metrics(metrics: dict) -> str:
    """
    Insert a new ThreadMetrics document.

    Args:
        metrics: ThreadMetrics dict to insert

    Returns:
        thread_id (str)
    """
    try:
        db = get_database()
        collection = db["thread_metrics"]
        result = await collection.insert_one(metrics)
        logger.debug(f"Inserted metrics for thread: {metrics.get('thread_id')}")
        return metrics.get("thread_id", str(result.inserted_id))
    except Exception as e:
        logger.error(f"Failed to insert metrics: {e}")
        raise


async def get_metrics(thread_id: str) -> Optional[dict]:
    """
    Fetch a single ThreadMetrics document by thread ID.

    Args:
        thread_id: Thread ID to fetch metrics for

    Returns:
        ThreadMetrics dict if found, None otherwise
    """
    try:
        db = get_database()
        collection = db["thread_metrics"]
        metrics = await collection.find_one({"thread_id": thread_id})
        if metrics:
            metrics.pop("_id", None)
        return metrics
    except Exception as e:
        logger.error(f"Failed to fetch metrics for thread {thread_id}: {e}")
        raise


async def get_recent_metrics(days_back: int = 7) -> list[dict]:
    """
    Fetch recent ThreadMetrics within specified days.

    Args:
        days_back: Number of days back to fetch (default 7)

    Returns:
        List of ThreadMetrics dicts sorted by started_at (newest first)
    """
    try:
        db = get_database()
        collection = db["thread_metrics"]

        # Calculate cutoff datetime
        cutoff = datetime.utcnow() - timedelta(days=days_back)

        # Query and sort
        cursor = (
            collection.find({"started_at": {"$gte": cutoff}})
            .sort("started_at", DESCENDING)
        )
        metrics_list = await cursor.to_list(length=None)
        for m in metrics_list:
            m.pop("_id", None)
        return metrics_list
    except Exception as e:
        logger.error(f"Failed to fetch recent metrics: {e}")
        raise
