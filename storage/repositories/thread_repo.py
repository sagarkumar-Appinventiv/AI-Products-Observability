"""Thread repository — CRUD operations for ClassifiedThread documents."""

import logging
from typing import Optional
from datetime import datetime, timedelta

from pymongo import DESCENDING

from storage.mongo_client import get_database

logger = logging.getLogger(__name__)


async def insert_thread(thread: dict) -> str:
    """
    Insert a new ClassifiedThread document.

    Args:
        thread: Thread dict to insert

    Returns:
        thread_id (str)
    """
    try:
        db = get_database()
        collection = db["classified_threads"]
        result = await collection.insert_one(thread)
        logger.debug(f"Inserted thread: {thread.get('thread_id')}")
        return thread.get("thread_id", str(result.inserted_id))
    except Exception as e:
        logger.error(f"Failed to insert thread: {e}")
        raise


async def get_thread(thread_id: str) -> Optional[dict]:
    """
    Fetch a single thread by ID.

    Args:
        thread_id: Thread ID to fetch

    Returns:
        Thread dict if found, None otherwise
    """
    try:
        db = get_database()
        collection = db["classified_threads"]
        thread = await collection.find_one({"thread_id": thread_id})
        if thread:
            thread.pop("_id", None)
        return thread
    except Exception as e:
        logger.error(f"Failed to fetch thread {thread_id}: {e}")
        raise


async def get_threads(
    status: Optional[str] = None,
    trace_schema_id: Optional[str] = None,
    outcome: Optional[str] = None,
    limit: int = 50,
) -> list[dict]:
    """
    Fetch multiple threads with optional filters.

    Args:
        status: Filter by thread status ("pending", "analyzed", "failed")
        trace_schema_id: Filter by trace schema ID
        outcome: Filter by outcome result (from analysis)
        limit: Maximum number of results

    Returns:
        List of thread dicts
    """
    try:
        db = get_database()
        collection = db["classified_threads"]

        # Build filter
        filter_dict: dict = {}
        if status:
            filter_dict["status"] = status
        if trace_schema_id:
            filter_dict["trace_schema_id"] = trace_schema_id
        # NOTE: outcome lives in analysis_results, not classified_threads.
        # For a cross-collection filter we'd need a $lookup aggregation.
        # Keeping the param for API compat but it is not applied here.

        # Query with sorting (newest first)
        cursor = (
            collection.find(filter_dict)
            .sort("started_at", DESCENDING)
            .limit(limit)
        )
        threads = await cursor.to_list(length=limit)
        for t in threads:
            t.pop("_id", None)
        return threads
    except Exception as e:
        logger.error(f"Failed to fetch threads with filters: {e}")
        raise


async def thread_exists(thread_id: str) -> bool:
    """
    Check if a thread exists by ID.

    Args:
        thread_id: Thread ID to check

    Returns:
        True if thread exists, False otherwise
    """
    try:
        db = get_database()
        collection = db["classified_threads"]
        count = await collection.count_documents({"thread_id": thread_id})
        return count > 0
    except Exception as e:
        logger.error(f"Failed to check thread existence {thread_id}: {e}")
        raise


async def update_thread_status(thread_id: str, status: str) -> None:
    """
    Update the status of a thread.

    Args:
        thread_id: Thread ID to update
        status: New status value ("pending", "analyzed", "failed")
    """
    try:
        db = get_database()
        collection = db["classified_threads"]
        await collection.update_one(
            {"thread_id": thread_id},
            {"$set": {"status": status}},
        )
        logger.debug(f"Updated thread {thread_id} status to {status}")
    except Exception as e:
        logger.error(f"Failed to update thread {thread_id} status: {e}")
        raise
