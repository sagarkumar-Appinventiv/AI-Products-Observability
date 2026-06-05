"""Analysis repository — CRUD operations for AnalysisResult documents."""

import logging
from typing import Optional
from datetime import datetime, timedelta

from pymongo import DESCENDING

from storage.mongo_client import get_database

logger = logging.getLogger(__name__)


async def insert_analysis(result: dict) -> str:
    """
    Insert a new AnalysisResult document.

    Args:
        result: AnalysisResult dict to insert

    Returns:
        analysis_id (str)
    """
    try:
        db = get_database()
        collection = db["analysis_results"]
        res = await collection.insert_one(result)
        logger.debug(f"Inserted analysis for thread: {result.get('thread_id')}")
        return result.get("analysis_id", str(res.inserted_id))
    except Exception as e:
        logger.error(f"Failed to insert analysis result: {e}")
        raise


async def get_analysis(thread_id: str) -> Optional[dict]:
    """
    Fetch a single AnalysisResult by thread ID.

    Args:
        thread_id: Thread ID to fetch analysis for

    Returns:
        AnalysisResult dict if found, None otherwise
    """
    try:
        db = get_database()
        collection = db["analysis_results"]
        analysis = await collection.find_one({"thread_id": thread_id})
        if analysis:
            analysis.pop("_id", None)
        return analysis
    except Exception as e:
        logger.error(f"Failed to fetch analysis for thread {thread_id}: {e}")
        raise


async def get_recent_analyses(days_back: int = 7) -> list[dict]:
    """
    Fetch recent AnalysisResults within specified days.

    Args:
        days_back: Number of days back to fetch (default 7)

    Returns:
        List of AnalysisResult dicts sorted by analyzed_at (newest first)
    """
    try:
        db = get_database()
        collection = db["analysis_results"]

        # Calculate cutoff datetime
        cutoff = datetime.utcnow() - timedelta(days=days_back)

        # Query and sort
        cursor = (
            collection.find({"analyzed_at": {"$gte": cutoff}})
            .sort("analyzed_at", DESCENDING)
        )
        analyses = await cursor.to_list(length=None)
        for a in analyses:
            a.pop("_id", None)
        return analyses
    except Exception as e:
        logger.error(f"Failed to fetch recent analyses: {e}")
        raise
