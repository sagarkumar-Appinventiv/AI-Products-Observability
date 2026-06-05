"""Report repository — CRUD operations for Report documents."""

import logging
from typing import Optional

from pymongo import DESCENDING

from storage.mongo_client import get_database

logger = logging.getLogger(__name__)


async def insert_report(report: dict) -> str:
    """
    Insert a new Report document.

    Args:
        report: Report dict to insert

    Returns:
        report_id (str)
    """
    try:
        db = get_database()
        collection = db["reports"]
        result = await collection.insert_one(report)
        logger.debug(f"Inserted report: {report.get('report_type')}")
        return report.get("report_id", str(result.inserted_id))
    except Exception as e:
        logger.error(f"Failed to insert report: {e}")
        raise


async def get_latest_report() -> Optional[dict]:
    """
    Fetch the most recently generated Report.

    Returns:
        Report dict if found, None otherwise
    """
    try:
        db = get_database()
        collection = db["reports"]
        report = await collection.find_one(
            sort=[("generated_at", DESCENDING)]
        )
        if report:
            report.pop("_id", None)
        return report
    except Exception as e:
        logger.error(f"Failed to fetch latest report: {e}")
        raise
