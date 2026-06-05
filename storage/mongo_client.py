"""MongoDB async client using Motor."""

import logging
from typing import Optional

from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase

from config import settings

logger = logging.getLogger(__name__)

# Global client instance
_client: Optional[AsyncIOMotorClient] = None
_db: Optional[AsyncIOMotorDatabase] = None


async def connect_db() -> None:
    """Connect to MongoDB using Motor async client."""
    global _client, _db
    try:
        _client = AsyncIOMotorClient(settings.mongodb_uri)
        _db = _client[settings.mongodb_db_name]
        # Verify connection by running ping
        await _db.command("ping")
        logger.info(f"Connected to MongoDB: {settings.mongodb_db_name}")
    except Exception as e:
        logger.error(f"Failed to connect to MongoDB: {e}")
        raise


async def disconnect_db() -> None:
    """Disconnect from MongoDB."""
    global _client
    if _client:
        _client.close()
        logger.info("Disconnected from MongoDB")


def get_database() -> AsyncIOMotorDatabase:
    """Get the MongoDB database instance."""
    if _db is None:
        raise RuntimeError(
            "Database not connected. Call connect_db() first in app startup."
        )
    return _db


def get_client() -> AsyncIOMotorClient:
    """Get the MongoDB client instance."""
    if _client is None:
        raise RuntimeError(
            "Database not connected. Call connect_db() first in app startup."
        )
    return _client
