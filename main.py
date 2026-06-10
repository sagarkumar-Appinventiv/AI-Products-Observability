"""FastAPI application entry point."""

import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI

from api.routes import (
    analysis_router,
    metrics_router,
    reports_router,
    schemas_router,
    threads_router,
    traces_router,
)
from config import settings
from scheduler.batch_job import run_batch_job
from storage.indexes import create_all_indexes
from storage.mongo_client import connect_db, disconnect_db, get_database


logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI startup and shutdown hooks."""
    # Startup
    logger.info("Starting up AI Observability Platform...")
    try:
        await connect_db()
        await create_all_indexes()
        from apscheduler.schedulers.asyncio import AsyncIOScheduler
        from apscheduler.triggers.interval import IntervalTrigger

        app.state.scheduler = AsyncIOScheduler()
        app.state.scheduler.add_job(
            run_batch_job,
            IntervalTrigger(hours=settings.batch_interval_hours),
            id="batch_job",
            replace_existing=True,
        )
        app.state.scheduler.start()
        logger.info("Scheduler started with interval %s hours", settings.batch_interval_hours)
        logger.info("Storage ready")
    except Exception as e:
        logger.error(f"Failed to initialize storage or scheduler: {e}")
        raise
    yield
    # Shutdown
    logger.info("Shutting down AI Observability Platform...")
    try:
        if getattr(app.state, "scheduler", None) is not None:
            app.state.scheduler.shutdown(wait=False)
            logger.info("Scheduler stopped")
    except Exception as e:
        logger.error(f"Failed to stop scheduler: {e}")
    try:
        await disconnect_db()
        logger.info("Storage disconnected")
    except Exception as e:
        logger.error(f"Failed to disconnect storage: {e}")


app = FastAPI(
    title="AI Observability Platform",
    description="Schema-Driven Conversation Intelligence",
    version="2.0.0",
    lifespan=lifespan,
)


app.include_router(analysis_router, prefix="/api/v1")
app.include_router(metrics_router, prefix="/api/v1")
app.include_router(reports_router, prefix="/api/v1")
app.include_router(schemas_router, prefix="/api/v1")
app.include_router(threads_router, prefix="/api/v1")
app.include_router(traces_router, prefix="/api/v1")


@app.get("/health")
async def health_check() -> dict[str, str]:
    """Health check endpoint."""
    try:
        db = get_database()
        await db.command("ping")
        return {"status": "ok", "db": "connected"}
    except Exception:
        return {"status": "degraded", "db": "unreachable"}


@app.post("/api/v1/jobs/run")
async def trigger_batch_job() -> dict[str, str]:
    """Trigger a one-off batch job run immediately using a date trigger."""
    from apscheduler.triggers.date import DateTrigger
    from datetime import datetime, timezone

    # FIX: Use DateTrigger to fire immediately instead of no-trigger (which never runs).
    app.state.scheduler.add_job(
        run_batch_job,
        DateTrigger(run_date=datetime.now(timezone.utc)),
        id="manual_batch_job",
        replace_existing=True,
    )
    return {"status": "scheduled", "message": "Batch job queued to run immediately"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level=settings.log_level.lower(),
    )