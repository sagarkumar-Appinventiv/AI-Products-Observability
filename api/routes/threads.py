"""API routes for thread endpoints."""

from typing import Any, Optional
from fastapi import APIRouter, HTTPException, Query
from api.models import TraceModel
from storage.repositories.thread_repo import get_thread, get_threads

router = APIRouter()


@router.get("/threads", response_model=list[TraceModel])
async def list_threads(
    trace_schema_id: Optional[str] = Query(None),
    status: Optional[str] = Query(None),
    outcome: Optional[str] = Query(None),
    limit: int = Query(50, gt=0, le=200),
) -> list[TraceModel]:
    """List classified threads with optional filters."""
    threads = await get_threads(
        trace_schema_id=trace_schema_id,
        status=status,
        outcome=outcome,
        limit=limit,
    )
    return threads


@router.get("/threads/{thread_id}", response_model=TraceModel)
async def get_thread_detail(thread_id: str) -> TraceModel:
    """Get a single classified thread by ID."""
    thread = await get_thread(thread_id)
    if thread is None:
        raise HTTPException(status_code=404, detail="Thread not found")
    return thread


@router.get("/threads/{thread_id}/nodes", response_model=list[dict[str, Any]])
async def get_thread_nodes(thread_id: str) -> list[dict[str, Any]]:
    """Get the classified_nodes array for a thread (execution view)."""
    thread = await get_thread(thread_id)
    if thread is None:
        raise HTTPException(status_code=404, detail="Thread not found")
    return thread.get("classified_nodes") or []


@router.get("/threads/{thread_id}/turns", response_model=list[dict[str, Any]])
async def get_thread_turns(thread_id: str) -> list[dict[str, Any]]:
    """Get the turns array for a thread (conversation view)."""
    thread = await get_thread(thread_id)
    if thread is None:
        raise HTTPException(status_code=404, detail="Thread not found")
    return thread.get("turns") or []
