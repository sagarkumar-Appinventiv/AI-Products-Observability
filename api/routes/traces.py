"""API routes for trace endpoints."""

from typing import Optional
from fastapi import APIRouter, HTTPException, Query
from api.models import TraceModel
from storage.repositories.trace_repo import get_trace as repo_get_trace, get_traces_by_status

router = APIRouter()


@router.get("/traces", response_model=list[TraceModel])
async def list_traces(
    limit: int = Query(50, gt=0, le=200),
    status: Optional[str] = Query(None),
    workflow_type: Optional[str] = Query(None),
) -> list[TraceModel]:
    """List traces with optional status and workflow_type filters."""
    traces = await get_traces_by_status(status=status, workflow_type=workflow_type, limit=limit)
    return traces


@router.get("/traces/{trace_id}", response_model=TraceModel)
async def get_trace(trace_id: str) -> TraceModel:
    """Get a full trace by its trace ID."""
    trace = await repo_get_trace(trace_id)
    if trace is None:
        raise HTTPException(status_code=404, detail="Trace not found")
    return trace
