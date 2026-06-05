"""API routes for metrics endpoints."""

from fastapi import APIRouter, HTTPException, Query
from api.models import MetricsSummaryModel, OperationalMetricsModel
from storage.repositories.metrics_repo import get_metrics
from aggregation.aggregator import compute_trends

router = APIRouter()


@router.get("/metrics/summary", response_model=MetricsSummaryModel)
async def get_metrics_summary(days: int = Query(7, gt=0, le=90)) -> MetricsSummaryModel:
    """Get operational summary trends for recent metrics."""
    trends = await compute_trends(days_back=days)
    return {"operational": trends.get("operational", {})}


@router.get("/metrics/{thread_id}", response_model=OperationalMetricsModel)
async def get_metrics_for_thread(thread_id: str) -> OperationalMetricsModel:
    """Get operational metrics for a single thread."""
    metrics = await get_metrics(thread_id)
    if metrics is None:
        raise HTTPException(status_code=404, detail="Metrics not found")
    return metrics
