"""API routes for analysis endpoints."""

from fastapi import APIRouter, HTTPException
from api.models import AnalysisResultModel
from storage.repositories.analysis_repo import get_analysis

router = APIRouter()


@router.get("/analysis/{thread_id}", response_model=AnalysisResultModel)
async def get_analysis_result(thread_id: str) -> AnalysisResultModel:
    """Get analysis result for a thread by thread ID."""
    analysis = await get_analysis(thread_id)
    if analysis is None:
        raise HTTPException(status_code=404, detail="Analysis result not found")
    return analysis
