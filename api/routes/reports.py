"""API routes for report endpoints."""

from fastapi import APIRouter, HTTPException
from api.models import ReportModel, ReportsResponseModel
from storage.repositories.report_repo import get_latest_report as repo_get_latest_report

router = APIRouter()


def _extract_report_section(report: dict, section: str) -> dict:
    """Pull engineering_report or product_report section from stored document."""
    section_data = report.get(section)
    if not section_data:
        raise HTTPException(
            status_code=404,
            detail=f"Report exists but '{section}' section is missing. "
                   "The batch job may have failed during report generation.",
        )
    return section_data


def _get_report_or_404() -> None:
    """Raise 404 with a helpful message when no reports exist yet."""
    raise HTTPException(
        status_code=404,
        detail="No reports have been generated yet. "
               "Trigger a batch job via POST /api/v1/jobs/run first.",
    )


@router.get("/reports/latest", response_model=ReportsResponseModel)
async def get_latest_report() -> ReportsResponseModel:
    """Get the latest generated report (both engineering and product sections)."""
    report = await repo_get_latest_report()
    if report is None:
        _get_report_or_404()

    engineering = _extract_report_section(report, "engineering_report")
    product = _extract_report_section(report, "product_report")
    return {"engineering_report": engineering, "product_report": product}


@router.get("/reports/engineering", response_model=ReportModel)
async def get_engineering_report() -> ReportModel:
    """Get the engineering section of the latest report."""
    report = await repo_get_latest_report()
    if report is None:
        _get_report_or_404()
    return _extract_report_section(report, "engineering_report")


@router.get("/reports/product", response_model=ReportModel)
async def get_product_report() -> ReportModel:
    """Get the product section of the latest report."""
    report = await repo_get_latest_report()
    if report is None:
        _get_report_or_404()
    return _extract_report_section(report, "product_report")


@router.get("/reports/trends", response_model=ReportsResponseModel)
async def get_report_trends() -> ReportsResponseModel:
    """Alias for /reports/latest — returns the most recently stored dual report."""
    report = await repo_get_latest_report()
    if report is None:
        raise HTTPException(
            status_code=404,
            detail="No reports available yet. Trigger a batch job via POST /api/v1/jobs/run.",
        )
    engineering = _extract_report_section(report, "engineering_report")
    product = _extract_report_section(report, "product_report")
    return {"engineering_report": engineering, "product_report": product}