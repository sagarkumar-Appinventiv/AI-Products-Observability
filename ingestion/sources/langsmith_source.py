"""LangSmith ingestion source for completed runs."""

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

from langsmith import Client

from config import settings

logger = logging.getLogger(__name__)


def _format_datetime(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


def _safe_string(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    return str(value)


def _extract_thread_id(serialized: dict[str, Any], raw: dict[str, Any]) -> str:
    if serialized.get("thread_id"):
        return _safe_string(serialized["thread_id"]) or ""

    if raw.get("thread_id"):
        return _safe_string(raw["thread_id"]) or ""

    extra = raw.get("extra") or {}
    if isinstance(extra, dict):
        metadata = extra.get("metadata", {})
        if isinstance(metadata, dict) and metadata.get("thread_id"):
            return _safe_string(metadata["thread_id"]) or ""

    return _safe_string(raw.get("trace_id")) or ""


def _normalize_child_run(child: Any) -> dict[str, Any]:
    if child is None:
        return {}

    if hasattr(child, "model_dump"):
        return _convert_run(child)

    if isinstance(child, dict):
        return {
            "id": _safe_string(child.get("id")) or "",
            "trace_id": _safe_string(child.get("trace_id")) or "",
            "parent_run_id": _safe_string(child.get("parent_run_id")) if child.get("parent_run_id") else None,
            "thread_id": _safe_string(child.get("thread_id")) or "",
            "run_type": child.get("run_type"),
            "name": child.get("name"),
            "status": child.get("status"),
            "error": child.get("error"),
            "start_time": _format_datetime(child.get("start_time")),
            "end_time": _format_datetime(child.get("end_time")),
            "latency_seconds": child.get("latency_seconds"),
            "tags": child.get("tags") or [],
            "metadata_keys": list((child.get("extra", {}).get("metadata", {}) or {}).keys()),
            "input_shape": child.get("input_shape") or {},
            "output_shape": child.get("output_shape") or {},
            "inputs_preview": child.get("inputs_preview") or child.get("inputs") or {},
            "outputs_preview": child.get("outputs_preview") or child.get("outputs") or {},
            "events_count": len(child.get("events", [])) if child.get("events") else 0,
            "child_runs": [
                _normalize_child_run(grandchild)
                for grandchild in (child.get("child_runs") or [])
            ],
        }

    return {}


def _convert_run(run: Any) -> dict[str, Any]:
    raw = run.model_dump() if hasattr(run, "model_dump") else dict(run)
    serialized = raw.get("serialized") or {}
    inputs_preview = serialized.get("inputs_preview") or raw.get("inputs") or {}
    outputs_preview = serialized.get("outputs_preview") or raw.get("outputs") or {}
    metadata_keys = []
    extra = raw.get("extra") or {}
    if isinstance(extra, dict):
        metadata = extra.get("metadata") or {}
        if isinstance(metadata, dict):
            metadata_keys = list(metadata.keys())

    result = {
        "id": _safe_string(raw.get("id")) or "",
        "trace_id": _safe_string(raw.get("trace_id")) or "",
        "parent_run_id": _safe_string(raw.get("parent_run_id")) if raw.get("parent_run_id") else None,
        "thread_id": _extract_thread_id(serialized, raw),
        "run_type": raw.get("run_type"),
        "name": raw.get("name"),
        "status": raw.get("status"),
        "error": raw.get("error"),
        "start_time": _format_datetime(raw.get("start_time")),
        "end_time": _format_datetime(raw.get("end_time")),
        "latency_seconds": raw.get("latency_seconds")
        if raw.get("latency_seconds") is not None
        else (
            (run.end_time - run.start_time).total_seconds()
            if getattr(run, "start_time", None) is not None
            and getattr(run, "end_time", None) is not None
            else None
        ),
        "tags": raw.get("tags") or [],
        "metadata_keys": metadata_keys,
        "input_shape": serialized.get("input_shape") or {},
        "output_shape": serialized.get("output_shape") or {},
        "inputs_preview": inputs_preview,
        "outputs_preview": outputs_preview,
        "events_count": len(raw.get("events", [])) if raw.get("events") else 0,
        "child_runs": [
            _normalize_child_run(child)
            for child in (raw.get("child_runs") or [])
        ],
    }
    result["debug_refs"] = {
        "source_run_ids": [],
        "source_run_url_base": settings.langsmith_base_url.rstrip("/"),
    }
    return result


def fetch_completed_runs(hours_back: int, limit: int = 100) -> list[dict[str, Any]]:
    """Fetch completed LangSmith runs from the configured project."""
    try:
        cutoff = datetime.now(timezone.utc) - timedelta(hours=hours_back)
        client = Client(api_url=settings.langsmith_base_url, api_key=settings.langsmith_api_key)
        raw_runs: list[dict[str, Any]] = []
        for run in client.list_runs(
            project_name=settings.langsmith_project_name,
            start_time=cutoff,
            limit=limit,
        ):
            if getattr(run, "end_time", None) is None:
                continue
            converted = _convert_run(run)
            raw_runs.append(converted)

        source_ids = [run["id"] for run in raw_runs]
        debug_refs = {
            "source_run_ids": source_ids,
            "source_run_url_base": settings.langsmith_base_url.rstrip("/"),
        }
        for item in raw_runs:
            item["debug_refs"] = debug_refs

        logger.info(
            "Fetched %s completed runs from LangSmith project %s",
            len(raw_runs),
            settings.langsmith_project_name,
        )
        return raw_runs
    except Exception as exc:  # pylint: disable=broad-except
        logger.exception("Failed to fetch completed LangSmith runs: %s", exc)
        return []
