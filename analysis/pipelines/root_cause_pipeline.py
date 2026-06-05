"""Root cause analysis pipeline."""

import json
import logging
from typing import Any

from analysis.groq_client import GroqAnalysisError, call_groq
from analysis.schemas.root_cause_schema import RootCauseResult
from schema_registry.trace_schemas import TRACE_SCHEMA_DESCRIPTIONS, TraceSchemaId

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "Respond ONLY with valid JSON. No markdown. No preamble. "
    "You are identifying the most likely root cause for the trace outcome. "
    "Allowed root_cause_type values: tool_error, api_error, retrieval_missing, retrieval_irrelevant, classification_error, routing_error, orchestration_failure, language_issue, unknown, none. "
    "Allowed confidence values: high, medium, low."
)


def _parse_response(response: Any) -> dict[str, Any]:
    if isinstance(response, dict):
        return response
    if isinstance(response, str):
        return json.loads(response)
    raise ValueError("Unexpected response format")


def _build_context(thread: dict[str, Any]) -> str:
    return json.dumps(
        {
            "trace_schema_id": thread.get("trace_schema_id", "unknown"),
            "trace_schema_description": _get_trace_schema_description(
                thread.get("trace_schema_id", "unknown")
            ),
            "user_goal": thread.get("user_goal", ""),
            "final_response": thread.get("final_response", ""),
            "outcome": thread.get("outcome", {}),
            "classified_nodes": thread.get("classified_nodes", []),
            "turns": thread.get("turns", []),
        },
        default=str,
        indent=2,
    )


def _get_trace_schema_description(trace_schema_id: str) -> str:
    try:
        return TRACE_SCHEMA_DESCRIPTIONS.get(TraceSchemaId(trace_schema_id), "")
    except ValueError:
        return ""


async def analyze_root_cause(thread: dict[str, Any]) -> RootCauseResult:
    """Analyze root cause for a thread."""
    outcome = thread.get("outcome") or {}
    if outcome.get("result") == "success":
        return RootCauseResult(
            root_cause_component="none",
            root_cause_type="none",
            explanation="No root cause is required for a successful outcome.",
            evidence="Outcome was successful.",
            confidence="low",
        )

    try:
        response = await call_groq(
            SYSTEM_PROMPT,
            _build_context(thread),
            temperature=0.1,
            max_tokens=1000,
        )
        parsed = _parse_response(response)
        return RootCauseResult(**parsed)
    except (GroqAnalysisError, ValueError, json.JSONDecodeError) as exc:
        logger.warning("Root cause analysis failed: %s", exc)
        return RootCauseResult.fallback()
