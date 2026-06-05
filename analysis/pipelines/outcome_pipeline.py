"""Outcome analysis pipeline."""

import json
import logging
from typing import Any

from analysis.groq_client import GroqAnalysisError, call_groq
from analysis.schemas.outcome_schema import OutcomeResult
from schema_registry.trace_schemas import TRACE_SCHEMA_DESCRIPTIONS, TraceSchemaId

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are assessing the overall outcome of an AI workflow.\n"
    "Return EXACTLY these fields:\n"
    "- result: One of: \"success\", \"partial_success\", \"failed\", \"abandoned\", \"unknown\"\n"
    "- explanation: A clear explanation of the assessment.\n"
    "- confidence: One of: \"high\", \"medium\", \"low\"\n"
    "- evidence: Specific evidence from the trace that supports the result.\n"
    "Respond ONLY with a valid JSON object. No markdown. No preamble. No extra fields."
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


async def analyze_outcome(thread: dict[str, Any]) -> OutcomeResult:
    """Analyze outcome for a classified thread."""
    try:
        response = await call_groq(
            SYSTEM_PROMPT,
            _build_context(thread),
            temperature=0.1,
            max_tokens=1000,
        )
        parsed = _parse_response(response)
        return OutcomeResult(**parsed)
    except (GroqAnalysisError, ValueError, json.JSONDecodeError) as exc:
        logger.warning("Outcome analysis failed: %s", exc)
        return OutcomeResult.fallback()
