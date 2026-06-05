"""Friction analysis pipeline."""

import json
import logging
from typing import Any

from analysis.groq_client import GroqAnalysisError, call_groq
from analysis.schemas.friction_schema import FrictionResult
from schema_registry.trace_schemas import TRACE_SCHEMA_DESCRIPTIONS, TraceSchemaId

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are identifying user friction and interaction breakdown in the trace.\n"
    "Return EXACTLY these fields:\n"
    "- friction_detected: A boolean (true or false) indicating if user friction was detected.\n"
    "- friction_points: A list of string descriptions representing specific moments of friction.\n"
    "- friction_types: A list of string categories representing types of friction.\n"
    "- severity: One of: \"high\", \"medium\", \"low\", \"none\"\n"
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


async def analyze_friction(thread: dict[str, Any]) -> FrictionResult:
    """Analyze friction in a thread."""
    try:
        response = await call_groq(
            SYSTEM_PROMPT,
            _build_context(thread),
            temperature=0.1,
            max_tokens=1000,
        )
        parsed = _parse_response(response)
        return FrictionResult(**parsed)
    except (GroqAnalysisError, ValueError, json.JSONDecodeError) as exc:
        logger.warning("Friction analysis failed: %s", exc)
        return FrictionResult.fallback()
