"""Failure analysis pipeline."""

import json
import logging
from typing import Any

from analysis.groq_client import GroqAnalysisError, call_groq
from analysis.schemas.failure_schema import FailureResult
from schema_registry.trace_schemas import TRACE_SCHEMA_DESCRIPTIONS, TraceSchemaId

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are detecting whether the trace contains a failure or degradation.\n"
    "Return EXACTLY these fields:\n"
    "- detected: A boolean (true or false) indicating if a failure occurred.\n"
    "- category: One of: \"retrieval_missing\", \"retrieval_irrelevant\", \"tool_error\", \"tool_timeout\", \"api_error\", \"api_timeout\", \"classification_error\", \"routing_error\", \"hallucination\", \"incomplete_response\", \"poor_reasoning\", \"orchestration_failure\", \"language_issue\", \"ambiguous_query\", \"user_abandoned\", \"no_failure_detected\"\n"
    "- explanation: A clear explanation of the failure detection.\n"
    "- severity: One of: \"high\", \"medium\", \"low\", \"none\"\n"
    "- confidence: One of: \"high\", \"medium\", \"low\"\n"
    "- evidence: Specific evidence from the trace supporting the findings.\n"
    "Respond ONLY with a valid JSON object. No markdown. No preamble. No extra fields."
)


def _parse_response(response: Any) -> dict[str, Any]:
    if isinstance(response, dict):
        return response
    if isinstance(response, str):
        return json.loads(response)
    raise ValueError("Unexpected response format")


def _extract_error_summary(thread: dict[str, Any]) -> str:
    errors = thread.get("errors") or []
    classified_nodes = thread.get("classified_nodes") or []

    summary = {
        "errors": errors,
        "classified_nodes": [
            {
                "name": node.get("name"),
                "node_type": node.get("node_type"),
                "classification": node.get("classification_method"),
                "error": node.get("error_message"),
            }
            for node in classified_nodes
        ],
    }
    return json.dumps(summary, default=str, indent=2)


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
            "error_summary": _extract_error_summary(thread),
        },
        default=str,
        indent=2,
    )


def _get_trace_schema_description(trace_schema_id: str) -> str:
    try:
        return TRACE_SCHEMA_DESCRIPTIONS.get(TraceSchemaId(trace_schema_id), "")
    except ValueError:
        return ""


async def analyze_failure(thread: dict[str, Any]) -> FailureResult:
    """Analyze failure causes in a thread."""
    try:
        response = await call_groq(
            SYSTEM_PROMPT,
            _build_context(thread),
            temperature=0.1,
            max_tokens=1000,
        )
        parsed = _parse_response(response)
        return FailureResult(**parsed)
    except (GroqAnalysisError, ValueError, json.JSONDecodeError) as exc:
        logger.warning("Failure analysis failed: %s", exc)
        return FailureResult.fallback()
