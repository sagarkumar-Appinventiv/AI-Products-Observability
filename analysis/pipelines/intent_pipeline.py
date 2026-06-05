"""Intent analysis pipeline."""

import json
import logging
from typing import Any

from analysis.groq_client import GroqAnalysisError, call_groq
from analysis.schemas.intent_schema import IntentResult
from schema_registry.trace_schemas import TRACE_SCHEMA_DESCRIPTIONS, TraceSchemaId

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are extracting high-level intent from a conversation trace.\n"
    "Return EXACTLY these fields:\n"
    "- category: A string category representing the user's intent.\n"
    "- description: A concise description of the user's intent.\n"
    "- language: The language of the conversation.\n"
    "- confidence: One of: \"high\", \"medium\", \"low\"\n"
    "- evidence: Key sentence or reasoning showing the user's intent.\n"
    "Respond ONLY with a valid JSON object. No markdown. No preamble. No extra fields."
)


def _parse_response(response: Any) -> dict[str, Any]:
    if isinstance(response, dict):
        return response
    if isinstance(response, str):
        return json.loads(response)
    raise ValueError("Unexpected response format")


def _format_turns(turns: list[dict[str, Any]]) -> str:
    return json.dumps(turns, default=str, indent=2)


async def analyze_intent(thread: dict[str, Any]) -> IntentResult:
    """Analyze intent for a classified thread."""
    if thread.get("trace_schema_id") == TraceSchemaId.INTENT_ROUTER.value:
        detected_intents = thread.get("detected_intents") or []
        if detected_intents:
            first = detected_intents[0]
            confidence_value = "low"
            confidence_score = first.get("confidence")
            if isinstance(confidence_score, (float, int)):
                if confidence_score >= 0.75:
                    confidence_value = "high"
                elif confidence_score >= 0.4:
                    confidence_value = "medium"
            return IntentResult(
                category=_safe_string(first.get("intent")) or "unknown",
                description=_safe_string(first.get("sub_intent")) or "Detected intent from classifier nodes.",
                language="unknown",
                confidence=confidence_value,
                evidence="Classifier nodes extracted intent and confidence.",
                source="classifier_extracted",
            )

    user_goal = _safe_string(thread.get("user_goal")) or ""
    trace_schema_id = thread.get("trace_schema_id", "unknown")
    schema_hint = _get_trace_schema_description(trace_schema_id)
    user_content = json.dumps(
        {
            "trace_schema_id": trace_schema_id,
            "trace_schema_description": schema_hint,
            "user_goal": user_goal,
            "turns": thread.get("turns", []),
        },
        default=str,
        indent=2,
    )

    try:
        response = await call_groq(SYSTEM_PROMPT, user_content, temperature=0.1, max_tokens=1000)
        parsed = _parse_response(response)
        return IntentResult(**parsed)
    except (GroqAnalysisError, ValueError, json.JSONDecodeError) as exc:
        logger.warning("Intent analysis failed: %s", exc)
        return IntentResult.fallback()


def _get_trace_schema_description(trace_schema_id: str) -> str:
    try:
        return TRACE_SCHEMA_DESCRIPTIONS.get(TraceSchemaId(trace_schema_id), "")
    except ValueError:
        return ""


def _safe_string(value: Any) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    return str(value)
