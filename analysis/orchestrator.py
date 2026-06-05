"""Schema-aware analysis orchestrator."""

import json
import logging
import time
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from analysis.groq_client import GroqAnalysisError, call_groq
from analysis.pipelines import (
    analyze_failure,
    analyze_friction,
    analyze_intent,
    analyze_outcome,
    analyze_root_cause,
)
from analysis.schemas.failure_schema import FailureResult
from analysis.schemas.intent_schema import IntentResult
from analysis.schemas.outcome_schema import OutcomeResult
from analysis.schemas.root_cause_schema import RootCauseResult
from analysis.schemas.friction_schema import FrictionResult
from schema_registry.trace_schemas import TraceSchemaId

logger = logging.getLogger(__name__)

PIPELINE_ROUTING = {
    TraceSchemaId.RAG_QA.value: [
        "intent",
        "outcome",
        "failure",
        "retrieval_quality",
    ],
    TraceSchemaId.SIMPLE_CHAT.value: [
        "intent",
        "outcome",
        "failure",
    ],
    TraceSchemaId.INTENT_ROUTER.value: [
        "intent",
        "outcome",
        "failure",
    ],
    TraceSchemaId.LINEAR_AGENT.value: [
        "intent",
        "outcome",
        "failure",
        "tool_health",
        "friction",
    ],
    TraceSchemaId.ITERATIVE_AGENT.value: [
        "intent",
        "outcome",
        "failure",
        "tool_health",
        "friction",
        "root_cause",
    ],
    TraceSchemaId.RETRIEVAL_AGENT.value: [
        "intent",
        "outcome",
        "failure",
        "retrieval_quality",
        "tool_health",
        "root_cause",
    ],
    TraceSchemaId.ROUTED_WORKFLOW.value: [
        "intent",
        "outcome",
        "failure",
        "root_cause",
    ],
    TraceSchemaId.PIPELINE_CHAIN.value: [
        "intent",
        "outcome",
        "failure",
    ],
    TraceSchemaId.CLASSIFIER_PIPELINE.value: [
        "intent",
        "outcome",
        "failure",
    ],
    TraceSchemaId.UNKNOWN.value: [
        "intent",
        "outcome",
    ],
}

SYSTEM_SUMMARY_PROMPT = (
    "Respond ONLY with valid JSON. No markdown. No preamble. "
    "Create a concise 4-6 sentence summary of the analysis results. "
    "Return a JSON object with a single field named 'summary'."
)


def _serialize_analysis_result(result: Any) -> Any:
    if hasattr(result, "dict"):
        return result.dict()
    return result


async def _generate_summary(thread: dict[str, Any], analysis_result: dict[str, Any]) -> str:
    content = json.dumps(
        {
            "thread_id": thread.get("thread_id"),
            "trace_schema_id": thread.get("trace_schema_id"),
            "user_goal": thread.get("user_goal"),
            "final_response": thread.get("final_response"),
            "analysis": analysis_result,
        },
        default=str,
        indent=2,
    )

    try:
        response = await call_groq(SYSTEM_SUMMARY_PROMPT, content, temperature=0.1, max_tokens=300)
        if isinstance(response, dict) and isinstance(response.get("summary"), str):
            return response["summary"].strip()
        raise ValueError("Missing summary field")
    except (GroqAnalysisError, ValueError, json.JSONDecodeError) as exc:
        logger.warning("Summary generation failed: %s", exc)
        return _build_fallback_summary(thread, analysis_result)


def _build_fallback_summary(thread: dict[str, Any], analysis_result: dict[str, Any]) -> str:
    intent = analysis_result.get("intent") or {}
    outcome = analysis_result.get("outcome") or {}
    failure = analysis_result.get("failure") or {}
    root_cause = analysis_result.get("root_cause") or {}
    fragments = [
        f"Trace {thread.get('thread_id')} was classified as {thread.get('trace_schema_id', 'unknown')}.",
        f"Detected intent: {intent.get('category', 'unknown')}.",
        f"Outcome was {outcome.get('result', 'unknown')} with {outcome.get('confidence', 'low')} confidence.",
    ]

    if failure.get("detected"):
        fragments.append(
            f"A failure was detected: {failure.get('category', 'unknown')} ({failure.get('severity', 'low')})."
        )
    else:
        fragments.append("No failure was detected in the available trace data.")

    if root_cause and root_cause.get("root_cause_type") not in (None, "none", "unknown"):
        fragments.append(
            f"The likely root cause is {root_cause.get('root_cause_type')} in {root_cause.get('root_cause_component')}.")
    elif root_cause:
        fragments.append("Root cause analysis did not identify a specific problem.")

    if thread.get("final_response"):
        fragments.append("A final response was observed in the trace.")
    else:
        fragments.append("No final response was found in the trace.")

    return " ".join(fragments)


async def run_analysis(thread: dict[str, Any]) -> tuple[dict[str, Any], dict[str, int]]:
    """Run schema-aware analysis pipelines for a thread."""
    trace_schema_id = str(thread.get("trace_schema_id", TraceSchemaId.UNKNOWN.value))
    pipeline_names = PIPELINE_ROUTING.get(trace_schema_id, ["intent", "outcome"])

    pipeline_timings: dict[str, int] = {}
    analysis_results: dict[str, Any] = {
        "intent": _serialize_analysis_result(IntentResult.fallback()),
        "outcome": _serialize_analysis_result(OutcomeResult.fallback()),
        "failure": _serialize_analysis_result(FailureResult.fallback()),
        "friction": None,
        "root_cause": None,
    }

    async def _run_pipeline(name: str) -> Any:
        if name == "intent":
            return await analyze_intent(thread)
        if name == "outcome":
            return await analyze_outcome(thread)
        if name == "failure":
            return await analyze_failure(thread)
        if name == "friction":
            return await analyze_friction(thread)
        if name == "root_cause":
            return await analyze_root_cause(thread)
        logger.warning("No implementation for analysis pipeline '%s', skipping.", name)
        return None

    # Always run intent and outcome first
    for pipeline_name in ["intent", "outcome"]:
        if pipeline_name in pipeline_names:
            start = time.monotonic()
            try:
                result = await _run_pipeline(pipeline_name)
                analysis_results[pipeline_name] = _serialize_analysis_result(result)
            except Exception as exc:  # pylint: disable=broad-except
                logger.warning("Pipeline %s failed: %s", pipeline_name, exc)
                fallback = {
                    "intent": IntentResult.fallback,
                    "outcome": OutcomeResult.fallback,
                }[pipeline_name]()
                analysis_results[pipeline_name] = _serialize_analysis_result(fallback)
            pipeline_timings[pipeline_name] = int((time.monotonic() - start) * 1000)

    # Failure should run after outcome if routed
    if "failure" in pipeline_names:
        start = time.monotonic()
        try:
            result = await analyze_failure(thread)
            analysis_results["failure"] = _serialize_analysis_result(result)
        except Exception as exc:  # pylint: disable=broad-except
            logger.warning("Pipeline failure failed: %s", exc)
            analysis_results["failure"] = _serialize_analysis_result(FailureResult.fallback())
        pipeline_timings["failure"] = int((time.monotonic() - start) * 1000)

    # Friction may be independent
    if "friction" in pipeline_names:
        start = time.monotonic()
        try:
            result = await analyze_friction(thread)
            analysis_results["friction"] = _serialize_analysis_result(result)
        except Exception as exc:  # pylint: disable=broad-except
            logger.warning("Pipeline friction failed: %s", exc)
            analysis_results["friction"] = _serialize_analysis_result(FrictionResult.fallback())
        pipeline_timings["friction"] = int((time.monotonic() - start) * 1000)

    # Root cause only if pipeline routed and failure detected
    if "root_cause" in pipeline_names:
        failure_data = analysis_results.get("failure") or {}
        if failure_data.get("detected"):
            start = time.monotonic()
            try:
                thread["outcome"] = analysis_results.get("outcome")
                result = await analyze_root_cause(thread)
                thread.pop("outcome", None)
                analysis_results["root_cause"] = _serialize_analysis_result(result)
            except Exception as exc:  # pylint: disable=broad-except
                logger.warning("Pipeline root_cause failed: %s", exc)
                analysis_results["root_cause"] = _serialize_analysis_result(RootCauseResult.fallback())
            pipeline_timings["root_cause"] = int((time.monotonic() - start) * 1000)
        else:
            analysis_results["root_cause"] = None

    summary = await _generate_summary(thread, analysis_results)

    analysis_result = {
        "analysis_id": str(uuid4()),
        "thread_id": thread.get("thread_id"),
        "trace_schema_id": trace_schema_id,
        "analyzed_at": datetime.now(timezone.utc),
        "intent": analysis_results["intent"],
        "outcome": analysis_results["outcome"],
        "failure": analysis_results["failure"],
        "friction": analysis_results["friction"],
        "root_cause": analysis_results["root_cause"],
        "summary": summary,
    }

    total_ms = sum(pipeline_timings.values())
    pipeline_timings["total_analysis_ms"] = total_ms
    return analysis_result, pipeline_timings
