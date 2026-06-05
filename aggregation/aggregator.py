"""Compute aggregated insights from analysis and thread metrics."""

import logging
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from typing import Any

from reports.report_generator import generate_reports
from storage.repositories.analysis_repo import get_recent_analyses
from storage.repositories.metrics_repo import get_recent_metrics

logger = logging.getLogger(__name__)


def _flatten_list(values: list[Any]) -> list[Any]:
    flattened: list[Any] = []
    for value in values:
        if isinstance(value, list):
            flattened.extend(value)
        else:
            flattened.append(value)
    return flattened


async def compute_aggregated_insights(days_back: int = 7) -> dict[str, Any]:
    """Compute aggregated insights across recent analysis and thread metrics."""
    analyses = await get_recent_analyses(days_back)
    metrics = await get_recent_metrics(days_back)

    thread_ids = {item["thread_id"] for item in analyses if item.get("thread_id")} | {
        item["thread_id"] for item in metrics if item.get("thread_id")
    }
    total_threads = len(thread_ids)

    trace_schema_distribution: Counter[str] = Counter()
    outcome_distribution: Counter[str] = Counter()
    intent_distribution: Counter[str] = Counter()
    language_distribution: Counter[str] = Counter()
    failure_breakdown: Counter[str] = Counter()
    unsupported_workflows: set[str] = set()
    friction_point_counts: Counter[str] = Counter()

    for analysis in analyses:
        schema_id = analysis.get("trace_schema_id") or "unknown"
        trace_schema_distribution[schema_id] += 1
        if schema_id == "unknown":
            unsupported_workflows.add(schema_id)

        outcome = analysis.get("outcome") or {}
        outcome_distribution[outcome.get("result") or "unknown"] += 1

        intent = analysis.get("intent") or {}
        intent_distribution[intent.get("category") or "unknown"] += 1
        language_distribution[intent.get("language") or "unknown"] += 1

        failure = analysis.get("failure") or {}
        if failure.get("detected"):
            failure_breakdown[failure.get("category") or "unknown"] += 1

        friction = analysis.get("friction") or {}
        points = friction.get("friction_points") or []
        for point in points:
            if isinstance(point, str) and point.strip():
                friction_point_counts[point.strip()] += 1

    total_duration_ms_values: list[int] = []
    latency_sums: dict[str, int] = defaultdict(int)
    latency_counts: dict[str, int] = defaultdict(int)
    tool_error_sum = 0
    api_error_sum = 0
    tool_call_sum = 0
    api_call_sum = 0
    abandonment_signals = 0
    model_counts: Counter[str] = Counter()
    token_totals = 0
    token_threads = 0
    detected_intent_counts: Counter[str] = Counter()
    most_failing_nodes: Counter[str] = Counter()

    for metric in metrics:
        total_duration = metric.get("total_duration_ms")
        if isinstance(total_duration, (int, float)):
            total_duration_ms_values.append(int(total_duration))

        latency_by_node_type = metric.get("latency_by_node_type") or {}
        for node_type, value in latency_by_node_type.items():
            if isinstance(value, (int, float)):
                latency_sums[node_type] += int(value)
                latency_counts[node_type] += 1

        tool_error_sum += int(metric.get("tool_error_count") or 0)
        api_error_sum += int(metric.get("api_error_count") or 0)
        tool_call_sum += int(metric.get("tool_call_count") or 0)
        api_call_sum += int(metric.get("api_call_count") or 0)

        if metric.get("abandonment_signal"):
            abandonment_signals += 1

        for model_name in metric.get("model_names_used") or []:
            if isinstance(model_name, str) and model_name.strip():
                model_counts[model_name.strip()] += 1

        total_tokens = metric.get("total_tokens")
        if isinstance(total_tokens, int):
            token_totals += total_tokens
            token_threads += 1

        detected_intents = metric.get("detected_intents") or []
        for detected in detected_intents:
            if isinstance(detected, dict):
                intent_name = detected.get("intent") or detected.get("category")
            else:
                intent_name = detected
            if isinstance(intent_name, str) and intent_name.strip():
                detected_intent_counts[intent_name.strip()] += 1

        if metric.get("tool_error_count") and metric.get("tool_names_called"):
            for tool_name in metric.get("tool_names_called") or []:
                if isinstance(tool_name, str) and tool_name.strip():
                    most_failing_nodes[tool_name.strip()] += 1

    avg_total_duration_ms = (
        sum(total_duration_ms_values) / len(total_duration_ms_values)
        if total_duration_ms_values
        else None
    )

    latency_by_node_type = {
        node_type: int(latency_sums[node_type] / latency_counts[node_type])
        if latency_counts[node_type]
        else 0
        for node_type in [
            "llm",
            "retriever",
            "tool",
            "api",
            "classifier",
            "router",
            "post_processor",
        ]
    }

    tool_error_rate_pct = (
        (tool_error_sum / tool_call_sum) * 100 if tool_call_sum > 0 else 0.0
    )
    api_error_rate_pct = (
        (api_error_sum / api_call_sum) * 100 if api_call_sum > 0 else 0.0
    )

    if total_threads > 0:
        abandonment_rate_pct = (abandonment_signals / total_threads) * 100
    else:
        abandonment_rate_pct = 0.0

    top_friction_points = [
        point for point, _ in friction_point_counts.most_common(10)
    ]
    top_detected_intents = [
        intent for intent, _ in detected_intent_counts.most_common(10)
    ]
    most_failing_nodes_list = [
        node for node, _ in most_failing_nodes.most_common(10)
    ]

    aggregated = {
        "period_days": days_back,
        "total_threads": total_threads,
        "trace_schema_distribution": dict(trace_schema_distribution),
        "outcome_distribution": {
            outcome: {
                "count": count,
                "pct": round((count / total_threads) * 100, 2) if total_threads else 0.0,
            }
            for outcome, count in outcome_distribution.items()
        },
        "abandonment_rate_pct": round(abandonment_rate_pct, 2),
        "intent_distribution": dict(intent_distribution),
        "language_distribution": dict(language_distribution),
        "failure_rate_pct": round(
            (sum(failure_breakdown.values()) / total_threads) * 100 if total_threads else 0.0,
            2,
        ),
        "failure_breakdown": dict(failure_breakdown),
        "top_friction_points": top_friction_points,
        "unsupported_workflows": sorted(list(unsupported_workflows)),
        "avg_total_duration_ms": round(avg_total_duration_ms, 2) if avg_total_duration_ms is not None else None,
        "latency_by_node_type": latency_by_node_type,
        "tool_error_rate_pct": round(tool_error_rate_pct, 2),
        "api_error_rate_pct": round(api_error_rate_pct, 2),
        "most_failing_nodes": most_failing_nodes_list,
        "abandonment_signals": abandonment_signals,
        "total_tokens_consumed": token_totals if token_threads > 0 else None,
        "avg_tokens_per_thread": round(token_totals / token_threads, 2) if token_threads > 0 else None,
        "model_distribution": dict(model_counts),
        "top_detected_intents": top_detected_intents,
        "generated_at": datetime.utcnow().isoformat() + "Z",
    }

    return aggregated


async def compute_trends(days_back: int = 7) -> dict[str, Any]:
    """Compute recent trends and report-ready insights."""
    aggregated_insights = await compute_aggregated_insights(days_back)
    reports = await generate_reports(aggregated_insights)

    return {
        "operational": aggregated_insights,
        "engineering_report": reports.get("engineering_report"),
        "product_report": reports.get("product_report"),
    }
