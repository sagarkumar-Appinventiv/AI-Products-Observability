"""Generate engineering and product reports from aggregated insights."""

from datetime import datetime
from typing import Any


def _summary_line(label: str, value: Any) -> str:
    return f"{label}: {value}"


async def generate_engineering_report(insights: dict[str, Any]) -> dict[str, Any]:
    """Generate an engineering-focused report from aggregated insights."""
    summary_lines = [
        _summary_line("Period (days)", insights.get("period_days")),
        _summary_line("Total threads analyzed", insights.get("total_threads")),
        _summary_line("Top trace schema", max(insights.get("trace_schema_distribution", {}), key=insights.get("trace_schema_distribution", {}).get, default="unknown")),
        _summary_line("Failure rate (%)", insights.get("failure_rate_pct")),
        _summary_line("Tool error rate (%)", insights.get("tool_error_rate_pct")),
        _summary_line("API error rate (%)", insights.get("api_error_rate_pct")),
        _summary_line("Average duration ms", insights.get("avg_total_duration_ms")),
    ]

    return {
        "report_type": "engineering",
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "title": "Engineering Insights Report",
        "summary": " ".join(summary_lines),
        "details": {
            "trace_schema_distribution": insights.get("trace_schema_distribution", {}),
            "outcome_distribution": insights.get("outcome_distribution", {}),
            "failure_breakdown": insights.get("failure_breakdown", {}),
            "latency_by_node_type": insights.get("latency_by_node_type", {}),
            "most_failing_nodes": insights.get("most_failing_nodes", []),
            "top_friction_points": insights.get("top_friction_points", []),
            "unsupported_workflows": insights.get("unsupported_workflows", []),
        },
    }


async def generate_product_report(insights: dict[str, Any]) -> dict[str, Any]:
    """Generate a product-focused report from aggregated insights."""
    summary_lines = [
        _summary_line("Period (days)", insights.get("period_days")),
        _summary_line("Abandonment rate (%)", insights.get("abandonment_rate_pct")),
        _summary_line("Most frequent intents", ", ".join(insights.get("top_detected_intents", [])[:5]) or "none"),
        _summary_line("Most common friction points", ", ".join(insights.get("top_friction_points", [])[:5]) or "none"),
        _summary_line("Total tokens consumed", insights.get("total_tokens_consumed")),
    ]

    return {
        "report_type": "product",
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "title": "Product Insights Report",
        "summary": " ".join(summary_lines),
        "details": {
            "abandonment_rate_pct": insights.get("abandonment_rate_pct"),
            "intent_distribution": insights.get("intent_distribution", {}),
            "language_distribution": insights.get("language_distribution", {}),
            "top_friction_points": insights.get("top_friction_points", []),
            "model_distribution": insights.get("model_distribution", {}),
            "unsupported_workflows": insights.get("unsupported_workflows", []),
        },
    }


async def generate_reports(insights: dict[str, Any]) -> dict[str, Any]:
    """Generate both engineering and product reports."""
    engineering = await generate_engineering_report(insights)
    product = await generate_product_report(insights)
    return {
        "engineering_report": engineering,
        "product_report": product,
    }
