"""Thread reconstruction and turn extraction for grouped runs."""

import logging
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any

from schema_registry.node_schemas import (
    ClassifiedNode,
    NodeType,
    extract_assistant_message,
    extract_user_message,
    get_execution_order,
)
from schema_registry.trace_schemas import TraceSchemaId
from config import settings

logger = logging.getLogger(__name__)


def _parse_time(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            pass
    return None


def _sort_runs(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        runs,
        key=lambda raw_run: (
            raw_run.get("execution_order", get_execution_order(raw_run)),
            _parse_time(raw_run.get("start_time")) or datetime.min.replace(tzinfo=timezone.utc),
        ),
    )


def group_runs_by_thread(raw_runs: list[dict[str, Any]]) -> dict[str, tuple[list[dict[str, Any]], str]]:
    """Group raw runs into threads using top-level thread_id, trace_id, or heuristic session grouping."""
    threads: dict[str, list[dict[str, Any]]] = {}
    reconstruction_methods: dict[str, str] = {}
    fallback_sessions: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for raw_run in raw_runs:
        thread_id = raw_run.get("thread_id")
        if thread_id:
            threads.setdefault(thread_id, []).append(raw_run)
            reconstruction_methods[thread_id] = "thread_id"
            continue

        trace_id = raw_run.get("trace_id")
        if trace_id:
            threads.setdefault(trace_id, []).append(raw_run)
            reconstruction_methods[trace_id] = "trace_id"
            continue

        session_id = raw_run.get("session_id") or "unknown_session"
        fallback_sessions[session_id].append(raw_run)

    for session_id, session_runs in fallback_sessions.items():
        sorted_runs = sorted(
            session_runs,
            key=lambda raw_run: _parse_time(raw_run.get("start_time")) or datetime.min.replace(tzinfo=timezone.utc),
        )
        current_bucket: list[dict[str, Any]] = []
        bucket_index = 0
        last_time: datetime | None = None
        for raw_run in sorted_runs:
            run_time = _parse_time(raw_run.get("start_time")) or datetime.min.replace(tzinfo=timezone.utc)
            if not current_bucket:
                current_bucket.append(raw_run)
                last_time = run_time
                continue

            if last_time is not None and run_time - last_time > timedelta(minutes=settings.thread_gap_minutes):
                synthetic_id = f"heuristic_{session_id}_{bucket_index}"
                threads[synthetic_id] = current_bucket[:]
                reconstruction_methods[synthetic_id] = "heuristic"
                bucket_index += 1
                current_bucket = [raw_run]
            else:
                current_bucket.append(raw_run)
            last_time = run_time

        if current_bucket:
            synthetic_id = f"heuristic_{session_id}_{bucket_index}"
            threads[synthetic_id] = current_bucket[:]
            reconstruction_methods[synthetic_id] = "heuristic"

    return {
        thread_id: (_sort_runs(runs), reconstruction_methods.get(thread_id, "thread_id"))
        for thread_id, runs in threads.items()
    }


def _build_turn(run: dict[str, Any], role: str, content: str) -> dict[str, Any]:
    return {
        "turn_index": 0,
        "role": role,
        "content": content,
        "timestamp": _parse_time(run.get("start_time")) or datetime.now(timezone.utc),
        "run_id": run.get("id"),
    }


def extract_turns(
    runs: list[dict[str, Any]],
    classified_nodes: list[ClassifiedNode],
    trace_schema_id: TraceSchemaId | None = None,
) -> list[dict[str, Any]]:
    """Extract conversation turns from raw runs and classified nodes."""
    turns: list[dict[str, Any]] = []
    sorted_runs = _sort_runs(runs)
    has_llm = any(node.node_type == NodeType.LLM for node in classified_nodes)
    user_added = set()

    if has_llm:
        for raw_run in sorted_runs:
            if raw_run.get("run_type") != "llm":
                continue
            user_message = extract_user_message(raw_run)
            assistant_message = extract_assistant_message(raw_run)
            if user_message:
                turn = _build_turn(raw_run, "user", user_message)
                turns.append(turn)
                user_added.add((raw_run.get("id"), "user"))
            if assistant_message:
                turn = _build_turn(raw_run, "assistant", assistant_message)
                turns.append(turn)
    else:
        root_run = sorted_runs[0] if sorted_runs else None
        if root_run is not None:
            user_message = extract_user_message(root_run)
            if user_message:
                turns.append(_build_turn(root_run, "user", user_message))
        for raw_run in sorted_runs:
            if raw_run.get("run_type") == "chain" and raw_run.get("name"):
                name = raw_run["name"].lower()
                if any(keyword in name for keyword in ["postprocess", "maybe_translate", "translate", "format"]):
                    assistant_message = extract_assistant_message(raw_run)
                    if assistant_message:
                        turns.append(_build_turn(raw_run, "assistant", assistant_message))
        if not turns and root_run is not None:
            assistant_message = extract_assistant_message(root_run)
            if assistant_message:
                turns.append(_build_turn(root_run, "assistant", assistant_message))

    for index, turn in enumerate(sorted(turns, key=lambda item: (_parse_time(item.get("timestamp")) or datetime.min.replace(tzinfo=timezone.utc), item.get("role")))):
        turn["turn_index"] = index
    return turns


def extract_detected_intents(classified_nodes: list[ClassifiedNode]) -> list[dict[str, Any]]:
    """Pull detected intents from CLASSIFIER nodes."""
    detected = []
    for node in classified_nodes:
        if node.node_type != NodeType.CLASSIFIER:
            continue
        metadata = node.node_metadata or {}
        intent = metadata.get("detected_intent")
        if not intent:
            continue
        detected.append(
            {
                "intent": intent,
                "sub_intent": metadata.get("sub_intent"),
                "confidence": metadata.get("confidence"),
                "classifier": metadata.get("classifier_name") or node.name,
            }
        )
    return detected


def build_thread(
    thread_id: str,
    runs: list[dict[str, Any]],
    classified_nodes: list[ClassifiedNode],
    trace_schema_id: TraceSchemaId,
    trace_confidence: float,
    trace_method: str,
    reconstruction_method: str,
) -> dict[str, Any]:
    """Build a full ClassifiedTrace dictionary from grouped runs and classifications."""
    sorted_runs = _sort_runs(runs)
    turns = extract_turns(sorted_runs, classified_nodes, trace_schema_id)
    user_goal = next((turn["content"] for turn in turns if turn["role"] == "user" and turn["content"]), "")
    final_response = next(
        (turn["content"] for turn in reversed(turns) if turn["role"] == "assistant" and turn["content"]),
        None,
    )
    detected_intents = extract_detected_intents(classified_nodes)
    tool_calls = [
        {
            "tool_name": node.node_metadata.get("tool_name") or node.name,
            "run_id": node.run_id,
            "status": node.status,
            "latency_ms": node.latency_ms,
        }
        for node in classified_nodes
        if node.node_type == NodeType.TOOL
    ]

    started_at = None
    ended_at = None
    for run in sorted_runs:
        start = _parse_time(run.get("start_time"))
        end = _parse_time(run.get("end_time"))
        if start is not None and (started_at is None or start < started_at):
            started_at = start
        if end is not None and (ended_at is None or end > ended_at):
            ended_at = end

    total_duration_ms = None
    if started_at is not None and ended_at is not None:
        total_duration_ms = int((ended_at - started_at).total_seconds() * 1000)

    debug_refs = {}
    if sorted_runs and isinstance(sorted_runs[0].get("debug_refs"), dict):
        debug_refs = sorted_runs[0].get("debug_refs", {})

    thread = {
        "thread_id": thread_id,
        "source": "langsmith",
        "project_name": sorted_runs[0].get("project_name") or settings.langsmith_project_name,
        "session_id": sorted_runs[0].get("session_id"),
        "started_at": started_at,
        "ended_at": ended_at,
        "total_duration_ms": total_duration_ms,
        "trace_schema_id": trace_schema_id.value,
        "trace_classification_method": trace_method,
        "trace_classification_confidence": trace_confidence,
        "classified_nodes": [node.model_dump() for node in classified_nodes],
        "turns": turns,
        "user_goal": user_goal,
        "final_response": final_response,
        "detected_intents": detected_intents,
        "tool_calls": tool_calls,
        "reconstruction_method": reconstruction_method,
        "run_count": len(sorted_runs),
        "debug_refs": debug_refs,
        "ingested_at": datetime.now(timezone.utc),
        "status": "pending",
    }
    return thread
