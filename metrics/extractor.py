"""Metrics extractor for classified threads."""

from typing import Any

from schema_registry.node_schemas import NodeType


def _node_type_value(node_type: Any) -> str:
    if hasattr(node_type, "value"):
        return str(node_type.value)
    return str(node_type)


def extract_metrics(thread: dict[str, Any], pipeline_timings: dict[str, int]) -> dict[str, Any]:
    """Extract thread metrics from a classified thread and pipeline timings."""
    classified_nodes = thread.get("classified_nodes", []) or []
    latency_by_node_type = {
        NodeType.LLM.value: 0,
        NodeType.RETRIEVER.value: 0,
        NodeType.TOOL.value: 0,
        NodeType.API.value: 0,
        NodeType.CLASSIFIER.value: 0,
        NodeType.ROUTER.value: 0,
        NodeType.POST_PROCESSOR.value: 0,
    }

    slowest_node_name = None
    slowest_node_type = None
    max_latency = -1
    model_names_used: set[str] = set()
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    llm_token_counts = 0
    tool_names_called: set[str] = set()
    tool_call_count = 0
    tool_error_count = 0
    tool_timeout_count = 0
    api_call_count = 0
    api_error_count = 0
    retrieval_count = 0
    empty_retrieval = None
    classifier_node_count = 0

    for node in classified_nodes:
        node_type = _node_type_value(node.get("node_type"))
        latency_ms = node.get("latency_ms") or 0

        if node_type in latency_by_node_type:
            latency_by_node_type[node_type] += latency_ms

        if latency_ms >= 0 and latency_ms > max_latency:
            max_latency = latency_ms
            slowest_node_name = node.get("name")
            slowest_node_type = node_type

        if node_type == NodeType.LLM.value:
            node_metadata = node.get("node_metadata", {}) or {}
            model_name = node_metadata.get("model_name")
            if model_name:
                model_names_used.add(model_name)
            token_usage = node.get("token_usage") or {}
            if hasattr(token_usage, "get"):
                total = token_usage.get("total_tokens")
                prompt = token_usage.get("prompt_tokens")
                completion = token_usage.get("completion_tokens")
            else:
                total = None
                prompt = None
                completion = None
            if isinstance(total, int):
                total_tokens += total
                llm_token_counts += 1
            if isinstance(prompt, int):
                prompt_tokens += prompt
            if isinstance(completion, int):
                completion_tokens += completion

        if node_type == NodeType.TOOL.value:
            tool_call_count += 1
            node_metadata = node.get("node_metadata", {}) or {}
            tool_name = node_metadata.get("tool_name")
            if tool_name:
                tool_names_called.add(tool_name)
            tool_status = str(node.get("status", "")).lower()
            if tool_status == "error":
                tool_error_count += 1
            if tool_status == "timeout" or "timeout" in str(node.get("error_message", "")).lower():
                tool_timeout_count += 1

        if node_type == NodeType.API.value:
            api_call_count += 1
            if str(node.get("status", "")).lower() == "error":
                api_error_count += 1

        if node_type == NodeType.RETRIEVER.value:
            retrieval_count += 1
            outputs_preview = node.get("outputs_preview")
            if outputs_preview is None or outputs_preview == {}:
                empty_retrieval = True

        if node_type == NodeType.CLASSIFIER.value:
            classifier_node_count += 1

    if retrieval_count == 0:
        empty_retrieval = None
    elif empty_retrieval is None:
        empty_retrieval = False

    turns = thread.get("turns", []) or []
    abandonment_signal = False
    if turns:
        last_turn = turns[-1]
        abandonment_signal = last_turn.get("role") == "user"
    if not thread.get("final_response"):
        abandonment_signal = True

    detected_intents = thread.get("detected_intents") or []

    return {
        "thread_id": thread.get("thread_id"),
        "trace_schema_id": thread.get("trace_schema_id"),
        "started_at": thread.get("started_at"),
        "total_duration_ms": thread.get("total_duration_ms"),
        "latency_by_node_type": latency_by_node_type,
        "slowest_node": slowest_node_name,
        "slowest_node_type": slowest_node_type,
        "total_prompt_tokens": prompt_tokens if llm_token_counts > 0 else None,
        "total_completion_tokens": completion_tokens if llm_token_counts > 0 else None,
        "total_tokens": total_tokens if llm_token_counts > 0 else None,
        "model_names_used": sorted(model_names_used),
        "tool_call_count": tool_call_count,
        "tool_error_count": tool_error_count,
        "tool_timeout_count": tool_timeout_count,
        "tool_names_called": sorted(tool_names_called),
        "api_call_count": api_call_count,
        "api_error_count": api_error_count,
        "retrieval_count": retrieval_count if retrieval_count > 0 else None,
        "empty_retrieval": empty_retrieval,
        "classifier_node_count": classifier_node_count if classifier_node_count > 0 else None,
        "detected_intents": detected_intents,
        "turn_count": len(turns),
        "abandonment_signal": abandonment_signal,
        "pipeline_timings": pipeline_timings,
    }
