"""Rule-based node classification with optional LLM disambiguation."""

import json
import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from config import settings
from ingestion.classifier.llm_disambiguator import disambiguate_nodes
from schema_registry.node_schemas import (
    APINodeMetadata,
    AgentNodeMetadata,
    ClassifierNodeMetadata,
    ClassifiedNode,
    HumanHandoffNodeMetadata,
    LLMNodeMetadata,
    MemoryNodeMetadata,
    NodeType,
    PostProcessorNodeMetadata,
    RetrieverNodeMetadata,
    RouterNodeMetadata,
    ToolNodeMetadata,
    TokenUsage,
    extract_assistant_message,
    extract_model_name,
    extract_token_usage,
    extract_user_message,
    get_execution_order,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Rule:
    node_type: NodeType
    confidence: float
    condition: Any
    notes: str = ""


def name_contains_any(name: str, keywords: list[str]) -> bool:
    name_lower = name.lower() if isinstance(name, str) else ""
    return any(kw in name_lower for kw in keywords)


def name_is_any(name: str, exact_names: list[str]) -> bool:
    if not isinstance(name, str):
        return False
    return name.lower() in [n.lower() for n in exact_names]


def child_count(node: dict[str, Any]) -> int:
    return len(node.get("child_runs", []) or [])


def child_contains_type(node: dict[str, Any], run_type: str) -> bool:
    return any(
        isinstance(child, dict) and child.get("run_type") == run_type
        for child in node.get("child_runs", [])
    )


RULE_BASED_NODE_CLASSIFICATION: list[Rule] = [
    Rule(
        node_type=NodeType.LLM,
        confidence=0.98,
        condition=lambda node: node.get("run_type") == "llm",
        notes="Always reliable. AzureChatOpenAI, ChatOpenAI, etc.",
    ),
    Rule(
        node_type=NodeType.RETRIEVER,
        confidence=0.98,
        condition=lambda node: node.get("run_type") == "retriever",
    ),
    Rule(
        node_type=NodeType.API,
        confidence=0.88,
        condition=lambda node: node.get("run_type") == "tool"
        and name_contains_any(
            node.get("name", ""),
            ["api", "http", "request", "fetch", "endpoint", "call"],
        ),
    ),
    Rule(
        node_type=NodeType.TOOL,
        confidence=0.92,
        condition=lambda node: node.get("run_type") == "tool",
    ),
    Rule(
        node_type=NodeType.HUMAN_HANDOFF,
        confidence=0.92,
        condition=lambda node: node.get("run_type") == "chain"
        and name_is_any(node.get("name", ""), ["human", "human_node", "human_handoff", "hitl"]),
    ),
    Rule(
        node_type=NodeType.CLASSIFIER,
        confidence=0.88,
        condition=lambda node: node.get("run_type") == "chain"
        and name_contains_any(
            node.get("name", ""),
            ["classify", "classification", "intent_classif"],
        ),
        notes="e.g., classify_intention, classify_intention_v5, v5_signals_collect_cheap",
    ),
    Rule(
        node_type=NodeType.ROUTER,
        confidence=0.87,
        condition=lambda node: node.get("run_type") == "chain"
        and name_contains_any(
            node.get("name", ""),
            ["router_condition", "tools_condition", "should_continue", "route_tool", "_condition"],
        ),
        notes="e.g., intent_router_condition, preprocess_router_condition, tools_condition",
    ),
    Rule(
        node_type=NodeType.POST_PROCESSOR,
        confidence=0.88,
        condition=lambda node: node.get("run_type") == "chain"
        and name_contains_any(
            node.get("name", ""),
            ["postprocess", "normalize", "format_payload", "maybe_translate", "translate_response"],
        ),
        notes="e.g., postprocess, normalize_and_format_payload, maybe_translate_response",
    ),
    Rule(
        node_type=NodeType.ROUTER,
        confidence=0.82,
        condition=lambda node: node.get("run_type") == "chain"
        and name_contains_any(node.get("name", ""), ["router", "route", "switch"])
        and not name_contains_any(node.get("name", ""), ["route_tool"]),
    ),
    Rule(
        node_type=NodeType.MEMORY,
        confidence=0.80,
        condition=lambda node: node.get("run_type") == "chain"
        and name_contains_any(node.get("name", ""), ["memory", "remember", "recall", "store"]),
    ),
    Rule(
        node_type=NodeType.AGENT,
        confidence=0.72,
        condition=lambda node: node.get("run_type") == "chain"
        and bool(node.get("child_runs"))
        and child_count(node) > 5,
        notes="Large chain wrappers with many children are likely agent orchestrators",
    ),
    Rule(
        node_type=NodeType.RETRIEVER,
        confidence=0.75,
        condition=lambda node: node.get("run_type") == "chain"
        and child_contains_type(node, "retriever"),
        notes="Chain that wraps a retriever",
    ),
    Rule(
        node_type=NodeType.CHAIN,
        confidence=0.50,
        condition=lambda node: node.get("run_type") == "chain",
        notes="Generic chain — send to LLM disambiguator",
    ),
    Rule(
        node_type=NodeType.UNKNOWN,
        confidence=0.30,
        condition=lambda node: True,
    ),
]


def _truncate(text: str, limit: int) -> str:
    return text[:limit] if isinstance(text, str) else ""


def _stringify(value: Any) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, default=str, ensure_ascii=False)
    except Exception:
        return str(value)


def _parse_datetime(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            pass
    raise ValueError("Invalid datetime value")


def _get_error_message(raw_run: dict[str, Any]) -> str | None:
    error = raw_run.get("error")
    if error is None:
        return None
    return _truncate(_stringify(error), 500)


def _get_summary(raw_run: dict[str, Any], preview_key: str) -> str | None:
    preview = raw_run.get(preview_key)
    if preview is None:
        return None
    if isinstance(preview, str):
        return _truncate(preview, 300)
    return _truncate(_stringify(preview), 300)


def _get_classifier_details(raw_run: dict[str, Any]) -> dict[str, Any]:
    outputs_preview = raw_run.get("outputs_preview") or {}
    detected_intent = outputs_preview.get("intent")
    if detected_intent is None:
        detected_intent = outputs_preview.get("detected_intent")
    confidence = outputs_preview.get("confidence")
    classifier_path = outputs_preview.get("classifier_path") or outputs_preview.get("path")
    return {
        "classifier_name": raw_run.get("name", ""),
        "detected_intent": _safe_string(detected_intent) or None,
        "confidence": _safe_float(confidence),
        "classifier_path": _safe_string(classifier_path) or None,
        "child_count": child_count(raw_run),
    }


def _safe_string(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    try:
        return str(value)
    except Exception:
        return None


def _safe_float(value: Any) -> float | None:
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _build_node_metadata(raw_run: dict[str, Any], node_type: NodeType) -> dict[str, Any]:
    outputs_preview = raw_run.get("outputs_preview") or {}
    inputs_preview = raw_run.get("inputs_preview") or {}
    extra = raw_run.get("extra") or {}
    if not isinstance(outputs_preview, dict):
        outputs_preview = {}
    if not isinstance(inputs_preview, dict):
        inputs_preview = {}

    if node_type == NodeType.LLM:
        llm_output = outputs_preview.get("llm_output") or {}
        generations = outputs_preview.get("generations") or []
        finish_reason = None
        if isinstance(generations, list) and generations:
            try:
                first = generations[0][0]
                finish_reason = first.get("generation_info", {}).get("finish_reason")
            except (IndexError, AttributeError, TypeError):
                finish_reason = None

        tool_calls = []
        if isinstance(outputs_preview.get("tool_calls"), list):
            tool_calls = [
                _safe_string(call.get("tool_name"))
                for call in outputs_preview.get("tool_calls", [])
                if isinstance(call, dict)
            ]

        temperature = None
        if isinstance(extra, dict):
            invocation = extra.get("invocation_params") or {}
            temperature = _safe_float(invocation.get("temperature"))
        if temperature is None:
            temperature = _safe_float(llm_output.get("temperature"))

        return LLMNodeMetadata(
            model_name=extract_model_name(raw_run),
            model_provider=_safe_string(llm_output.get("model_provider")) or None,
            temperature=temperature,
            finish_reason=_safe_string(finish_reason) or None,
            tool_calls_made=tool_calls,
        ).model_dump()

    if node_type == NodeType.CLASSIFIER:
        details = _get_classifier_details(raw_run)
        return ClassifierNodeMetadata(**details).model_dump()

    if node_type == NodeType.ROUTER:
        child_names = [
            _safe_string(child.get("name"))
            for child in raw_run.get("child_runs", [])
            if isinstance(child, dict)
        ]
        branch_taken = None
        if child_names:
            branch_taken = child_names[0]
        return RouterNodeMetadata(
            branch_taken=_safe_string(branch_taken) or None,
            branches_available=[name for name in child_names if name],
        ).model_dump()

    if node_type == NodeType.TOOL:
        tool_input_str = inputs_preview.get("input")
        if not isinstance(tool_input_str, str):
            tool_input_str = _stringify(inputs_preview)
        return ToolNodeMetadata(
            tool_name=_safe_string(raw_run.get("name")) or "",
            tool_input_str=_safe_string(tool_input_str) or None,
            tool_call_id=_safe_string(extra.get("tool_call_id")) or None,
            output_has_update=bool(
                isinstance(outputs_preview.get("output"), dict)
                and outputs_preview.get("output", {}).get("update")
            ),
        ).model_dump()

    if node_type == NodeType.POST_PROCESSOR:
        operation = None
        name = raw_run.get("name", "")
        if name and isinstance(name, str):
            if name_contains_any(name, ["translate", "maybe_translate"]):
                operation = "translate"
            elif name_contains_any(name, ["normalize", "format", "postprocess"]):
                operation = name.lower()
        return PostProcessorNodeMetadata(operation=_safe_string(operation) or None).model_dump()

    if node_type == NodeType.HUMAN_HANDOFF:
        name = raw_run.get("name", "")
        if name_contains_any(name, ["human", "hitl"]):
            handoff_type = "human_in_loop"
        else:
            handoff_type = "unknown"
        return HumanHandoffNodeMetadata(handoff_type=handoff_type).model_dump()

    if node_type == NodeType.RETRIEVER:
        chunks = outputs_preview.get("chunks") or outputs_preview.get("documents") or []
        top_score = outputs_preview.get("top_score")
        return RetrieverNodeMetadata(
            chunks_returned=len(chunks) if isinstance(chunks, list) else 0,
            top_score=_safe_float(top_score),
            empty_result=(len(chunks) if isinstance(chunks, list) else 0) == 0,
        ).model_dump()

    if node_type == NodeType.API:
        endpoint_pattern = None
        if raw_run.get("name"):
            endpoint_pattern = _safe_string(raw_run.get("name"))
        http_method = _safe_string(inputs_preview.get("method")) or None
        status_code = None
        try:
            status_code = int(outputs_preview.get("status_code"))
        except (TypeError, ValueError):
            status_code = None
        return APINodeMetadata(
            endpoint_pattern=_safe_string(endpoint_pattern) or None,
            http_method=http_method,
            status_code=status_code,
        ).model_dump()

    if node_type == NodeType.AGENT:
        return AgentNodeMetadata(
            sub_run_count=child_count(raw_run),
            framework="langgraph" if any("graph" in _safe_string(tag).lower() for tag in raw_run.get("tags", [])) else None,
        ).model_dump()

    if node_type == NodeType.MEMORY:
        operation = "unknown"
        name = raw_run.get("name", "")
        if name_contains_any(name, ["read", "recall"]):
            operation = "read"
        elif name_contains_any(name, ["write", "store", "remember"]):
            operation = "write"
        return MemoryNodeMetadata(operation=operation).model_dump()

    return {}


def _apply_rule(raw_run: dict[str, Any]) -> tuple[NodeType, float]:
    for rule in RULE_BASED_NODE_CLASSIFICATION:
        try:
            if rule.condition(raw_run):
                return rule.node_type, rule.confidence
        except Exception:
            continue
    return NodeType.UNKNOWN, 0.30


def classify_node(raw_run: dict[str, Any]) -> tuple[ClassifiedNode, bool]:
    node_type, confidence = _apply_rule(raw_run)
    inputs_preview = raw_run.get("inputs_preview") or {}
    outputs_preview = raw_run.get("outputs_preview") or {}

    token_usage = None
    if raw_run.get("run_type") == "llm":
        usage = extract_token_usage(raw_run)
        if usage:
            token_usage = TokenUsage(**usage)

    start_time = raw_run.get("start_time")
    end_time = raw_run.get("end_time")
    if isinstance(start_time, str):
        start_time = _parse_datetime(start_time)
    if isinstance(end_time, str):
        end_time = _parse_datetime(end_time)

    latency_ms = None
    if raw_run.get("latency_seconds") is not None:
        try:
            latency_ms = int(round(float(raw_run["latency_seconds"]) * 1000))
        except (TypeError, ValueError):
            latency_ms = None

    node = ClassifiedNode(
        run_id=_safe_string(raw_run.get("id")) or "",
        trace_id=_safe_string(raw_run.get("trace_id")) or "",
        parent_run_id=_safe_string(raw_run.get("parent_run_id")) if raw_run.get("parent_run_id") else None,
        thread_id=_safe_string(raw_run.get("thread_id")) or "",
        node_type=node_type,
        name=_safe_string(raw_run.get("name")) or "",
        classification_method="rule_based",
        confidence=confidence,
        start_time=start_time if isinstance(start_time, datetime) else datetime.fromisoformat("1970-01-01T00:00:00"),
        end_time=end_time if isinstance(end_time, datetime) else datetime.fromisoformat("1970-01-01T00:00:00"),
        latency_ms=latency_ms,
        execution_order=get_execution_order(raw_run),
        status=_safe_string(raw_run.get("status")) or "unknown",
        error_message=_get_error_message(raw_run),
        retry_count=0,
        token_usage=token_usage,
        input_summary=_get_summary(raw_run, "inputs_preview"),
        output_summary=_get_summary(raw_run, "outputs_preview"),
        tags=raw_run.get("tags") or [],
        node_metadata=_build_node_metadata(raw_run, node_type),
    )

    needs_disambiguation = confidence < settings.node_classification_confidence_threshold
    return node, needs_disambiguation


async def classify_nodes(raw_runs: list[dict[str, Any]]) -> list[ClassifiedNode]:
    classified_nodes: list[ClassifiedNode] = []
    ambiguous_runs: list[dict[str, Any]] = []
    node_by_id: dict[str, ClassifiedNode] = {}

    for raw_run in raw_runs:
        node, needs_disambiguation = classify_node(raw_run)
        classified_nodes.append(node)
        node_by_id[node.run_id] = node
        if needs_disambiguation:
            ambiguous_runs.append(raw_run)

    if ambiguous_runs:
        disambiguated = await disambiguate_nodes(ambiguous_runs)
        for raw_run in ambiguous_runs:
            run_id = _safe_string(raw_run.get("id"))
            if run_id not in disambiguated:
                continue
            node_type = disambiguated[run_id]
            node = node_by_id.get(run_id)
            if node is None:
                continue
            if node.node_type != node_type:
                node.node_type = node_type
                node.classification_method = "llm_assisted"
                node.confidence = max(
                    node.confidence,
                    settings.node_classification_confidence_threshold,
                )
                node.node_metadata = _build_node_metadata(raw_run, node_type)

    for node in classified_nodes:
        logger.info(
            "run_id=%s type=%s method=%s confidence=%.2f",
            node.run_id,
            node.node_type.value,
            node.classification_method,
            node.confidence,
        )

    return sorted(
        classified_nodes,
        key=lambda node: (
            node.execution_order,
            node.start_time or datetime.min,
        ),
    )
