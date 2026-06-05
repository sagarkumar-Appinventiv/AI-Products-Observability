"""LLM-backed disambiguation for ambiguous node and trace classifications."""

import json
import logging
from typing import Any

from schema_registry.node_schemas import NodeType
from schema_registry.trace_schemas import TraceSchemaId
from analysis.groq_client import call_groq

logger = logging.getLogger(__name__)

BATCH_SIZE = 5


def _get_truncated_summary(node: dict[str, Any], keys: list[str]) -> str:
    for key in keys:
        val = node.get(key)
        if val is not None:
            if isinstance(val, str):
                return val[:100]
            try:
                return json.dumps(val, default=str, ensure_ascii=False)[:100]
            except Exception:
                return str(val)[:100]
    return ""


NODE_DISAMBIGUATION_PROMPT = (
    "You are classifying execution trace nodes.\n"
    "Allowed node_type values: llm, retriever, tool, api, router, classifier, "
    "post_processor, memory, agent, human_handoff, chain, unknown.\n"
    "Respond ONLY with a valid JSON object in this exact format:\n"
    "{\n"
    "  \"results\": [\n"
    "    {\"run_id\": \"string\", \"node_type\": \"string\", \"reasoning\": \"string\"}\n"
    "  ]\n"
    "}\n"
    "Keep 'reasoning' extremely short (at most 1 sentence). Do not include markdown code blocks or preamble."
)

TRACE_DISAMBIGUATION_PROMPT = (
    "You are classifying an AI workflow pattern from its execution node sequence. "
    "Given the sequence of node types and names, return ONLY JSON in this exact format: "
    "{trace_schema_id, confidence, reasoning}. "
    "trace_schema_id must be one of: rag_qa, simple_chat, intent_router, linear_agent, "
    "iterative_agent, retrieval_agent, routed_workflow, pipeline_chain, classifier_pipeline, unknown. "
    "confidence must be a float between 0.0 and 1.0. "
    "Return a single JSON object with no markdown."
)


def _safe_str(value: Any) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    return json.dumps(value, default=str)


def _parse_disambiguation_response(response: Any) -> list[dict[str, Any]]:
    if isinstance(response, dict):
        results = response.get("results")
        if isinstance(results, list):
            return [item for item in results if isinstance(item, dict)]
        if "run_id" in response and "node_type" in response:
            return [response]
        if all(
            isinstance(key, str) and isinstance(value, str)
            for key, value in response.items()
        ):
            return [{"run_id": key, "node_type": value} for key, value in response.items()]
    if isinstance(response, list):
        return [item for item in response if isinstance(item, dict)]
    return []


async def disambiguate_nodes(ambiguous_nodes: list[dict[str, Any]]) -> dict[str, NodeType]:
    """Resolve ambiguous node classifications using batched Groq calls."""
    if not ambiguous_nodes:
        return {}

    mapping: dict[str, NodeType] = {}

    for i in range(0, len(ambiguous_nodes), BATCH_SIZE):
        batch = ambiguous_nodes[i : i + BATCH_SIZE]
        node_docs = []
        for node in batch:
            node_docs.append(
                {
                    "run_id": _safe_str(node.get("id")),
                    "name": _safe_str(node.get("name")),
                    "run_type": _safe_str(node.get("run_type")),
                    "input_summary": _get_truncated_summary(node, ["inputs_preview", "inputs"]),
                    "output_summary": _get_truncated_summary(node, ["outputs_preview", "outputs"]),
                }
            )

        user_content = json.dumps(node_docs, default=str, indent=2)
        try:
            response = await call_groq(
                NODE_DISAMBIGUATION_PROMPT,
                user_content,
                temperature=0.0,
                max_tokens=1000,
            )
            parsed = _parse_disambiguation_response(response)
            for item in parsed:
                run_id = _safe_str(item.get("run_id"))
                node_type = _safe_str(item.get("node_type")).lower()
                try:
                    mapping[run_id] = NodeType(node_type)
                except ValueError:
                    mapping[run_id] = NodeType.UNKNOWN
        except Exception as exc:  # pylint: disable=broad-except
            logger.exception("Node disambiguation failed for batch: %s", exc)

    return mapping


async def disambiguate_trace(
    node_sequence: list[str], node_names: list[str]
) -> tuple[TraceSchemaId, float]:
    """Resolve low-confidence trace schema classifications with Groq."""
    user_content = json.dumps(
        {
            "node_sequence": node_sequence,
            "node_names": node_names,
        },
        default=str,
        indent=2,
    )
    try:
        response = await call_groq(
            TRACE_DISAMBIGUATION_PROMPT,
            user_content,
            temperature=0.0,
            max_tokens=300,
        )
        if isinstance(response, dict):
            schema_id = _safe_str(response.get("trace_schema_id")).lower()
            confidence = float(response.get("confidence", 0.0) or 0.0)
            try:
                return TraceSchemaId(schema_id), max(0.0, min(1.0, confidence))
            except ValueError:
                return TraceSchemaId.UNKNOWN, 0.0
    except Exception as exc:  # pylint: disable=broad-except
        logger.exception("Trace disambiguation failed: %s", exc)
    return TraceSchemaId.UNKNOWN, 0.0
