"""Trace-level classification for AI workflow patterns."""

import logging
from schema_registry.node_schemas import ClassifiedNode, NodeType
from schema_registry.trace_schemas import (
    TRACE_SCHEMA_DEFINITIONS,
    TraceSchemaDefinition,
    TraceSchemaId,
)
from ingestion.classifier.llm_disambiguator import disambiguate_trace
from config import settings

logger = logging.getLogger(__name__)


def _node_type_sequence(classified_nodes: list[ClassifiedNode]) -> list[NodeType]:
    return [node.node_type for node in classified_nodes]


def _node_name_sequence(classified_nodes: list[ClassifiedNode]) -> list[str]:
    return [node.name for node in classified_nodes]


def _has_sequence_before(node_types: list[NodeType], first: NodeType, second: NodeType) -> bool:
    try:
        return node_types.index(first) < node_types.index(second)
    except ValueError:
        return False


def _count_sequence_pairs(node_types: list[NodeType], first: NodeType, second: NodeType) -> int:
    count = 0
    for idx, current in enumerate(node_types[:-1]):
        if current == first and node_types[idx + 1] == second:
            count += 1
    return count


def _score_schema(
    node_types: list[NodeType],
    schema: TraceSchemaDefinition,
    classified_nodes: list[ClassifiedNode],
) -> float:
    score = 0.0
    node_type_set = set(node_types)
    required = set(schema.required_node_types)
    forbidden = set(schema.forbidden_node_types)

    if required and required.issubset(node_type_set):
        score += 0.4

    forbidden_matches = forbidden.intersection(node_type_set)
    if forbidden_matches:
        score -= 0.5

    if schema.schema_id == TraceSchemaId.INTENT_ROUTER:
        if NodeType.CLASSIFIER in node_type_set and NodeType.ROUTER in node_type_set:
            if _has_sequence_before(node_types, NodeType.CLASSIFIER, NodeType.ROUTER):
                score += 0.2
        if any(node.node_type in {NodeType.POST_PROCESSOR, NodeType.HUMAN_HANDOFF} for node in classified_nodes):
            score += 0.2
        if not node_type_set.intersection({NodeType.LLM, NodeType.RETRIEVER, NodeType.TOOL}):
            score += 0.2

    elif schema.schema_id == TraceSchemaId.CLASSIFIER_PIPELINE:
        classifier_count = node_types.count(NodeType.CLASSIFIER)
        if classifier_count >= 2:
            score += 0.2
        if not node_type_set.intersection({NodeType.LLM, NodeType.RETRIEVER, NodeType.TOOL}):
            score += 0.2

    elif schema.schema_id == TraceSchemaId.RAG_QA:
        if NodeType.LLM in node_type_set and NodeType.RETRIEVER in node_type_set:
            if _has_sequence_before(node_types, NodeType.LLM, NodeType.RETRIEVER) and \
               _has_sequence_before(node_types, NodeType.RETRIEVER, NodeType.LLM):
                score += 0.2
        if not node_type_set.intersection({NodeType.TOOL, NodeType.ROUTER, NodeType.CLASSIFIER}):
            score += 0.2

    elif schema.schema_id == TraceSchemaId.SIMPLE_CHAT:
        if node_type_set.issubset({NodeType.LLM, NodeType.POST_PROCESSOR}):
            score += 0.2

    elif schema.schema_id == TraceSchemaId.LINEAR_AGENT:
        if NodeType.LLM in node_type_set and NodeType.TOOL in node_type_set:
            if not node_type_set.intersection({NodeType.RETRIEVER, NodeType.ROUTER}):
                score += 0.2

    elif schema.schema_id == TraceSchemaId.ITERATIVE_AGENT:
        if NodeType.AGENT in node_type_set or \
           _count_sequence_pairs(node_types, NodeType.LLM, NodeType.TOOL) >= 2:
            score += 0.2

    elif schema.schema_id == TraceSchemaId.RETRIEVAL_AGENT:
        if (NodeType.LLM in node_type_set and
                NodeType.RETRIEVER in node_type_set and
                NodeType.TOOL in node_type_set):
            score += 0.2

    elif schema.schema_id == TraceSchemaId.ROUTED_WORKFLOW:
        if NodeType.LLM in node_type_set and NodeType.ROUTER in node_type_set:
            score += 0.2

    elif schema.schema_id == TraceSchemaId.PIPELINE_CHAIN:
        if node_types.count(NodeType.LLM) >= 2:
            score += 0.2

    if not forbidden_matches and schema.schema_id != TraceSchemaId.UNKNOWN:
        score += 0.2

    return max(0.0, min(1.0, score))


# FIX: async def — disambiguate_trace is async and must be awaited
async def classify_trace(
    classified_nodes: list[ClassifiedNode],
) -> tuple[TraceSchemaId, float, str]:
    """Classify a trace from its ordered classified nodes."""
    node_types = _node_type_sequence(classified_nodes)
    scores: dict[TraceSchemaId, float] = {}

    for schema_id, schema in TRACE_SCHEMA_DEFINITIONS.items():
        scores[schema_id] = _score_schema(node_types, schema, classified_nodes)

    top_schema = max(
        scores.items(),
        key=lambda item: (item[1], item[0] != TraceSchemaId.INTENT_ROUTER),
    )[0]
    top_score = scores[top_schema]

    if top_score >= settings.trace_classification_confidence_threshold:
        logger.info(
            "thread=unknown schema=%s confidence=%.2f method=pattern_match",
            top_schema.value,
            top_score,
        )
        return top_schema, top_score, "pattern_match"

    # FIX: await the async disambiguate_trace call
    node_sequence = [nt.value for nt in node_types]
    node_names = _node_name_sequence(classified_nodes)
    resolved_schema, resolved_confidence = await disambiguate_trace(node_sequence, node_names)

    logger.info(
        "thread=unknown schema=%s confidence=%.2f method=llm_resolved",
        resolved_schema.value,
        resolved_confidence,
    )
    return resolved_schema, resolved_confidence, "llm_resolved"