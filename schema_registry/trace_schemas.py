"""Trace-level schema definitions for classifying AI workflow patterns."""

from enum import Enum
from typing import Optional
from pydantic import BaseModel

from schema_registry.node_schemas import NodeType


class TraceSchemaId(str, Enum):
    """Enumeration of canonical trace schema patterns."""

    RAG_QA = "rag_qa"  # LLM → Retriever → LLM
    SIMPLE_CHAT = "simple_chat"  # LLM only (no tools, no retriever)
    INTENT_ROUTER = "intent_router"  # Classifier → Router → branch (no LLM node, qa-style)
    LINEAR_AGENT = "linear_agent"  # LLM → Tool(s) → LLM
    ITERATIVE_AGENT = "iterative_agent"  # (LLM → Tool+)+ → LLM [loop]
    RETRIEVAL_AGENT = "retrieval_agent"  # LLM → Retriever → Tool(s) → LLM
    ROUTED_WORKFLOW = "routed_workflow"  # LLM → Router → branch
    PIPELINE_CHAIN = "pipeline_chain"  # LLM → LLM → LLM (chained)
    CLASSIFIER_PIPELINE = "classifier_pipeline"  # multi-stage classification (all chains, no LLM)
    UNKNOWN = "unknown"


class TraceSchemaDefinition(BaseModel):
    """Definition of a trace schema pattern."""

    schema_id: TraceSchemaId
    display_name: str
    description: str
    required_node_types: list[NodeType]
    forbidden_node_types: list[NodeType]
    pattern_rules: str  # human-readable description of the pattern


# ── Trace Schema Definitions ──

TRACE_SCHEMA_DEFINITIONS: dict[TraceSchemaId, TraceSchemaDefinition] = {
    TraceSchemaId.RAG_QA: TraceSchemaDefinition(
        schema_id=TraceSchemaId.RAG_QA,
        display_name="RAG Q&A",
        description="Retrieval-augmented generation pipeline: retrieve documents, then generate answer",
        required_node_types=[NodeType.LLM, NodeType.RETRIEVER],
        forbidden_node_types=[NodeType.TOOL, NodeType.ROUTER, NodeType.CLASSIFIER],
        pattern_rules="Must contain LLM and RETRIEVER. LLM before and after RETRIEVER boosts confidence.",
    ),
    TraceSchemaId.SIMPLE_CHAT: TraceSchemaDefinition(
        schema_id=TraceSchemaId.SIMPLE_CHAT,
        display_name="Simple Chat",
        description="Direct LLM conversation with optional post-processing",
        required_node_types=[NodeType.LLM],
        forbidden_node_types=[NodeType.RETRIEVER, NodeType.TOOL, NodeType.ROUTER, NodeType.CLASSIFIER],
        pattern_rules="LLM only. May have POST_PROCESSOR nodes. No tools, retrievers, routers.",
    ),
    TraceSchemaId.INTENT_ROUTER: TraceSchemaDefinition(
        schema_id=TraceSchemaId.INTENT_ROUTER,
        display_name="Intent Router",
        description="Rule-based intent classification and routing (no direct LLM generation)",
        required_node_types=[],  # flexible - just needs CLASSIFIER or ROUTER
        forbidden_node_types=[NodeType.LLM, NodeType.RETRIEVER, NodeType.TOOL],
        pattern_rules="Must contain CLASSIFIER or ROUTER. Must NOT contain LLM, RETRIEVER, or TOOL. Confidence boost: CLASSIFIER before ROUTER.",
    ),
    TraceSchemaId.LINEAR_AGENT: TraceSchemaDefinition(
        schema_id=TraceSchemaId.LINEAR_AGENT,
        display_name="Linear Agent",
        description="Single-turn LLM agent: calls tool(s) once, then generates response",
        required_node_types=[NodeType.LLM, NodeType.TOOL],
        forbidden_node_types=[NodeType.RETRIEVER, NodeType.ROUTER],
        pattern_rules="LLM + TOOL(s) in non-looping sequence. No RETRIEVER, no routing loops.",
    ),
    TraceSchemaId.ITERATIVE_AGENT: TraceSchemaDefinition(
        schema_id=TraceSchemaId.ITERATIVE_AGENT,
        display_name="Iterative Agent",
        description="Multi-turn agent: LLM and tools interact in loops (think-act-observe)",
        required_node_types=[NodeType.LLM, NodeType.TOOL],
        forbidden_node_types=[NodeType.RETRIEVER],
        pattern_rules="LLM + TOOL pattern repeats 2+ times, or AGENT node present.",
    ),
    TraceSchemaId.RETRIEVAL_AGENT: TraceSchemaDefinition(
        schema_id=TraceSchemaId.RETRIEVAL_AGENT,
        display_name="Retrieval Agent",
        description="Hybrid: agent that retrieves documents and calls tools",
        required_node_types=[NodeType.LLM, NodeType.RETRIEVER, NodeType.TOOL],
        forbidden_node_types=[],
        pattern_rules="Must have LLM, RETRIEVER, and TOOL. Combines RAG and agent patterns.",
    ),
    TraceSchemaId.ROUTED_WORKFLOW: TraceSchemaDefinition(
        schema_id=TraceSchemaId.ROUTED_WORKFLOW,
        display_name="Routed Workflow",
        description="LLM with dynamic routing based on conditions",
        required_node_types=[NodeType.LLM, NodeType.ROUTER],
        forbidden_node_types=[],
        pattern_rules="Must contain both LLM and ROUTER nodes. Distinguishes from INTENT_ROUTER (which has no LLM).",
    ),
    TraceSchemaId.PIPELINE_CHAIN: TraceSchemaDefinition(
        schema_id=TraceSchemaId.PIPELINE_CHAIN,
        display_name="Pipeline Chain",
        description="Sequential chain of LLM calls (e.g., intent → action → response)",
        required_node_types=[NodeType.LLM],
        forbidden_node_types=[NodeType.TOOL, NodeType.RETRIEVER],
        pattern_rules="2+ LLM nodes in sequence. No TOOL or RETRIEVER.",
    ),
    TraceSchemaId.CLASSIFIER_PIPELINE: TraceSchemaDefinition(
        schema_id=TraceSchemaId.CLASSIFIER_PIPELINE,
        display_name="Classifier Pipeline",
        description="Multi-stage classification pipeline (nested classifiers, no direct LLM nodes)",
        required_node_types=[NodeType.CLASSIFIER],
        forbidden_node_types=[NodeType.LLM, NodeType.RETRIEVER, NodeType.TOOL],
        pattern_rules="2+ CLASSIFIER nodes in sequence. No run_type == 'llm' nodes at trace level.",
    ),
    TraceSchemaId.UNKNOWN: TraceSchemaDefinition(
        schema_id=TraceSchemaId.UNKNOWN,
        display_name="Unknown",
        description="Pattern could not be classified with confidence",
        required_node_types=[],
        forbidden_node_types=[],
        pattern_rules="Default fallback when no other schema matches or confidence is low.",
    ),
}


# ── Trace Schema Descriptions for Analysis Prompts ──

TRACE_SCHEMA_DESCRIPTIONS: dict[TraceSchemaId, str] = {
    TraceSchemaId.INTENT_ROUTER: (
        "This is a rule-based intent classification and routing system. "
        "It has NO direct LLM generation — it classifies user intent using custom chains "
        "and routes to the appropriate handler. The 'response' is determined by routing logic, "
        "not free-form generation."
    ),
    TraceSchemaId.LINEAR_AGENT: (
        "This is a single-turn LLM agent that calls one or more tools, then generates a response. "
        "The LLM decides which tool to call; the tool fetches data; the LLM synthesizes the final answer."
    ),
    TraceSchemaId.RAG_QA: (
        "This is a retrieval-augmented generation pipeline. "
        "The system retrieves relevant documents, then generates an answer grounded in those documents."
    ),
    TraceSchemaId.SIMPLE_CHAT: (
        "This is a direct LLM conversation with no external tools or retrieval. "
        "The LLM generates a response based on its training and the conversation history."
    ),
    TraceSchemaId.ITERATIVE_AGENT: (
        "This is a multi-turn agent that iteratively calls tools and processes results. "
        "The LLM observes tool outputs and decides on next steps in a loop."
    ),
    TraceSchemaId.RETRIEVAL_AGENT: (
        "This is a hybrid system combining retrieval and tool-use. "
        "The agent retrieves documents and calls tools to synthesize a final response."
    ),
    TraceSchemaId.ROUTED_WORKFLOW: (
        "This is an LLM-driven workflow with conditional branching. "
        "The LLM's decisions determine which branches or handlers are invoked."
    ),
    TraceSchemaId.PIPELINE_CHAIN: (
        "This is a sequential chain of LLM calls, each processing output from the previous step. "
        "Stages might include intent classification, action selection, and response generation."
    ),
    TraceSchemaId.CLASSIFIER_PIPELINE: (
        "This is a multi-stage classification pipeline built entirely from chain nodes. "
        "Each classifier processes input and routes to the next stage based on detected intent or conditions."
    ),
    TraceSchemaId.UNKNOWN: (
        "The workflow pattern could not be reliably classified. "
        "Analysis will be performed with minimal assumptions."
    ),
}
