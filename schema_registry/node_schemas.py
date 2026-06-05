"""Node-level schema definitions and helpers for classifying AI execution nodes."""

from enum import Enum
from datetime import datetime
from typing import Optional, Any
from pydantic import BaseModel, Field


class NodeType(str, Enum):
    """Enumeration of canonical node types in AI execution traces."""

    LLM = "llm"  # run_type == "llm" (e.g., AzureChatOpenAI)
    RETRIEVER = "retriever"  # run_type == "retriever"
    TOOL = "tool"  # run_type == "tool" (e.g., check_baggage_status_by_claim_number)
    API = "api"  # run_type == "tool" with HTTP/API semantics
    ROUTER = "router"  # chain with routing logic (e.g., intent_router_condition, tools_condition)
    CLASSIFIER = "classifier"  # chain that classifies/decides intent (e.g., classify_intention)
    POST_PROCESSOR = "post_processor"  # chain that formats/transforms output (e.g., postprocess)
    MEMORY = "memory"  # chain with memory read/write semantics
    AGENT = "agent"  # chain with sub-runs acting as agent orchestrator
    HUMAN_HANDOFF = "human_handoff"  # chain representing human-in-loop node (e.g., human, human_node)
    CHAIN = "chain"  # generic chain wrapper — reclassified by LLM disambiguator
    UNKNOWN = "unknown"  # unable to classify


# ── Node-Specific Metadata Models ──


class LLMNodeMetadata(BaseModel):
    """Metadata specific to LLM nodes."""

    model_name: Optional[str] = None
    model_provider: Optional[str] = None
    temperature: Optional[float] = None
    finish_reason: Optional[str] = None
    tool_calls_made: list[str] = Field(default_factory=list)


class ClassifierNodeMetadata(BaseModel):
    """Metadata specific to CLASSIFIER nodes."""

    classifier_name: str
    detected_intent: Optional[str] = None
    confidence: Optional[float] = None
    classifier_path: Optional[str] = None
    child_count: int = 0


class RouterNodeMetadata(BaseModel):
    """Metadata specific to ROUTER nodes."""

    branch_taken: Optional[str] = None
    branches_available: list[str] = Field(default_factory=list)


class ToolNodeMetadata(BaseModel):
    """Metadata specific to TOOL nodes."""

    tool_name: str
    tool_input_str: Optional[str] = None
    tool_call_id: Optional[str] = None
    output_has_update: bool = False


class PostProcessorNodeMetadata(BaseModel):
    """Metadata specific to POST_PROCESSOR nodes."""

    operation: Optional[str] = None


class HumanHandoffNodeMetadata(BaseModel):
    """Metadata specific to HUMAN_HANDOFF nodes."""

    handoff_type: str = "unknown"  # "human_in_loop" | "handoff" | "unknown"


class RetrieverNodeMetadata(BaseModel):
    """Metadata specific to RETRIEVER nodes."""

    chunks_returned: int = 0
    top_score: Optional[float] = None
    empty_result: bool = False


class APINodeMetadata(BaseModel):
    """Metadata specific to API nodes."""

    endpoint_pattern: Optional[str] = None
    http_method: Optional[str] = None
    status_code: Optional[int] = None


class AgentNodeMetadata(BaseModel):
    """Metadata specific to AGENT nodes."""

    sub_run_count: int = 0
    framework: Optional[str] = None  # e.g., "langgraph"


class MemoryNodeMetadata(BaseModel):
    """Metadata specific to MEMORY nodes."""

    operation: str = "unknown"  # "read" | "write" | "unknown"


class TokenUsage(BaseModel):
    """Token usage statistics for LLM nodes."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    completion_tokens_details: Optional[dict] = None  # Azure-specific
    prompt_tokens_details: Optional[dict] = None  # Azure-specific


class ClassifiedNode(BaseModel):
    """
    A node from an AI execution trace after classification.
    This replaces raw LangSmith runs with canonical, reusable data.
    """

    # Identity
    run_id: str
    trace_id: str
    parent_run_id: Optional[str] = None
    thread_id: str

    # Classification
    node_type: NodeType
    name: str
    classification_method: str  # "rule_based" | "llm_assisted"
    confidence: float  # 0.0 - 1.0

    # Timing
    start_time: datetime
    end_time: datetime
    latency_ms: Optional[int] = None
    execution_order: int = 999  # from graph:step:N tag, or positional fallback

    # Status
    status: str = "unknown"  # "success" | "error" | "timeout" | "unknown"
    error_message: Optional[str] = None  # truncated to 500 chars

    # Retry detection
    retry_count: int = 0

    # Token usage (populated ONLY for node_type == NodeType.LLM, else None)
    token_usage: Optional[TokenUsage] = None

    # Content summaries (truncated to 300 chars)
    input_summary: Optional[str] = None
    output_summary: Optional[str] = None

    # Tags preserved for analysis
    tags: list[str] = Field(default_factory=list)

    # Node-type-specific metadata
    node_metadata: dict = Field(default_factory=dict)


# ── Helper Functions for Extraction ──


def extract_token_usage(node: dict) -> Optional[dict]:
    """
    Extract token usage from a raw LLM node.
    Returns dict if found, None otherwise.

    Token usage is NOT at the top level of a node. It lives in:
    1. outputs_preview.llm_output.token_usage (most reliable)
    2. outputs_preview.generations[0][0].message.kwargs.usage_metadata (LangChain fallback)
    """
    outputs_preview = node.get("outputs_preview") or {}
    if not isinstance(outputs_preview, dict):
        outputs_preview = {}

    # Path 1: via llm_output (most reliable, Azure/OpenAI standard)
    llm_output = outputs_preview.get("llm_output") or {}
    if not isinstance(llm_output, dict):
        llm_output = {}
    token_usage = llm_output.get("token_usage", {})
    if token_usage:
        return {
            "prompt_tokens": token_usage.get("prompt_tokens", 0),
            "completion_tokens": token_usage.get("completion_tokens", 0),
            "total_tokens": token_usage.get("total_tokens", 0),
            "completion_tokens_details": token_usage.get("completion_tokens_details"),
            "prompt_tokens_details": token_usage.get("prompt_tokens_details"),
        }

    # Path 2: via generations[0][0].message.kwargs.usage_metadata (LangChain standard)
    try:
        usage_metadata = (
            outputs_preview.get("generations", [[[]]])[0][0]
            .get("message", {})
            .get("kwargs", {})
            .get("usage_metadata", {})
        )
        if usage_metadata:
            return {
                "prompt_tokens": usage_metadata.get("input_tokens", 0),
                "completion_tokens": usage_metadata.get("output_tokens", 0),
                "total_tokens": usage_metadata.get("total_tokens", 0),
                "completion_tokens_details": None,
                "prompt_tokens_details": None,
            }
    except (IndexError, AttributeError, TypeError):
        pass

    return None


def extract_model_name(node: dict) -> Optional[str]:
    """
    Extract model name from a raw LLM node.

    Model name can be in:
    1. outputs_preview.llm_output.model_name
    2. tags (e.g., "gpt-4.1" tag)
    """
    outputs_preview = node.get("outputs_preview") or {}
    if not isinstance(outputs_preview, dict):
        outputs_preview = {}

    # Path 1: llm_output.model_name (e.g., "gpt-4.1-2025-04-14")
    llm_output = outputs_preview.get("llm_output") or {}
    if not isinstance(llm_output, dict):
        llm_output = {}
    if llm_output.get("model_name"):
        return llm_output["model_name"]

    # Path 2: check tags for model hint (e.g., "gpt-4.1")
    tags = node.get("tags", [])
    model_tags = [
        t
        for t in tags
        if t not in ("chat", "graph", "service")
        and not t.startswith(("graph:step:", "seq:step:"))
    ]
    if model_tags:
        return model_tags[0]

    return None


def extract_user_message(node: dict) -> Optional[str]:
    """
    Extract the user's message from a node's inputs_preview.

    LangChain message format: list of message objects with 'type' field.
    Supports multiple formats:
    - Direct: {"content": "...", "type": "human", ...}
    - Serialized: {"lc": 1, "type": "constructor", "kwargs": {"content": "...", "type": "human"}}
    - Nested list: messages is list of lists (preprod LLM nodes)
    - Simple input: direct "input" or "message" field
    """
    inputs_preview = node.get("inputs_preview") or {}
    if not isinstance(inputs_preview, dict):
        inputs_preview = {}

    # Pattern 1: messages list (LangChain standard in both qa and preprod)
    messages = inputs_preview.get("messages", [])
    for msg in messages:
        # Direct format: {"content": "...", "type": "human", ...}
        if isinstance(msg, dict) and msg.get("type") == "human":
            return msg.get("content", "")
        # Serialized LangChain format
        if isinstance(msg, dict) and msg.get("kwargs", {}).get("type") == "human":
            return msg["kwargs"].get("content", "")
        # Nested list format (preprod LLM node)
        if isinstance(msg, list):
            for inner in msg:
                if isinstance(inner, dict):
                    if inner.get("type") == "human":
                        return inner.get("content", "")
                    if inner.get("kwargs", {}).get("type") == "human":
                        return inner["kwargs"].get("content", "")

    # Pattern 2: direct input/message/query field
    for key in ("input", "message", "query"):
        val = inputs_preview.get(key)
        if val and isinstance(val, str):
            return val

    return None


def extract_assistant_message(node: dict) -> Optional[str]:
    """
    Extract the assistant's response from a node's outputs_preview.

    Supports multiple formats:
    - Direct: output/response/answer field
    - LLM generations: outputs_preview.generations[0][0].message.kwargs.content
    - Messages list: messages[i].content where type == "ai"
    """
    outputs_preview = node.get("outputs_preview") or {}
    if not isinstance(outputs_preview, dict):
        outputs_preview = {}

    # Pattern 1: direct output/response/answer field
    for key in ("output", "response", "answer"):
        val = outputs_preview.get(key)
        if val and isinstance(val, str):
            return val

    # Pattern 2: LLM generations (preprod AzureChatOpenAI pattern)
    try:
        gen = outputs_preview.get("generations", [[[]]])[0][0]
        content = gen.get("message", {}).get("kwargs", {}).get("content", "")
        if content:
            return content
    except (IndexError, AttributeError, TypeError):
        pass

    # Pattern 3: messages list output
    messages = outputs_preview.get("messages", [])
    for msg in messages:
        if isinstance(msg, dict):
            if msg.get("type") == "ai":
                return msg.get("content", "")
            if msg.get("kwargs", {}).get("type") == "ai":
                return msg["kwargs"].get("content", "")

    return None


def get_execution_order(node: dict) -> int:
    """
    Extract execution order from 'graph:step:N' tag.

    Returns N as int, or 999 if not present (sort last).
    Use this to order nodes, NOT start_time alone, since parallel
    branches may overlap in time.
    """
    tags = node.get("tags", [])
    for tag in tags:
        if tag.startswith("graph:step:"):
            try:
                return int(tag.split(":")[-1])
            except ValueError:
                pass
    return 999
