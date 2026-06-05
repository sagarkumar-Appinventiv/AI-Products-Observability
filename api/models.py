"""Pydantic response models for API endpoints."""

from datetime import datetime
from typing import Any, Optional
from pydantic import BaseModel


class DebugRefsModel(BaseModel):
    source_run_ids: list[str]
    source_run_url_base: Optional[str]


class ToolCallModel(BaseModel):
    tool_name: str
    run_id: str
    status: str
    latency_ms: Optional[int]


class TurnModel(BaseModel):
    turn_index: int
    role: str
    content: str
    timestamp: Optional[datetime]
    run_id: str


class TraceModel(BaseModel):
    thread_id: str
    source: str
    project_name: Optional[str]
    session_id: Optional[str]
    started_at: Optional[datetime]
    ended_at: Optional[datetime]
    total_duration_ms: Optional[int]
    trace_schema_id: str
    trace_classification_method: str
    trace_classification_confidence: float
    classified_nodes: list[dict[str, Any]]
    turns: list[TurnModel]
    user_goal: str
    final_response: Optional[str]
    detected_intents: list[dict[str, Any]]
    tool_calls: list[ToolCallModel]
    reconstruction_method: str
    run_count: int
    debug_refs: DebugRefsModel
    ingested_at: datetime
    status: str


class IntentResultModel(BaseModel):
    category: str
    description: str
    language: str
    confidence: str
    evidence: str
    source: str


class OutcomeResultModel(BaseModel):
    result: str
    explanation: str
    confidence: str
    evidence: str


class FailureResultModel(BaseModel):
    detected: bool
    category: str
    explanation: str
    severity: str
    confidence: str
    evidence: str


class FrictionResultModel(BaseModel):
    friction_detected: bool
    friction_points: list[str]
    friction_types: list[str]
    severity: str


class RootCauseResultModel(BaseModel):
    root_cause_component: str
    root_cause_type: str
    explanation: str
    evidence: str
    confidence: str


class AnalysisResultModel(BaseModel):
    analysis_id: str
    thread_id: str
    trace_schema_id: str
    analyzed_at: datetime
    intent: IntentResultModel
    outcome: OutcomeResultModel
    failure: FailureResultModel
    retrieval_quality: Optional[dict[str, Any]] = None
    tool_health: Optional[dict[str, Any]] = None
    friction: Optional[FrictionResultModel] = None
    root_cause: Optional[RootCauseResultModel] = None
    summary: str


class OperationalMetricsModel(BaseModel):
    thread_id: str
    trace_schema_id: Optional[str]
    started_at: Optional[datetime]
    total_duration_ms: Optional[int]
    latency_by_node_type: dict[str, int]
    slowest_node: Optional[str]
    slowest_node_type: Optional[str]
    total_prompt_tokens: Optional[int]
    total_completion_tokens: Optional[int]
    total_tokens: Optional[int]
    model_names_used: list[str]
    tool_call_count: int
    tool_error_count: int
    tool_timeout_count: int
    tool_names_called: list[str]
    api_call_count: int
    api_error_count: int
    retrieval_count: Optional[int] = None
    empty_retrieval: Optional[bool] = None
    classifier_node_count: Optional[int] = None
    detected_intents: list[Any]
    turn_count: int
    abandonment_signal: bool
    pipeline_timings: dict[str, Optional[int]]


class ReportModel(BaseModel):
    report_type: str
    generated_at: str
    title: str
    summary: str
    details: dict[str, Any]


class ReportsResponseModel(BaseModel):
    engineering_report: ReportModel
    product_report: ReportModel


class MetricsSummaryModel(BaseModel):
    operational: dict[str, Any]
