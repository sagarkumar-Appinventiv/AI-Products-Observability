"""Schema for root cause analysis results."""

from typing import Literal
from pydantic import BaseModel


class RootCauseResult(BaseModel):
    root_cause_component: str
    root_cause_type: Literal[
        "tool_error",
        "api_error",
        "retrieval_missing",
        "retrieval_irrelevant",
        "classification_error",
        "routing_error",
        "orchestration_failure",
        "language_issue",
        "unknown",
        "none",
    ]
    explanation: str
    evidence: str
    confidence: Literal["high", "medium", "low"]

    @classmethod
    def fallback(cls) -> "RootCauseResult":
        return cls(
            root_cause_component="unknown",
            root_cause_type="unknown",
            explanation="Unable to determine the root cause from the available trace data.",
            evidence="Insufficient evidence for root cause analysis.",
            confidence="low",
        )
