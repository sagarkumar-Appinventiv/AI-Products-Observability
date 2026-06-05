"""Schema for failure analysis results."""

from typing import Literal
from pydantic import BaseModel


class FailureResult(BaseModel):
    detected: bool
    category: Literal[
        "retrieval_missing",
        "retrieval_irrelevant",
        "tool_error",
        "tool_timeout",
        "api_error",
        "api_timeout",
        "classification_error",
        "routing_error",
        "hallucination",
        "incomplete_response",
        "poor_reasoning",
        "orchestration_failure",
        "language_issue",
        "ambiguous_query",
        "user_abandoned",
        "no_failure_detected",
    ]
    explanation: str
    severity: Literal["high", "medium", "low", "none"]
    confidence: Literal["high", "medium", "low"]
    evidence: str

    @classmethod
    def fallback(cls) -> "FailureResult":
        return cls(
            detected=False,
            category="no_failure_detected",
            explanation="No failure was identified in the available trace data.",
            severity="none",
            confidence="low",
            evidence="No failure signal extracted.",
        )
