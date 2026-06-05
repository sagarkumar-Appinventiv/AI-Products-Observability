"""Schema for outcome analysis results."""

from typing import Literal
from pydantic import BaseModel


class OutcomeResult(BaseModel):
    result: Literal["success", "partial_success", "failed", "abandoned", "unknown"]
    explanation: str
    confidence: Literal["high", "medium", "low"]
    evidence: str

    @classmethod
    def fallback(cls) -> "OutcomeResult":
        return cls(
            result="unknown",
            explanation="Unable to determine outcome from available trace data.",
            confidence="low",
            evidence="Insufficient information for outcome analysis.",
        )
