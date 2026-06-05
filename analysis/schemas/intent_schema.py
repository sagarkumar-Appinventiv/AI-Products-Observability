"""Schema for intent analysis results."""

from typing import Literal
from pydantic import BaseModel


class IntentResult(BaseModel):
    category: str
    description: str
    language: str
    confidence: Literal["high", "medium", "low"]
    evidence: str
    source: Literal["llm_inferred", "classifier_extracted"] = "llm_inferred"

    @classmethod
    def fallback(cls) -> "IntentResult":
        return cls(
            category="unknown",
            description="Intent could not be determined.",
            language="unknown",
            confidence="low",
            evidence="Insufficient data for reliable intent extraction.",
            source="llm_inferred",
        )
