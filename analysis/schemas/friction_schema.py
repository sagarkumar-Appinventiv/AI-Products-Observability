"""Schema for friction analysis results."""

from typing import Literal
from pydantic import BaseModel


class FrictionResult(BaseModel):
    friction_detected: bool
    friction_points: list[str]
    friction_types: list[str]
    severity: Literal["high", "medium", "low", "none"]

    @classmethod
    def fallback(cls) -> "FrictionResult":
        return cls(
            friction_detected=False,
            friction_points=[],
            friction_types=[],
            severity="none",
        )
