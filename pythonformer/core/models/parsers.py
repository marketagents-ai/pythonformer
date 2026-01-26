"""Parsers and verifiers for answer extraction.

Protocols and implementations for handling model answers.
"""

from __future__ import annotations

from typing import (
    Any,
    Dict,
    List,
    Optional,
    Protocol,
    runtime_checkable,
)

from pythonformer.core.models.trajectory import TrajectoryResult


@runtime_checkable
class AnswerParser(Protocol):
    """Protocol for environment-specific answer parsing and normalization."""

    def extract_inline(self, response: str) -> List[str]:
        """Extract candidate answers directly from a model response."""
        ...

    def extract_from_result(self, result: TrajectoryResult) -> List[str]:
        """Extract candidate answers from a completed trajectory result."""
        ...

    def normalize(self, text: str) -> str:
        """Normalize text prior to comparison (case folding, trimming, etc.)."""
        ...


class BoxedAnswerParser(AnswerParser):
    """Default parser that operates on LaTeX-\boxed{} formatted answers."""

    def extract_inline(self, response: str) -> List[str]:
        from pythonformer.envs import parsers

        return parsers.extract_boxed_answers(response)

    def extract_from_result(self, result: TrajectoryResult) -> List[str]:
        from pythonformer.envs import parsers

        answers = parsers.extract_boxed_answers(result.final_answer)
        if not answers and result.final_answer:
            answers = [result.final_answer]
        return [answer for answer in answers if answer]

    def normalize(self, text: str) -> str:
        return text.strip().lower()


@runtime_checkable
class AnswerVerifier(Protocol):
    """Protocol for validating answers extracted from a trajectory."""

    def verify(
        self,
        *,
        expected: Optional[str],
        candidates: List[str],
        task_metadata: Optional[Dict[str, Any]] = None,
        trajectory: Optional[TrajectoryResult] = None,
    ) -> Optional[bool]:
        """Return True/False when validation is possible, otherwise None."""
        ...


class SimpleEqualityVerifier(AnswerVerifier):
    """Default verifier that performs case-insensitive string equality."""

    def __init__(self, *, case_sensitive: bool = False) -> None:
        self.case_sensitive = case_sensitive

    def _normalize(self, text: str) -> str:
        return text if self.case_sensitive else text.lower()

    def verify(
        self,
        *,
        expected: Optional[str],
        candidates: List[str],
        task_metadata: Optional[Dict[str, Any]] = None,
        trajectory: Optional[TrajectoryResult] = None,
    ) -> Optional[bool]:
        if expected is None or not candidates:
            return None
        expected_norm = self._normalize(expected.strip())
        for candidate in candidates:
            if self._normalize(candidate.strip()) == expected_norm:
                return True
        return False


__all__ = [
    "AnswerParser",
    "BoxedAnswerParser",
    "AnswerVerifier",
    "SimpleEqualityVerifier",
]
