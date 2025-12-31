"""
llm_evals: A minimal research-grade LLM evaluation harness.

This package provides tools for running evaluations, grading responses,
classifying failures, and generating analysis reports.
"""

from llm_evals.schema import Task, EvalOutput, GradedOutput, RunSummary
from llm_evals.grading import grade_response
from llm_evals.taxonomy import classify_failure
from llm_evals.metrics import compute_metrics

__version__ = "0.1.0"

__all__ = [
    "Task",
    "EvalOutput",
    "GradedOutput",
    "RunSummary",
    "grade_response",
    "classify_failure",
    "compute_metrics",
]

