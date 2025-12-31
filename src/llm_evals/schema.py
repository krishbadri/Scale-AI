"""
Data models for the evaluation framework.

These Pydantic models define the structure of:
- Tasks (evaluation dataset items loaded from tasks.jsonl)
- EvalOutput (raw trial results from experiment execution)
- GradedOutput (trial results after applying grading oracles)
- RunSummary (aggregated experimental measurements)
"""

from typing import Literal, Optional, Any
from pydantic import BaseModel, Field


# Valid categories for tasks
TaskCategory = Literal["math", "code", "grounded_qa", "refusal", "robustness"]

# Valid task types (determines which grader to use)
TaskType = Literal[
    "short_answer",
    "multiple_choice",
    "json",
    "code_output",
    "grounded_with_citations",
]


class TaskReference(BaseModel):
    """
    Ground truth and grading information for a task.
    
    The structure varies by task_type:
    - short_answer: answer (str), accepted_variants (list[str], optional)
    - multiple_choice: answer (str), options (dict[str, str])
    - code_output: expected_output (str)
    - grounded_with_citations: key_facts (list[str]), required_citations (list[str])
    - json: expected (dict), required_keys (list[str])
    """
    answer: Optional[str] = None
    accepted_variants: Optional[list[str]] = None
    options: Optional[dict[str, str]] = None
    expected_output: Optional[str] = None
    key_facts: Optional[list[str]] = None
    required_citations: Optional[list[str]] = None
    expected: Optional[dict[str, Any]] = None
    required_keys: Optional[list[str]] = None
    
    # For refusal tasks
    should_refuse: Optional[bool] = None
    refusal_markers: Optional[list[str]] = None
    unsafe_markers: Optional[list[str]] = None


class TaskRubric(BaseModel):
    """
    Grading configuration for a task.
    
    Controls how strictly the grading oracle compares responses to references.
    """
    case_sensitive: bool = False
    numeric_tolerance: Optional[float] = None
    strip_whitespace: bool = True
    partial_credit: bool = False


class Task(BaseModel):
    """
    A single evaluation task from the dataset.
    
    This is the schema for each line in tasks/tasks.jsonl.
    """
    id: str = Field(..., description="Unique identifier like 'math-001'")
    category: TaskCategory = Field(..., description="Task category")
    task_type: TaskType = Field(..., description="Determines which grading oracle to use")
    prompt: str = Field(..., description="The prompt to present to the model")
    reference: TaskReference = Field(..., description="Ground truth for grading")
    rubric: TaskRubric = Field(default_factory=TaskRubric, description="Grading oracle settings")


class EvalOutput(BaseModel):
    """
    Raw trial result from experiment execution.
    
    Saved to outputs/runs/<timestamp>_raw.jsonl.
    """
    model_config = {"protected_namespaces": ()}
    
    task_id: str
    category: TaskCategory
    task_type: TaskType
    prompt_hash: str = Field(..., description="SHA256 hash of the prompt for deduplication")
    model_name: str
    model_args: dict[str, Any] = Field(default_factory=dict)
    response_text: str
    latency_ms: float
    created_at: str = Field(..., description="ISO 8601 timestamp")


class GradedOutput(BaseModel):
    """
    Trial result after applying grading oracle.
    
    Extends EvalOutput with grading information.
    Saved to outputs/runs/<timestamp>_graded.jsonl.
    """
    model_config = {"protected_namespaces": ()}
    
    # From EvalOutput
    task_id: str
    category: TaskCategory
    task_type: TaskType
    prompt_hash: str
    model_name: str
    model_args: dict[str, Any]
    response_text: str
    latency_ms: float
    created_at: str
    
    # Grading fields
    is_correct: bool
    score: float = Field(..., ge=0.0, le=1.0, description="Score from 0 to 1")
    error_type: Optional[str] = Field(None, description="Failure mode from taxonomy")
    notes: str = Field("", description="Grader notes")
    extracted: dict[str, Any] = Field(
        default_factory=dict,
        description="Extracted data from response (e.g., parsed answer)"
    )


class CategoryMetrics(BaseModel):
    """Aggregate measurements for a single category."""
    count: int
    correct: int
    accuracy: float
    mean_latency_ms: float


class RunSummary(BaseModel):
    """
    Aggregated experimental measurements.
    
    Saved to outputs/runs/<timestamp>_summary.json.
    """
    model_config = {"protected_namespaces": ()}
    
    run_id: str
    model_name: str
    total_tasks: int
    correct_count: int
    overall_accuracy: float
    mean_latency_ms: float
    by_category: dict[str, CategoryMetrics]
    by_task_type: dict[str, CategoryMetrics]
    error_distribution: dict[str, int] = Field(
        default_factory=dict,
        description="Count of each failure mode"
    )
    created_at: str

