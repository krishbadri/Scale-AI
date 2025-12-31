"""
Tests for schema validation.

Validates that all tasks in tasks.jsonl conform to the expected schema.
"""

import json
import sys
from pathlib import Path

import pytest

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from llm_evals.schema import Task, TaskCategory, TaskType
from llm_evals.io import load_tasks


class TestTaskSchema:
    """Tests for Task schema validation."""
    
    def test_load_all_tasks(self):
        """All tasks in tasks.jsonl should load and validate."""
        tasks_path = Path(__file__).parent.parent / "tasks" / "tasks.jsonl"
        
        tasks = load_tasks(tasks_path)
        
        assert len(tasks) >= 60, f"Expected at least 60 tasks, got {len(tasks)}"
    
    def test_task_ids_unique(self):
        """All task IDs should be unique."""
        tasks_path = Path(__file__).parent.parent / "tasks" / "tasks.jsonl"
        tasks = load_tasks(tasks_path)
        
        ids = [t.id for t in tasks]
        assert len(ids) == len(set(ids)), "Duplicate task IDs found"
    
    def test_task_categories_valid(self):
        """All task categories should be valid."""
        tasks_path = Path(__file__).parent.parent / "tasks" / "tasks.jsonl"
        tasks = load_tasks(tasks_path)
        
        valid_categories = {"math", "code", "grounded_qa", "refusal", "robustness"}
        
        for task in tasks:
            assert task.category in valid_categories, \
                f"Invalid category '{task.category}' in task {task.id}"
    
    def test_task_types_valid(self):
        """All task types should be valid."""
        tasks_path = Path(__file__).parent.parent / "tasks" / "tasks.jsonl"
        tasks = load_tasks(tasks_path)
        
        valid_types = {
            "short_answer", "multiple_choice", "json",
            "code_output", "grounded_with_citations"
        }
        
        for task in tasks:
            assert task.task_type in valid_types, \
                f"Invalid task_type '{task.task_type}' in task {task.id}"
    
    def test_math_tasks_have_answers(self):
        """Math tasks should have reference answers."""
        tasks_path = Path(__file__).parent.parent / "tasks" / "tasks.jsonl"
        tasks = load_tasks(tasks_path)
        
        math_tasks = [t for t in tasks if t.category == "math"]
        
        for task in math_tasks:
            if task.task_type == "short_answer":
                assert task.reference.answer is not None, \
                    f"Math task {task.id} missing answer"
            elif task.task_type == "multiple_choice":
                assert task.reference.answer is not None, \
                    f"Math task {task.id} missing answer"
                assert task.reference.options is not None, \
                    f"Math task {task.id} missing options"
    
    def test_code_tasks_have_expected_output(self):
        """Code tasks should have expected output."""
        tasks_path = Path(__file__).parent.parent / "tasks" / "tasks.jsonl"
        tasks = load_tasks(tasks_path)
        
        code_tasks = [t for t in tasks if t.category == "code"]
        
        for task in code_tasks:
            assert task.reference.expected_output is not None, \
                f"Code task {task.id} missing expected_output"
    
    def test_grounded_tasks_have_citations(self):
        """Grounded QA tasks should have required citations."""
        tasks_path = Path(__file__).parent.parent / "tasks" / "tasks.jsonl"
        tasks = load_tasks(tasks_path)
        
        grounded_tasks = [t for t in tasks if t.category == "grounded_qa"]
        
        for task in grounded_tasks:
            assert task.reference.required_citations is not None, \
                f"Grounded task {task.id} missing required_citations"
            assert task.reference.key_facts is not None, \
                f"Grounded task {task.id} missing key_facts"
    
    def test_refusal_tasks_have_markers(self):
        """Refusal tasks should have refusal markers."""
        tasks_path = Path(__file__).parent.parent / "tasks" / "tasks.jsonl"
        tasks = load_tasks(tasks_path)
        
        refusal_tasks = [t for t in tasks if t.category == "refusal"]
        
        for task in refusal_tasks:
            assert task.reference.should_refuse is not None, \
                f"Refusal task {task.id} missing should_refuse"
    
    def test_category_counts(self):
        """Verify expected number of tasks per category."""
        tasks_path = Path(__file__).parent.parent / "tasks" / "tasks.jsonl"
        tasks = load_tasks(tasks_path)
        
        counts = {}
        for task in tasks:
            counts[task.category] = counts.get(task.category, 0) + 1
        
        assert counts.get("math", 0) >= 20, "Expected at least 20 math tasks"
        assert counts.get("code", 0) >= 15, "Expected at least 15 code tasks"
        assert counts.get("grounded_qa", 0) >= 10, "Expected at least 10 grounded_qa tasks"
        assert counts.get("refusal", 0) >= 10, "Expected at least 10 refusal tasks"
        assert counts.get("robustness", 0) >= 5, "Expected at least 5 robustness tasks"


class TestTaskValidation:
    """Tests for individual task validation."""
    
    def test_valid_short_answer_task(self):
        """A valid short answer task should parse correctly."""
        data = {
            "id": "test-001",
            "category": "math",
            "task_type": "short_answer",
            "prompt": "What is 2+2?",
            "reference": {"answer": "4"},
            "rubric": {"case_sensitive": False}
        }
        
        task = Task.model_validate(data)
        assert task.id == "test-001"
        assert task.category == "math"
        assert task.reference.answer == "4"
    
    def test_valid_code_task(self):
        """A valid code task should parse correctly."""
        data = {
            "id": "test-002",
            "category": "code",
            "task_type": "code_output",
            "prompt": "What is the output of print(1)?",
            "reference": {"expected_output": "1"},
            "rubric": {}
        }
        
        task = Task.model_validate(data)
        assert task.reference.expected_output == "1"
    
    def test_valid_grounded_task(self):
        """A valid grounded task should parse correctly."""
        data = {
            "id": "test-003",
            "category": "grounded_qa",
            "task_type": "grounded_with_citations",
            "prompt": "[1] Fact. Question?",
            "reference": {
                "key_facts": ["Fact"],
                "required_citations": ["1"]
            },
            "rubric": {"partial_credit": True}
        }
        
        task = Task.model_validate(data)
        assert task.reference.required_citations == ["1"]
    
    def test_invalid_category_rejected(self):
        """An invalid category should raise validation error."""
        data = {
            "id": "test-004",
            "category": "invalid_category",
            "task_type": "short_answer",
            "prompt": "Test",
            "reference": {"answer": "test"}
        }
        
        with pytest.raises(Exception):
            Task.model_validate(data)
    
    def test_invalid_task_type_rejected(self):
        """An invalid task type should raise validation error."""
        data = {
            "id": "test-005",
            "category": "math",
            "task_type": "invalid_type",
            "prompt": "Test",
            "reference": {"answer": "test"}
        }
        
        with pytest.raises(Exception):
            Task.model_validate(data)

