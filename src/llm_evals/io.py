"""
File I/O utilities for loading tasks and saving outputs.

Handles JSON Lines format for tasks and evaluation results.
"""

import json
from pathlib import Path
from typing import Iterator

from llm_evals.schema import Task, EvalOutput, GradedOutput, RunSummary


def load_tasks(path: str | Path) -> list[Task]:
    """
    Load tasks from a JSON Lines file.
    
    Args:
        path: Path to tasks.jsonl file
        
    Returns:
        List of validated Task objects
        
    Raises:
        FileNotFoundError: If file doesn't exist
        ValidationError: If any task fails schema validation
    """
    path = Path(path)
    tasks = []
    
    with open(path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                task = Task.model_validate(data)
                tasks.append(task)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON on line {line_num}: {e}")
            except Exception as e:
                raise ValueError(f"Validation error on line {line_num}: {e}")
    
    return tasks


def save_jsonl(items: list, path: str | Path) -> None:
    """
    Save a list of Pydantic models to a JSON Lines file.
    
    Args:
        items: List of Pydantic model instances
        path: Output file path
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(path, "w", encoding="utf-8") as f:
        for item in items:
            if hasattr(item, "model_dump"):
                data = item.model_dump()
            else:
                data = item
            f.write(json.dumps(data) + "\n")


def load_eval_outputs(path: str | Path) -> list[EvalOutput]:
    """
    Load raw evaluation outputs from a JSON Lines file.
    
    Args:
        path: Path to raw outputs file
        
    Returns:
        List of EvalOutput objects
    """
    path = Path(path)
    outputs = []
    
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            outputs.append(EvalOutput.model_validate(data))
    
    return outputs


def load_graded_outputs(path: str | Path) -> list[GradedOutput]:
    """
    Load graded outputs from a JSON Lines file.
    
    Args:
        path: Path to graded outputs file
        
    Returns:
        List of GradedOutput objects
    """
    path = Path(path)
    outputs = []
    
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            outputs.append(GradedOutput.model_validate(data))
    
    return outputs


def save_summary(summary: RunSummary, path: str | Path) -> None:
    """
    Save a run summary to a JSON file.
    
    Args:
        summary: RunSummary object
        path: Output file path
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary.model_dump(), f, indent=2)


def load_summary(path: str | Path) -> RunSummary:
    """
    Load a run summary from a JSON file.
    
    Args:
        path: Path to summary JSON file
        
    Returns:
        RunSummary object
    """
    path = Path(path)
    
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    return RunSummary.model_validate(data)

