#!/usr/bin/env python3
"""
Apply grading oracles to trial results.

Grades each trial using deterministic oracles and classifies
failures according to the error taxonomy.

Usage:
    python scripts/grade.py outputs/runs/<timestamp>_raw.jsonl
"""

import argparse
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from llm_evals.io import load_tasks, load_eval_outputs, save_jsonl, save_summary
from llm_evals.schema import GradedOutput, Task
from llm_evals.grading import grade_response
from llm_evals.taxonomy import classify_failure
from llm_evals.metrics import compute_metrics

from tqdm import tqdm


def main():
    parser = argparse.ArgumentParser(
        description="Apply grading oracles to experimental trial results"
    )
    parser.add_argument(
        "input_file",
        help="Path to raw outputs file (e.g., outputs/runs/<timestamp>_raw.jsonl)"
    )
    parser.add_argument(
        "--tasks",
        default="tasks/tasks.jsonl",
        help="Path to tasks file (default: tasks/tasks.jsonl)"
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output file path (default: replaces _raw.jsonl with _graded.jsonl)"
    )
    
    args = parser.parse_args()
    
    input_path = Path(args.input_file)
    if not input_path.exists():
        print(f"Error: Input file not found: {input_path}")
        sys.exit(1)
    
    # Load dataset for grading reference
    tasks_path = Path(args.tasks)
    if not tasks_path.exists():
        print(f"Error: Dataset file not found: {tasks_path}")
        sys.exit(1)
    
    print(f"Loading evaluation dataset from {tasks_path}...")
    tasks = load_tasks(tasks_path)
    tasks_by_id: dict[str, Task] = {t.id: t for t in tasks}
    print(f"Loaded {len(tasks)} tasks")
    
    # Load trial results
    print(f"Loading trial results from {input_path}...")
    outputs = load_eval_outputs(input_path)
    print(f"Loaded {len(outputs)} trial results")
    
    # Apply grading oracles
    print("Applying grading oracles...")
    graded_outputs: list[GradedOutput] = []
    
    for output in tqdm(outputs, desc="Grading"):
        task = tasks_by_id.get(output.task_id)
        if task is None:
            # Task not found - create a failed graded output
            graded = GradedOutput(
                task_id=output.task_id,
                category=output.category,
                task_type=output.task_type,
                prompt_hash=output.prompt_hash,
                model_name=output.model_name,
                model_args=output.model_args,
                response_text=output.response_text,
                latency_ms=output.latency_ms,
                created_at=output.created_at,
                is_correct=False,
                score=0.0,
                error_type="other",
                notes=f"Task {output.task_id} not found in tasks file",
                extracted={}
            )
        else:
            # Grade the response
            result = grade_response(task, output.response_text)
            
            # Classify failure if not correct
            error_type = result.error_type
            if not result.is_correct and error_type is None:
                # Will be classified later
                error_type = "wrong_answer"
            
            graded = GradedOutput(
                task_id=output.task_id,
                category=output.category,
                task_type=output.task_type,
                prompt_hash=output.prompt_hash,
                model_name=output.model_name,
                model_args=output.model_args,
                response_text=output.response_text,
                latency_ms=output.latency_ms,
                created_at=output.created_at,
                is_correct=result.is_correct,
                score=result.score,
                error_type=error_type,
                notes=result.notes,
                extracted=result.extracted
            )
        
        graded_outputs.append(graded)
    
    # Re-classify failures using taxonomy
    for graded in graded_outputs:
        if not graded.is_correct:
            graded.error_type = classify_failure(graded)
    
    # Determine output paths
    if args.output:
        graded_path = Path(args.output)
    else:
        graded_path = input_path.with_name(
            input_path.name.replace("_raw.jsonl", "_graded.jsonl")
        )
    
    summary_path = graded_path.with_name(
        graded_path.name.replace("_graded.jsonl", "_summary.json")
    )
    
    # Compute metrics
    run_id = graded_path.stem.replace("_graded", "")
    model_name = graded_outputs[0].model_name if graded_outputs else "unknown"
    
    summary = compute_metrics(graded_outputs, run_id, model_name)
    
    # Save outputs
    save_jsonl(graded_outputs, graded_path)
    save_summary(summary, summary_path)
    
    print(f"\nSaved graded results to {graded_path}")
    print(f"Saved experiment summary to {summary_path}")
    
    # Print measurement summary
    print("\n" + "=" * 50)
    print(f"Accuracy: {summary.overall_accuracy:.1%}")
    print(f"Correct: {summary.correct_count}/{summary.total_tasks} trials")
    print(f"Mean Latency: {summary.mean_latency_ms:.1f} ms")
    print("=" * 50)
    
    print(f"\nNext step: python scripts/analyze.py {graded_path}")


if __name__ == "__main__":
    main()

