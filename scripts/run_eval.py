#!/usr/bin/env python3
"""
Execute evaluation experiment on a model variant.

Runs the task dataset through a model and saves trial results
for downstream grading and analysis.

Usage:
    python scripts/run_eval.py --model mock
    python scripts/run_eval.py --model openai --limit 10
    python scripts/run_eval.py --model anthropic --temperature 0.5
"""

import argparse
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from llm_evals.io import load_tasks, save_jsonl
from llm_evals.runner import run_eval
from llm_evals.models import get_model
from llm_evals.util import timestamp_for_filename


def main():
    parser = argparse.ArgumentParser(
        description="Execute evaluation experiment on a model variant"
    )
    parser.add_argument(
        "--model",
        choices=["mock", "openai", "anthropic"],
        default="mock",
        help="Model to use for evaluation (default: mock)"
    )
    parser.add_argument(
        "--tasks",
        default="tasks/tasks.jsonl",
        help="Path to tasks file (default: tasks/tasks.jsonl)"
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output file path (default: outputs/runs/<timestamp>_raw.jsonl)"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of tasks to run"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (default: 0.0)"
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=1024,
        help="Maximum tokens to generate (default: 1024)"
    )
    
    args = parser.parse_args()
    
    # Load dataset
    tasks_path = Path(args.tasks)
    if not tasks_path.exists():
        print(f"Error: Dataset file not found: {tasks_path}")
        sys.exit(1)
    
    print(f"Loading evaluation dataset from {tasks_path}...")
    tasks = load_tasks(tasks_path)
    print(f"Loaded {len(tasks)} tasks")
    
    # Initialize model variant
    print(f"Initializing {args.model} model variant...")
    try:
        client = get_model(args.model)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)
    
    print(f"Model variant: {client.name()}")
    
    # Determine output path
    if args.output:
        output_path = Path(args.output)
    else:
        timestamp = timestamp_for_filename()
        output_path = Path("outputs/runs") / f"{timestamp}_raw.jsonl"
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Execute experiment
    task_count = args.limit if args.limit else len(tasks)
    print(f"Executing {task_count} evaluation trials...")
    
    outputs = run_eval(
        tasks,
        client,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        limit=args.limit,
        show_progress=True
    )
    
    # Save trial results
    save_jsonl(outputs, output_path)
    print(f"\nSaved {len(outputs)} trial results to {output_path}")
    
    # Print summary
    print("\n" + "=" * 50)
    print("Experiment complete.")
    print(f"Results file: {output_path}")
    print(f"Next step: python scripts/grade.py {output_path}")


if __name__ == "__main__":
    main()

