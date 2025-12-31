#!/usr/bin/env python3
"""
Analyze experimental measurements from an evaluation run.

Computes aggregate statistics, displays accuracy by category and task type,
and summarizes failure mode distribution.

Usage:
    python scripts/analyze.py outputs/runs/<timestamp>_graded.jsonl
    python scripts/analyze.py outputs/runs/<timestamp>_graded.jsonl --csv
"""

import argparse
import csv
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from llm_evals.io import load_graded_outputs
from llm_evals.metrics import compute_metrics
from llm_evals.taxonomy import summarize_failures, get_taxonomy_description

try:
    from rich.console import Console
    from rich.table import Table
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False


def print_ascii_table(headers: list[str], rows: list[list[str]], title: str = ""):
    """Print a simple ASCII table for displaying measurements."""
    if title:
        print(f"\n{title}")
        print("=" * 60)
    
    # Calculate column widths
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(str(cell)))
    
    # Print header
    header_row = " | ".join(
        str(h).ljust(widths[i]) for i, h in enumerate(headers)
    )
    print(header_row)
    print("-" * len(header_row))
    
    # Print rows
    for row in rows:
        print(" | ".join(
            str(cell).ljust(widths[i]) for i, cell in enumerate(row)
        ))


def print_rich_table(headers: list[str], rows: list[list[str]], title: str = ""):
    """Print a table using rich library for formatted output."""
    console = Console()
    table = Table(title=title)
    
    for header in headers:
        table.add_column(header)
    
    for row in rows:
        table.add_row(*[str(cell) for cell in row])
    
    console.print(table)


def print_table(headers: list[str], rows: list[list[str]], title: str = ""):
    """Print a measurement table using rich if available, otherwise ASCII."""
    if RICH_AVAILABLE:
        print_rich_table(headers, rows, title)
    else:
        print_ascii_table(headers, rows, title)


def main():
    parser = argparse.ArgumentParser(
        description="Analyze experimental measurements from evaluation trials"
    )
    parser.add_argument(
        "input_file",
        help="Path to graded results file (e.g., outputs/runs/<timestamp>_graded.jsonl)"
    )
    parser.add_argument(
        "--csv",
        action="store_true",
        help="Also export measurements as CSV for further analysis"
    )
    
    args = parser.parse_args()
    
    input_path = Path(args.input_file)
    if not input_path.exists():
        print(f"Error: Results file not found: {input_path}")
        sys.exit(1)
    
    # Load trial results
    print(f"Loading experimental results from {input_path}...")
    graded_outputs = load_graded_outputs(input_path)
    print(f"Loaded {len(graded_outputs)} trial measurements")
    
    if not graded_outputs:
        print("No measurements to analyze.")
        sys.exit(0)
    
    # Compute aggregate measurements
    run_id = input_path.stem.replace("_graded", "")
    model_name = graded_outputs[0].model_name
    
    summary = compute_metrics(graded_outputs, run_id, model_name)
    
    # Print overall measurements
    print("\n" + "=" * 60)
    print(f"EXPERIMENTAL RESULTS: {model_name}")
    print("=" * 60)
    print(f"Total Trials: {summary.total_tasks}")
    print(f"Correct: {summary.correct_count}")
    print(f"Accuracy: {summary.overall_accuracy:.1%}")
    print(f"Mean Latency: {summary.mean_latency_ms:.1f} ms")
    
    # Category breakdown table
    category_rows = []
    for category in sorted(summary.by_category.keys()):
        m = summary.by_category[category]
        category_rows.append([
            category,
            f"{m.accuracy:.1%}",
            str(m.count),
            f"{m.mean_latency_ms:.1f} ms"
        ])
    
    print_table(
        ["Category", "Accuracy", "n", "Latency"],
        category_rows,
        "Measurements by Category"
    )
    
    # Task type breakdown table
    type_rows = []
    for task_type in sorted(summary.by_task_type.keys()):
        m = summary.by_task_type[task_type]
        type_rows.append([
            task_type,
            f"{m.accuracy:.1%}",
            str(m.count)
        ])
    
    print_table(
        ["Task Type", "Accuracy", "n"],
        type_rows,
        "Measurements by Task Type"
    )
    
    # Failure mode distribution table
    failure_counts = summarize_failures(graded_outputs)
    if failure_counts:
        error_rows = []
        for error_type, count in sorted(failure_counts.items(), key=lambda x: -x[1]):
            desc = get_taxonomy_description(error_type)
            if len(desc) > 40:
                desc = desc[:37] + "..."
            error_rows.append([error_type, str(count), desc])
        
        print_table(
            ["Failure Mode", "Count", "Description"],
            error_rows,
            "Failure Mode Distribution"
        )
    
    # Sample failures for qualitative analysis
    failures = [g for g in graded_outputs if not g.is_correct]
    if failures:
        print("\n" + "-" * 60)
        print("SAMPLE FAILURES (first 3 trials)")
        print("-" * 60)
        
        for failure in failures[:3]:
            print(f"\nTrial: {failure.task_id} ({failure.category})")
            print(f"Failure Mode: {failure.error_type}")
            print(f"Grader Notes: {failure.notes}")
            response_excerpt = failure.response_text[:100]
            if len(failure.response_text) > 100:
                response_excerpt += "..."
            print(f"Response: {response_excerpt}")
    
    # Export measurements to CSV if requested
    if args.csv:
        csv_path = input_path.with_name(
            input_path.name.replace("_graded.jsonl", "_measurements.csv")
        )
        
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            
            # Write summary section
            writer.writerow(["Experiment Summary"])
            writer.writerow(["Model Variant", model_name])
            writer.writerow(["Total Trials", summary.total_tasks])
            writer.writerow(["Correct", summary.correct_count])
            writer.writerow(["Accuracy", f"{summary.overall_accuracy:.1%}"])
            writer.writerow(["Mean Latency (ms)", f"{summary.mean_latency_ms:.1f}"])
            writer.writerow([])
            
            # Write category breakdown
            writer.writerow(["Category", "Accuracy", "n", "Latency (ms)"])
            for category in sorted(summary.by_category.keys()):
                m = summary.by_category[category]
                writer.writerow([
                    category,
                    f"{m.accuracy:.1%}",
                    m.count,
                    f"{m.mean_latency_ms:.1f}"
                ])
            writer.writerow([])
            
            # Write failure mode distribution
            writer.writerow(["Failure Mode", "Count"])
            for error_type, count in sorted(failure_counts.items(), key=lambda x: -x[1]):
                writer.writerow([error_type, count])
        
        print(f"\nExported measurements to {csv_path}")
    
    print("\n" + "=" * 60)
    print("Analysis complete.")
    
    # Suggest next step
    summary_path = input_path.with_name(
        input_path.name.replace("_graded.jsonl", "_summary.json")
    )
    print(f"Next step: python scripts/make_report.py {summary_path} {input_path}")


if __name__ == "__main__":
    main()
