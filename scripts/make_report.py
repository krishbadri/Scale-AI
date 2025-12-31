#!/usr/bin/env python3
"""
Generate a research note from experimental results.

Produces a markdown document summarizing methodology, measurements,
failure analysis, and directions for follow-up experiments.

Usage:
    python scripts/make_report.py outputs/runs/<timestamp>_summary.json outputs/runs/<timestamp>_graded.jsonl
"""

import argparse
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from llm_evals.io import load_summary, load_graded_outputs
from llm_evals.report import generate_report


def main():
    parser = argparse.ArgumentParser(
        description="Generate a research note from experimental results"
    )
    parser.add_argument(
        "summary_file",
        help="Path to summary JSON file"
    )
    parser.add_argument(
        "graded_file",
        help="Path to graded outputs JSONL file"
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output file path (default: <timestamp>_report.md)"
    )
    parser.add_argument(
        "--failures",
        type=int,
        default=5,
        help="Number of failure examples to include (default: 5)"
    )
    
    args = parser.parse_args()
    
    summary_path = Path(args.summary_file)
    graded_path = Path(args.graded_file)
    
    if not summary_path.exists():
        print(f"Error: Summary file not found: {summary_path}")
        sys.exit(1)
    
    if not graded_path.exists():
        print(f"Error: Graded file not found: {graded_path}")
        sys.exit(1)
    
    # Load experiment data
    print(f"Loading experiment summary from {summary_path}...")
    summary = load_summary(summary_path)
    
    print(f"Loading graded trial results from {graded_path}...")
    graded_outputs = load_graded_outputs(graded_path)
    
    # Generate research note
    print("Generating research note...")
    report = generate_report(summary, graded_outputs, num_failures=args.failures)
    
    # Determine output path
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = summary_path.with_name(
            summary_path.name.replace("_summary.json", "_report.md")
        )
    
    # Save research note
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report)
    
    print(f"\nSaved research note to {output_path}")
    
    # Print preview
    print("\n" + "=" * 60)
    print("RESEARCH NOTE PREVIEW (first 50 lines)")
    print("=" * 60)
    
    lines = report.split("\n")
    for line in lines[:50]:
        print(line)
    
    if len(lines) > 50:
        print(f"\n... ({len(lines) - 50} more lines)")
    
    print("\n" + "=" * 60)
    print("Research note generation complete.")


if __name__ == "__main__":
    main()

