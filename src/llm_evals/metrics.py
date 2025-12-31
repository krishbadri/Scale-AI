"""
Measurement aggregation for evaluation experiments.

Computes accuracy, latency, and stratified measurements by category
and task type from individual trial results.
"""

from collections import defaultdict
from typing import Any

from llm_evals.schema import GradedOutput, RunSummary, CategoryMetrics
from llm_evals.taxonomy import summarize_failures
from llm_evals.util import now_iso


def compute_accuracy(trial_results: list[GradedOutput]) -> float:
    """
    Compute accuracy from a set of trial results.
    
    Args:
        trial_results: List of graded trial outcomes
        
    Returns:
        Accuracy as a float between 0 and 1
    """
    if not trial_results:
        return 0.0
    
    correct = sum(1 for t in trial_results if t.is_correct)
    return correct / len(trial_results)


def compute_mean_latency(trial_results: list[GradedOutput]) -> float:
    """
    Compute mean response latency in milliseconds.
    
    Args:
        trial_results: List of graded trial outcomes
        
    Returns:
        Mean latency in ms
    """
    if not trial_results:
        return 0.0
    
    total_latency = sum(t.latency_ms for t in trial_results)
    return total_latency / len(trial_results)


def compute_category_measurements(trial_results: list[GradedOutput]) -> dict[str, CategoryMetrics]:
    """
    Compute measurements stratified by task category.
    
    Partitions trials by category and computes accuracy and latency
    for each partition.
    
    Args:
        trial_results: List of graded trial outcomes
        
    Returns:
        Dict mapping category to aggregate measurements
    """
    by_category: dict[str, list[GradedOutput]] = defaultdict(list)
    
    for t in trial_results:
        by_category[t.category].append(t)
    
    result = {}
    for category, trials in by_category.items():
        correct = sum(1 for t in trials if t.is_correct)
        total_latency = sum(t.latency_ms for t in trials)
        
        result[category] = CategoryMetrics(
            count=len(trials),
            correct=correct,
            accuracy=correct / len(trials) if trials else 0.0,
            mean_latency_ms=total_latency / len(trials) if trials else 0.0
        )
    
    return result


def compute_task_type_measurements(trial_results: list[GradedOutput]) -> dict[str, CategoryMetrics]:
    """
    Compute measurements stratified by task type.
    
    Partitions trials by task_type and computes accuracy and latency
    for each partition.
    
    Args:
        trial_results: List of graded trial outcomes
        
    Returns:
        Dict mapping task_type to aggregate measurements
    """
    by_type: dict[str, list[GradedOutput]] = defaultdict(list)
    
    for t in trial_results:
        by_type[t.task_type].append(t)
    
    result = {}
    for task_type, trials in by_type.items():
        correct = sum(1 for t in trials if t.is_correct)
        total_latency = sum(t.latency_ms for t in trials)
        
        result[task_type] = CategoryMetrics(
            count=len(trials),
            correct=correct,
            accuracy=correct / len(trials) if trials else 0.0,
            mean_latency_ms=total_latency / len(trials) if trials else 0.0
        )
    
    return result


def compute_metrics(
    trial_results: list[GradedOutput],
    experiment_id: str,
    model_variant: str
) -> RunSummary:
    """
    Compute all measurements and create an experiment summary.
    
    Aggregates individual trial results into overall accuracy,
    category-level measurements, and failure mode distribution.
    
    Args:
        trial_results: List of graded trial outcomes
        experiment_id: Identifier for this experiment run
        model_variant: Name of the model variant under evaluation
        
    Returns:
        RunSummary containing all aggregate measurements
    """
    total = len(trial_results)
    correct = sum(1 for t in trial_results if t.is_correct)
    
    return RunSummary(
        run_id=experiment_id,
        model_name=model_variant,
        total_tasks=total,
        correct_count=correct,
        overall_accuracy=correct / total if total > 0 else 0.0,
        mean_latency_ms=compute_mean_latency(trial_results),
        by_category=compute_category_measurements(trial_results),
        by_task_type=compute_task_type_measurements(trial_results),
        error_distribution=summarize_failures(trial_results),
        created_at=now_iso()
    )


def format_measurement_table(summary: RunSummary) -> str:
    """
    Format an ASCII table of measurements by category.
    
    Args:
        summary: Experiment summary to format
        
    Returns:
        ASCII table string for display
    """
    lines = []
    
    # Header
    lines.append("=" * 60)
    lines.append(f"Model Variant: {summary.model_name}")
    lines.append(f"Accuracy: {summary.overall_accuracy:.1%} ({summary.correct_count}/{summary.total_tasks})")
    lines.append(f"Mean Latency: {summary.mean_latency_ms:.1f} ms")
    lines.append("=" * 60)
    lines.append("")
    
    # Category breakdown
    lines.append("Measurements by Category:")
    lines.append("-" * 50)
    lines.append(f"{'Category':<20} {'Accuracy':>10} {'n':>10} {'Latency':>10}")
    lines.append("-" * 50)
    
    for category, measurements in sorted(summary.by_category.items()):
        lines.append(
            f"{category:<20} {measurements.accuracy:>9.1%} {measurements.count:>10} {measurements.mean_latency_ms:>9.1f}ms"
        )
    
    lines.append("")
    
    # Task type breakdown
    lines.append("Measurements by Task Type:")
    lines.append("-" * 50)
    lines.append(f"{'Task Type':<20} {'Accuracy':>10} {'n':>10}")
    lines.append("-" * 50)
    
    for task_type, measurements in sorted(summary.by_task_type.items()):
        lines.append(
            f"{task_type:<20} {measurements.accuracy:>9.1%} {measurements.count:>10}"
        )
    
    lines.append("")
    
    # Failure mode distribution
    if summary.error_distribution:
        lines.append("Failure Mode Distribution:")
        lines.append("-" * 50)
        for error_type, count in sorted(
            summary.error_distribution.items(),
            key=lambda x: -x[1]
        ):
            lines.append(f"  {error_type}: {count}")
    
    lines.append("")
    
    return "\n".join(lines)
