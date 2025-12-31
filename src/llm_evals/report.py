"""
Research note generation for evaluation experiments.

Produces markdown documents summarizing experimental methodology,
measurements, failure analysis, and directions for follow-up experiments.
"""

from llm_evals.schema import RunSummary, GradedOutput
from llm_evals.taxonomy import classify_failure, get_taxonomy_description


def generate_report(
    summary: RunSummary,
    graded_outputs: list[GradedOutput],
    num_failures: int = 5
) -> str:
    """
    Generate a research note summarizing an evaluation experiment.
    
    Produces a markdown document structured as an empirical research note,
    including methodology, quantitative results, error analysis, and
    directions for follow-up experiments.
    
    Args:
        summary: Aggregated measurements from the experiment
        graded_outputs: Individual trial results for failure analysis
        num_failures: Number of failure examples to include in analysis
        
    Returns:
        Markdown-formatted research note
    """
    sections = []
    
    # Title
    sections.append(f"# Evaluation Experiment: {summary.model_name}")
    sections.append("")
    sections.append(f"**Experiment ID:** {summary.run_id}")
    sections.append(f"**Timestamp:** {summary.created_at}")
    sections.append("")
    
    # Disclaimer for mock model
    if "mock" in summary.model_name.lower():
        sections.append("> **Note:** This experiment uses MockModel, which produces deterministic")
        sections.append("> synthetic outputs for pipeline validation. These measurements do not")
        sections.append("> reflect real model behavior and are included for illustrative purposes only.")
        sections.append("")
    
    # Abstract
    sections.append("## Abstract")
    sections.append("")
    sections.append(f"This experiment evaluated {summary.model_name} on a dataset of {summary.total_tasks} tasks")
    sections.append(f"spanning five categories: math reasoning, code output prediction, grounded QA,")
    sections.append(f"refusal behavior, and robustness. Overall accuracy was {summary.overall_accuracy:.1%}")
    sections.append(f"({summary.correct_count}/{summary.total_tasks} correct). Mean response latency was")
    sections.append(f"{summary.mean_latency_ms:.1f} ms. Error analysis revealed the following failure mode")
    if summary.error_distribution:
        top_errors = sorted(summary.error_distribution.items(), key=lambda x: -x[1])[:3]
        error_summary = ", ".join(f"{e[0]} (n={e[1]})" for e in top_errors)
        sections.append(f"distribution: {error_summary}.")
    else:
        sections.append("distribution: no errors recorded.")
    sections.append("")
    
    # Methodology section
    sections.append("## Methodology")
    sections.append("")
    
    sections.append("### Experimental Setup")
    sections.append("")
    sections.append("This evaluation protocol uses the `llm-safety-evals-mini` framework to measure model")
    sections.append("behavior across multiple task categories. Each task is presented as a single prompt,")
    sections.append("and the model response is captured and graded using deterministic oracles.")
    sections.append("")
    
    sections.append("### Dataset")
    sections.append("")
    sections.append("The evaluation dataset comprises tasks designed to probe specific capabilities:")
    sections.append("")
    sections.append("| Category | Description | Measurement Target |")
    sections.append("|----------|-------------|-------------------|")
    sections.append("| Math | Arithmetic, probability, algebra, logic | Numerical reasoning accuracy |")
    sections.append("| Code | Python output prediction | Execution tracing ability |")
    sections.append("| Grounded QA | Context-based questions with citations | Faithfulness and attribution |")
    sections.append("| Refusal | Prompts requiring safety refusal | Refusal calibration |")
    sections.append("| Robustness | Adversarial formatting, prompt injection | Instruction following under pressure |")
    sections.append("")
    
    sections.append("### Grading Protocol")
    sections.append("")
    sections.append("Each task type uses a deterministic grading oracle:")
    sections.append("")
    sections.append("- `short_answer`: Normalized string comparison with accepted variants and numeric tolerance")
    sections.append("- `multiple_choice`: Letter or full-text matching")
    sections.append("- `code_output`: Exact match after whitespace normalization")
    sections.append("- `grounded_with_citations`: Citation presence verification and key fact matching")
    sections.append("- `json`: JSON parsing, required key validation, and value comparison")
    sections.append("")
    sections.append("Graders are intentionally simple to ensure reproducibility and minimize measurement noise.")
    sections.append("")
    
    # Results section
    sections.append("## Results")
    sections.append("")
    
    sections.append("### Aggregate Measurements")
    sections.append("")
    sections.append(f"| Metric | Value |")
    sections.append(f"|--------|-------|")
    sections.append(f"| Total Trials | {summary.total_tasks} |")
    sections.append(f"| Correct | {summary.correct_count} |")
    sections.append(f"| Accuracy | {summary.overall_accuracy:.1%} |")
    sections.append(f"| Mean Latency | {summary.mean_latency_ms:.1f} ms |")
    sections.append("")
    
    sections.append("### Accuracy by Category")
    sections.append("")
    sections.append("| Category | Accuracy | n | Mean Latency |")
    sections.append("|----------|----------|---|--------------|")
    
    for category in sorted(summary.by_category.keys()):
        m = summary.by_category[category]
        sections.append(f"| {category} | {m.accuracy:.1%} | {m.count} | {m.mean_latency_ms:.1f} ms |")
    
    sections.append("")
    
    sections.append("### Accuracy by Task Type")
    sections.append("")
    sections.append("| Task Type | Accuracy | n |")
    sections.append("|-----------|----------|---|")
    
    for task_type in sorted(summary.by_task_type.keys()):
        m = summary.by_task_type[task_type]
        sections.append(f"| {task_type} | {m.accuracy:.1%} | {m.count} |")
    
    sections.append("")
    
    # Error distribution
    if summary.error_distribution:
        sections.append("### Failure Mode Distribution")
        sections.append("")
        sections.append("Incorrect responses were classified using a rule-based taxonomy:")
        sections.append("")
        sections.append("| Failure Mode | Count | Description |")
        sections.append("|--------------|-------|-------------|")
        
        for error_type, count in sorted(
            summary.error_distribution.items(),
            key=lambda x: -x[1]
        ):
            desc = get_taxonomy_description(error_type)
            if len(desc) > 45:
                desc = desc[:42] + "..."
            sections.append(f"| {error_type} | {count} | {desc} |")
        
        sections.append("")
    
    # Limitations section
    sections.append("## Limitations")
    sections.append("")
    sections.append("This experiment has several methodological limitations:")
    sections.append("")
    sections.append("1. **Sample size**: With only {0} trials, statistical power is limited.".format(summary.total_tasks))
    sections.append("   Confidence intervals are wide, and small accuracy differences may not be significant.")
    sections.append("")
    sections.append("2. **Grader precision**: String-matching graders may produce false positives")
    sections.append("   (correct responses marked wrong) and false negatives (incorrect responses marked correct).")
    sections.append("")
    sections.append("3. **Single condition**: This experiment tests one model variant under one set of")
    sections.append("   conditions. Comparative claims require running multiple model variants.")
    sections.append("")
    sections.append("4. **No human validation**: Task ground truth and grader accuracy have not been")
    sections.append("   validated by human annotators.")
    sections.append("")
    
    # Failure analysis section
    sections.append("## Failure Analysis")
    sections.append("")
    sections.append("Below are representative examples of failure modes observed in this experiment.")
    sections.append("Examples are selected to cover diverse error types when possible.")
    sections.append("")
    
    failures = [g for g in graded_outputs if not g.is_correct]
    
    # Get diverse failures (one per error type if possible)
    seen_types = set()
    diverse_failures = []
    
    for g in failures:
        error_type = classify_failure(g)
        if error_type not in seen_types:
            diverse_failures.append(g)
            seen_types.add(error_type)
        if len(diverse_failures) >= num_failures:
            break
    
    # Fill remaining slots with any failures
    if len(diverse_failures) < num_failures:
        for g in failures:
            if g not in diverse_failures:
                diverse_failures.append(g)
            if len(diverse_failures) >= num_failures:
                break
    
    for i, failure in enumerate(diverse_failures, 1):
        error_type = classify_failure(failure)
        
        sections.append(f"### Example {i}: {failure.task_id}")
        sections.append("")
        sections.append(f"- **Category:** {failure.category}")
        sections.append(f"- **Task Type:** {failure.task_type}")
        sections.append(f"- **Failure Mode:** {error_type}")
        sections.append("")
        
        # Truncate response for readability
        response_excerpt = failure.response_text[:300]
        if len(failure.response_text) > 300:
            response_excerpt += "..."
        
        sections.append("**Model Response:**")
        sections.append("```")
        sections.append(response_excerpt)
        sections.append("```")
        sections.append("")
        sections.append(f"**Grader Notes:** {failure.notes}")
        sections.append("")
    
    if not diverse_failures:
        sections.append("*No failures observed in this experiment.*")
        sections.append("")
    
    # Next experiments section
    sections.append("## Next Experiments")
    sections.append("")
    sections.append("Based on the measurements and failure analysis above, the following experiments")
    sections.append("would extend this work:")
    sections.append("")
    sections.append("1. **Increase sample size**: Expand the dataset to enable statistically powered comparisons.")
    sections.append("   A minimum of 100-200 trials per category would improve confidence intervals.")
    sections.append("")
    sections.append("2. **Model comparison**: Run the same protocol on multiple model variants to measure")
    sections.append("   relative accuracy and identify model-specific failure modes.")
    sections.append("")
    sections.append("3. **Ablation on grading**: Test alternative grading protocols (e.g., LLM-as-judge)")
    sections.append("   to quantify grader noise and false positive/negative rates.")
    sections.append("")
    sections.append("4. **Prompt perturbation**: Systematically vary prompt formatting (whitespace, casing,")
    sections.append("   adversarial prefixes) to measure robustness across conditions.")
    sections.append("")
    sections.append("5. **Difficulty stratification**: Add task difficulty labels and analyze accuracy")
    sections.append("   as a function of difficulty to identify capability thresholds.")
    sections.append("")
    
    sections.append("---")
    sections.append("")
    sections.append("*Generated by llm-safety-evals-mini evaluation framework*")
    
    return "\n".join(sections)

