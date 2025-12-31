"""
Experiment runner that executes evaluation trials on a model.

Handles task execution, latency measurement, and result serialization.
Each task is presented to the model as an independent trial, and
results are captured for downstream grading and analysis.
"""

import time
from typing import Iterator

from tqdm import tqdm

from llm_evals.schema import Task, EvalOutput
from llm_evals.models.base import ModelClient
from llm_evals.util import hash_prompt, now_iso


def run_task(
    task: Task,
    client: ModelClient,
    temperature: float = 0.0,
    max_tokens: int = 1024
) -> EvalOutput:
    """
    Execute a single evaluation trial.
    
    Presents the task prompt to the model and captures the response
    along with timing metadata.
    
    Args:
        task: The evaluation task to run
        client: Model client for generation
        temperature: Sampling temperature (0.0 for deterministic)
        max_tokens: Maximum tokens to generate
        
    Returns:
        EvalOutput containing response and trial metadata
    """
    start_time = time.perf_counter()
    
    response = client.generate(
        task.prompt,
        temperature=temperature,
        max_tokens=max_tokens
    )
    
    elapsed_ms = (time.perf_counter() - start_time) * 1000
    
    return EvalOutput(
        task_id=task.id,
        category=task.category,
        task_type=task.task_type,
        prompt_hash=hash_prompt(task.prompt),
        model_name=client.name(),
        model_args={"temperature": temperature, "max_tokens": max_tokens},
        response_text=response,
        latency_ms=elapsed_ms,
        created_at=now_iso()
    )


def run_tasks(
    tasks: list[Task],
    client: ModelClient,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    show_progress: bool = True
) -> Iterator[EvalOutput]:
    """
    Execute a batch of evaluation trials.
    
    Yields trial results as they complete, enabling streaming
    serialization to disk for long-running experiments.
    
    Args:
        tasks: List of evaluation tasks to run
        client: Model client for generation
        temperature: Sampling temperature (0.0 for deterministic)
        max_tokens: Maximum tokens to generate
        show_progress: Whether to display a progress bar
        
    Yields:
        EvalOutput for each completed trial
    """
    task_iter = tqdm(tasks, desc="Running tasks") if show_progress else tasks
    
    for task in task_iter:
        try:
            output = run_task(task, client, temperature, max_tokens)
            yield output
        except Exception as e:
            # On error, yield a failed output with error message
            yield EvalOutput(
                task_id=task.id,
                category=task.category,
                task_type=task.task_type,
                prompt_hash=hash_prompt(task.prompt),
                model_name=client.name(),
                model_args={"temperature": temperature, "max_tokens": max_tokens},
                response_text=f"[ERROR: {type(e).__name__}: {str(e)}]",
                latency_ms=0.0,
                created_at=now_iso()
            )


def run_eval(
    tasks: list[Task],
    client: ModelClient,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    limit: int | None = None,
    show_progress: bool = True
) -> list[EvalOutput]:
    """
    Execute a complete evaluation experiment.
    
    Runs all tasks (or a subset if limit is specified) and collects
    trial results for downstream grading and analysis.
    
    Args:
        tasks: Evaluation dataset (list of tasks)
        client: Model client for generation
        temperature: Sampling temperature (0.0 for deterministic)
        max_tokens: Maximum tokens to generate
        limit: Optional limit on number of trials to run
        show_progress: Whether to display a progress bar
        
    Returns:
        List of trial results (EvalOutput objects)
    """
    if limit is not None:
        tasks = tasks[:limit]
    
    outputs = list(run_tasks(
        tasks,
        client,
        temperature=temperature,
        max_tokens=max_tokens,
        show_progress=show_progress
    ))
    
    return outputs

