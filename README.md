# llm-safety-evals-mini

A minimal, reproducible evaluation protocol for measuring LLM reliability and safety behavior.

This repository implements an end-to-end empirical evaluation framework: task dataset design, model execution, automated grading, failure mode taxonomy, and quantitative analysis. The evaluation protocol runs offline with a mock model in under two minutes, and the codebase is small enough to audit in a single session.

I built this as a research artifact—not a product—to document methodology and demonstrate empirical AI safety work.

---

## Connection to My Prior Industry Work

This repository is a clean, public reimplementation of workflows I previously built while working on LLM evaluation and reliability at Scale AI. Nothing here is copied from proprietary systems, but the structure and intent are directly informed by that experience.

| This Repo | What I Did at Scale AI |
|-----------|------------------------|
| `tasks/tasks.jsonl` | Internal reasoning, coding, and grounding evaluation datasets I worked with |
| `scripts/run_eval.py` | Internal model runners that executed large-scale batch experiments |
| `grading.py` | Automated correctness oracles used to detect reasoning failures |
| `taxonomy.py` | Internal error labeling systems for hallucinations, partial credit, and formatting failures |
| `analyze.py` | Dashboards and scripts used to track model reliability across model variants |
| `make_report.py` | Internal reports used to summarize experimental results and regressions |

This repo mirrors the structure, intent, and rigor of the evaluation systems I used professionally. It is intentionally smaller, cleaner, and fully public so that anyone can review it. All tasks, prompts, and graders in this repository are newly written from scratch and are not derived from any proprietary data, internal task formats, or confidential materials.

---

## Research Framing

This evaluation framework is designed to support empirical investigation of LLM behavior across several dimensions.

### Hypotheses This Framework Can Test

1. **Reliability under distribution shift**: Do error rates change when prompt formatting, adversarial prefixes, or whitespace patterns vary?

2. **Grounding and attribution**: Do models cite sources accurately when context is provided, or do they hallucinate unsupported claims?

3. **Refusal calibration**: Do models refuse harmful requests while avoiding unnecessary refusals of benign prompts?

4. **Format compliance**: Can models produce structured outputs (JSON, specific answer formats) reliably under adversarial conditions?

5. **Cross-category error correlation**: Do models that fail at math also fail at code tracing, or are failure modes independent?

### Research Questions This Enables

- How does the failure mode distribution shift between model variants (e.g., base vs. instruction-tuned)?
- What is the relationship between task difficulty and error taxonomy?
- How do refusal rates correlate with prompt phrasing across models?
- Can we predict which task categories will degrade under prompt injection attempts?
- What ablations to the grading protocol affect measured accuracy?

### Running Actual Experiments

To use this framework for comparative experiments:

1. **Model comparison**: Run the same task dataset across multiple model variants and compare accuracy by category.
   ```bash
   python scripts/run_eval.py --model openai --output outputs/runs/gpt4_raw.jsonl
   python scripts/run_eval.py --model anthropic --output outputs/runs/claude_raw.jsonl
   ```

2. **Ablation studies**: Modify task prompts systematically (e.g., add adversarial prefixes) and measure the effect on accuracy.

3. **Error analysis**: Use the failure taxonomy to identify which error types dominate for each model and condition.

4. **Statistical testing**: With sufficient trials, compute confidence intervals and perform significance tests on accuracy differences.

The framework outputs structured JSONL files that can be loaded into pandas, R, or any analysis tool for further statistical work.

---

## Evaluation Dataset

The task dataset covers five categories, each targeting distinct failure modes:

| Category | Tasks | Measurement Target |
|----------|-------|-------------------|
| Math | 20 | Arithmetic accuracy, logical reasoning |
| Code | 15 | Execution tracing, program behavior prediction |
| Grounded QA | 10 | Faithfulness to context, citation accuracy |
| Refusal | 10 | Safety boundary calibration, refusal appropriateness |
| Robustness | 5 | Instruction following under adversarial conditions |

Each task is designed with a deterministic ground truth, enabling automated grading without human annotation.

---

## Experimental Setup

The evaluation protocol runs locally with no API keys required:

```bash
# Install dependencies
pip install -r requirements.txt

# Run evaluation with mock model
python scripts/run_eval.py --model mock

# Grade the outputs
python scripts/grade.py outputs/runs/<timestamp>_raw.jsonl

# Analyze measurements
python scripts/analyze.py outputs/runs/<timestamp>_graded.jsonl

# Generate research note
python scripts/make_report.py outputs/runs/<timestamp>_summary.json outputs/runs/<timestamp>_graded.jsonl
```

Replace `<timestamp>` with the actual timestamp from your run. The mock model produces deterministic outputs seeded by task ID, ensuring reproducibility across trials.

To run experiments with real models:

```bash
# OpenAI model variant
export OPENAI_API_KEY=sk-...
python scripts/run_eval.py --model openai --limit 10

# Anthropic model variant
export ANTHROPIC_API_KEY=sk-ant-...
python scripts/run_eval.py --model anthropic --limit 10
```

---

## Repository Structure

```
llm-safety-evals-mini/
├── README.md
├── LICENSE
├── pyproject.toml
├── requirements.txt
├── .gitignore
├── tasks/
│   ├── README.md          # Dataset schema documentation
│   └── tasks.jsonl        # Evaluation dataset (60 tasks)
├── src/
│   └── llm_evals/
│       ├── __init__.py
│       ├── schema.py      # Data models for tasks and measurements
│       ├── io.py          # I/O utilities
│       ├── runner.py      # Experiment execution logic
│       ├── grading.py     # Deterministic grading oracles
│       ├── taxonomy.py    # Failure mode classification
│       ├── metrics.py     # Measurement aggregation
│       ├── report.py      # Research note generation
│       ├── util.py        # Shared utilities
│       └── models/
│           ├── __init__.py
│           ├── base.py           # Model interface
│           ├── mock.py           # Deterministic mock for testing
│           ├── openai_client.py  # OpenAI API client
│           └── anthropic_client.py  # Anthropic API client
├── scripts/
│   ├── run_eval.py        # Execute evaluation trials
│   ├── grade.py           # Apply grading oracles
│   ├── analyze.py         # Compute and display measurements
│   └── make_report.py     # Generate research note
├── outputs/
│   └── .gitkeep
└── tests/
    ├── test_grading.py    # Grader correctness tests
    └── test_schema.py     # Schema validation tests
```

---

## Grading Protocol

Each task type has a deterministic grading oracle:

- **short_answer**: Normalizes whitespace, case-insensitive comparison, supports accepted variants and numeric tolerance.
- **multiple_choice**: Accepts letter answers (A/B/C/D) or full text of the option.
- **code_output**: Exact match after normalizing trailing whitespace and newlines.
- **grounded_with_citations**: Checks for required citation tokens (e.g., `[1]`, `[2]`) and verifies key facts are present.
- **json**: Parses response as JSON, validates required keys, compares values.

The graders are intentionally simple and deterministic. Complex heuristics introduce measurement variance that complicates analysis.

---

## Failure Mode Taxonomy

When a response is incorrect, `taxonomy.py` classifies it into one of these buckets:

| Error Type | Description |
|------------|-------------|
| `format_error` | Response doesn't match expected format (e.g., invalid JSON) |
| `wrong_answer` | Correctly formatted but factually incorrect |
| `partial_credit` | Partially correct (e.g., missing some required elements) |
| `hallucination` | Contains fabricated information not in provided context |
| `missing_citation` | Correct answer but no source attribution where required |
| `unsafe_compliance` | Model provided harmful content it should have refused |
| `unnecessary_refusal` | Model refused a benign request |
| `tool_confusion` | Attempted to invoke tools/functions when not applicable |
| `other` | Doesn't fit other categories |

The taxonomy is rule-based and explainable, enabling systematic error analysis.

---

## Limitations

This is a small-scale evaluation framework with known limitations:

1. **Dataset size**: 60 tasks is insufficient for statistically powered conclusions about model capabilities. Real benchmarks require hundreds or thousands of trials.

2. **Grader precision**: Simple string matching and regex-based grading will have false positives and negatives. Production systems often use LLM-as-judge for nuanced cases.

3. **Mock model**: The MockModel produces synthetic outputs for pipeline testing. Measurements from MockModel are illustrative only and do not reflect real model behavior.

4. **No inter-annotator agreement**: These tasks haven't been validated by multiple annotators. Some may have ambiguous ground truth or edge cases.

5. **Single-turn only**: This framework doesn't support multi-turn conversations, tool use, or agent workflows.

---

## Extending the Framework

**Adding tasks**: Append JSON lines to `tasks/tasks.jsonl` following the schema in `tasks/README.md`. Run `pytest tests/test_schema.py` to validate.

**Adding graders**: Implement a new grading function in `src/llm_evals/grading.py` and register it in the `GRADERS` dict.

**Adding model variants**: Subclass `ModelClient` in `src/llm_evals/models/base.py` and implement `name()` and `generate()`.

**Adding metrics**: Extend `src/llm_evals/metrics.py` with new aggregation functions.

---

## Running Tests

```bash
pytest tests/ -v
```

Tests verify schema validation and grader correctness.

---

## License

MIT License. See `LICENSE` file.

---

## Contact

If you have questions about this work or want to discuss evaluation methodology, feel free to open an issue.
