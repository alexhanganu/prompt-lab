# prompt-lab

> **Git for prompts** — version, test, and optimize your LLM prompts automatically.

[![CI](https://github.com/your-handle/prompt-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/your-handle/prompt-lab/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue)](https://pypi.org/project/prompt-lab/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-185%20passing-brightgreen)](tests/)

Developers iterate on prompts manually, can't track what worked, and have no systematic way to improve them. `prompt-lab` fixes that.

```python
from prompt_lab import Prompt, evaluate, optimize

# 1. Version-controlled prompt
p = Prompt(
    name="biomarker_extraction",
    template='Extract biomarkers from: {{text}}\nReturn JSON: {"genes": [...], "diseases": [...]}',
    commit_message="initial version",
)

# 2. Evaluate against ground truth
report = evaluate(p, test_set="data/biomarker_papers.json", model="gpt-4o")
print(report.summary())
# accuracy: 0.72  |  hallucination_rate: 0.08  |  avg_cost: $0.15/sample

# 3. Auto-optimize
result = optimize(p, test_set="data/biomarker_papers.json", method="llm",
                  model="gpt-4o", metric="accuracy", n_generations=3)
print(result.summary())
# Improvement: ▲ 0.17  (0.72 → 0.89)

# 4. Inspect history
print(result.best_prompt.history())
# v4  2024-04-03  a1b2c3d4  [llm] gen3 candidate 2   accuracy=0.89  ✓ CURRENT
# v3  2024-04-03  e5f6g7h8  [llm] gen2 candidate 1   accuracy=0.85
# v2  2024-04-02  i9j0k1l2  [llm] gen1 candidate 3   accuracy=0.78
# v1  2024-04-01  m3n4o5p6  initial version           accuracy=0.72
```

---

## Install

```bash
# Core (CLI only, no model providers)
pip install prompt-lab

# With Rich terminal output
pip install "prompt-lab[rich]"

# With OpenAI or Anthropic support
pip install "prompt-lab[openai]"
pip install "prompt-lab[anthropic]"

# Everything except DSPy
pip install "prompt-lab[all]"

# Development (tests + coverage)
pip install "prompt-lab[dev]"

# From source
git clone https://github.com/your-handle/prompt-lab
cd prompt-lab && pip install -e ".[dev]"
```

**Optional dependencies:**

| Extra | Installs | Required for |
|---|---|---|
| `rich` | rich>=13.0 | Coloured CLI output |
| `openai` | openai>=1.0 | GPT-4o, GPT-4o-mini |
| `anthropic` | anthropic>=0.20 | Claude models |
| `dspy` | dspy-ai>=2.0 | DSPy optimizer |
| `ui` | streamlit, pandas | Streamlit GUI |
| `scipy` | scipy>=1.10 | More accurate t-test p-values |
| `all` | Everything above except DSPy | Recommended for most users |

---

## Core concepts

### Prompts are versioned

Every `Prompt(...)` call persists a new version to a local SQLite database. Versions are immutable snapshots with a content hash, parent pointer, commit message, and attached evaluation metrics — exactly like Git commits.

```python
p1 = Prompt(name="summarizer", template="Summarize: {{text}}", commit_message="v1")
p2 = p1.commit("Summarize in 3 bullet points: {{text}}", commit_message="bullet format")

p1_again = p2.checkout("v1")   # travel back in time
print(p2.history())            # full audit trail
```

### Test sets are JSON

```json
[
  {
    "inputs": { "text": "Alice met Bob in Paris." },
    "expected": { "entities": ["Alice", "Bob", "Paris"] }
  }
]
```

`expected` can be a **dict** (JSON subset match), a **string** (substring match), or any value with a custom `matcher` function.

### Evaluation is model-agnostic

```python
# OpenAI
evaluate(p, test_set, model="gpt-4o")

# Anthropic
evaluate(p, test_set, model="claude-3-5-sonnet-20241022")

# Any callable
evaluate(p, test_set, model=lambda text: my_local_llm(text))

# Mock (for testing, no API key needed)
evaluate(p, test_set, model="mock")
```

---

## API reference

### `Prompt`

```python
Prompt(
    name,                   # unique identifier
    template,               # text with {{variable}} placeholders
    version=None,           # explicit tag; auto-increments if omitted
    metadata={},            # arbitrary key-value pairs
    commit_message="",      # human-readable change note
    db_path=None,           # SQLite path; defaults to prompt_lab.db
)
```

| Method | Description |
|---|---|
| `.render(**kwargs)` | Fill template variables; raises `KeyError` on missing vars |
| `.commit(template, msg)` | Persist a new version; returns new `Prompt` |
| `.checkout(version)` | Return `Prompt` pointing at a historical version |
| `.history(verbose=False)` | Pretty-print version log |
| `.attach_metrics(dict)` | Persist eval results to the current version |
| `.variables` | List of `{{variable}}` names in the template |
| `.to_json()` / `.from_dict()` | Serialization roundtrip |

```python
# Load an existing prompt from the store
from prompt_lab import load_prompt
p = load_prompt("biomarker_extraction", version="v2")
```

---

### `evaluate()`

```python
report = evaluate(
    prompt,
    test_set,               # path to JSON file or list of dicts
    model="gpt-4o",         # str or callable
    matcher=None,           # custom (actual, expected) -> bool
    max_samples=None,       # truncate for fast iteration
    verbose=False,
    attach_to_prompt=True,  # persist metrics to prompt version
)
```

**`EvalReport` properties:** `.accuracy`, `.hallucination_rate`, `.avg_latency_s`, `.avg_cost_usd`, `.total_cost_usd`, `.error_rate`, `.summary()`, `.as_metrics_dict()`

---

### `optimize()`

```python
result = optimize(
    prompt,
    test_set,
    method="llm",           # "llm" | "genetic" | "dspy"
    metric="accuracy",      # what to maximise (or minimise for cost/latency)
    model="gpt-4o",         # model for generating candidates
    eval_model=None,        # separate (cheaper) model for evaluation
    n_candidates=4,         # candidates per generation
    n_generations=3,        # optimization rounds
    verbose=False,
    # method-specific kwargs passed through:
    #   llm:     n_failures=5, temperature=0.8
    #   genetic: elite_fraction=0.3, seed=42, initial_population=[...]
    #   dspy:    dspy_method="bootstrap", max_bootstrapped_demos=3
)
```

**`OptimizationResult`:** `.best_prompt`, `.best_score`, `.baseline_score`, `.improvement`, `.candidates`, `.summary()`

#### Optimization methods

| Method | Best for | Extra deps |
|---|---|---|
| `"llm"` | Any task; fast; interprets failure cases | None |
| `"genetic"` | Broad search; many starting hypotheses; reproducible | None |
| `"dspy"` | Structured I/O; typed extraction tasks | `dspy-ai` |

#### Optimizable metrics

Higher-is-better: `accuracy`, `f1`, `precision`, `recall`  
Lower-is-better (auto-negated): `hallucination_rate`, `avg_cost_usd`, `avg_latency_s`, `error_rate`

---

### `ab_test()`

```python
from prompt_lab import ab_test

result = ab_test(
    prompt_a,
    prompt_b,
    test_set,
    model="gpt-4o",
    primary_metric="accuracy",   # metric used to declare winner
    metrics=None,                # additional metrics to compare
    max_samples=None,
    attach_to_prompts=True,
)
print(result.summary())
# Winner: v4  (accuracy 0.89 vs 0.72, p=0.03, significant)
```

**`ABTestResult`:** `.winner`, `.primary`, `.comparisons`, `.report_a`, `.report_b`, `.summary()`, `.as_dict()`

Statistical tests used: **McNemar's exact test** for accuracy (binary pass/fail per sample), **paired t-test** for continuous metrics (latency, cost). Both prompts are evaluated on the same test cases in the same order — paired samples control for test-case difficulty. `.winner` returns `None` when `p ≥ 0.05` — no winner is declared on noise.

---

## Project layout

```
prompt-lab/
│
├── .github/
│   └── workflows/
│       └── ci.yml                       # CI: Python 3.9–3.12 × Ubuntu/macOS/Windows
│
├── prompt_lab/
│   ├── __init__.py                      # Public API: Prompt, evaluate, optimize, ab_test
│   ├── prompt.py                        # Prompt class + SQLite versioning engine
│   ├── evaluator.py                     # evaluate() + EvalReport + model adapters
│   ├── optimizer.py                     # optimize() convenience dispatcher
│   ├── ab_test.py                       # Statistical A/B testing
│   │
│   ├── optimizers/
│   │   ├── base.py                      # BaseOptimizer + OptimizationResult
│   │   ├── llm_optimizer.py             # LLM critique-and-rewrite strategy
│   │   ├── genetic.py                   # Evolutionary: selection, crossover, mutation
│   │   └── dspy_optimizer.py            # DSPy compilation bridge (optional dep)
│   │
│   └── ui/
│       ├── cli.py                       # CLI: list, history, show, eval, optimize, ab-test, ui
│       └── streamlit_app.py             # Streamlit GUI: Browse, Evaluate, Optimize, A/B Test
│
├── tests/
│   ├── test_prompt_and_evaluator.py     # 37 tests
│   ├── test_optimizer.py                # 34 tests
│   ├── test_ab_test.py                  # 56 tests
│   ├── test_cli.py                      # 36 tests
│   └── test_streamlit_app.py            # 22 tests
│
├── pyproject.toml                       # Packaging, dependency groups, pytest + coverage config
├── .gitignore
├── LICENSE                              # MIT
└── README.md
```

---

## Run the tests

```bash
pip install -e ".[dev]"
pytest tests/ -v
# 185 passed
```

---

## CLI

```bash
prompt-lab list                                           # list all prompts in the database
prompt-lab history my_prompt                              # version log with metrics
prompt-lab show my_prompt --version v2                   # inspect a specific version
prompt-lab eval my_prompt --test-set data.json --model gpt-4o
prompt-lab optimize my_prompt --test-set data.json --method llm --n-generations 3
prompt-lab ab-test my_prompt v1 v4 --test-set data.json
prompt-lab ui                                             # launch the Streamlit GUI
```

All commands accept `--db PATH` (or `PROMPT_LAB_DB` env var) to target a specific database.

---

## Roadmap

- [x] `Prompt` class with Git-like versioning (SQLite backend)
- [x] `evaluate()` — accuracy, hallucination rate, cost, latency
- [x] `optimize()` — LLM self-improvement, genetic algorithm, DSPy bridge
- [x] `ab_test()` — statistical significance testing (McNemar + paired t-test)
- [x] CLI — `prompt-lab list / history / show / eval / optimize / ab-test / ui`
- [x] Streamlit GUI — Browse, Evaluate, Optimize, A/B Test tabs
- [x] CI — GitHub Actions matrix (Python 3.9–3.12 × 3 OS)
- [ ] Cloud storage backend (S3 / GCS)
- [ ] PyPI release

---

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `PROMPT_LAB_DB` | `prompt_lab.db` | SQLite database path |
| `OPENAI_API_KEY` | — | Required for OpenAI models |
| `ANTHROPIC_API_KEY` | — | Required for Anthropic models |

---

## License

MIT
