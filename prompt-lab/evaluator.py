"""
prompt_lab/evaluator.py
Evaluate a Prompt against a ground-truth test set.

Supports OpenAI, Anthropic, and any callable model.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

from .prompt import Prompt


# ─────────────────────────────────────────────────────────────
# Result data models
# ─────────────────────────────────────────────────────────────

@dataclass
class SingleResult:
    """Result for one test case."""
    input: Dict[str, Any]           # Template variables used
    expected: Any                   # Ground-truth output
    actual: str                     # Model output
    passed: bool                    # Did it match the expected?
    latency_s: float                # Round-trip time in seconds
    cost_usd: float                 # Estimated cost in USD
    error: Optional[str] = None     # Error message if the call failed


@dataclass
class EvalReport:
    """Aggregated results from an evaluation run."""
    prompt_name: str
    prompt_version: str
    model: str
    results: List[SingleResult] = field(default_factory=list)

    # ── computed properties ────────────────────────────────────

    @property
    def accuracy(self) -> float:
        if not self.results:
            return 0.0
        return sum(r.passed for r in self.results) / len(self.results)

    @property
    def hallucination_rate(self) -> float:
        """
        Fraction of responses that contain content NOT grounded in the
        expected output.  Simple heuristic: flag cases where the model
        confidently returns keys absent from the ground truth (JSON mode).
        For non-JSON tasks this defaults to 0.0.
        """
        flagged = 0
        for r in self.results:
            if r.error:
                continue
            try:
                actual_data = json.loads(r.actual)
                expected_data = r.expected if isinstance(r.expected, dict) else json.loads(r.expected)
                # Any keys in actual that aren't in expected are potential hallucinations
                extra_keys = set(actual_data.keys()) - set(expected_data.keys())
                if extra_keys:
                    flagged += 1
            except (json.JSONDecodeError, TypeError, AttributeError):
                pass
        return flagged / len(self.results) if self.results else 0.0

    @property
    def avg_latency_s(self) -> float:
        vals = [r.latency_s for r in self.results if not r.error]
        return sum(vals) / len(vals) if vals else 0.0

    @property
    def total_cost_usd(self) -> float:
        return sum(r.cost_usd for r in self.results)

    @property
    def avg_cost_usd(self) -> float:
        return self.total_cost_usd / len(self.results) if self.results else 0.0

    @property
    def error_rate(self) -> float:
        return sum(1 for r in self.results if r.error) / len(self.results) if self.results else 0.0

    def summary(self) -> str:
        sep = "─" * 42
        lines = [
            f"\n{sep}",
            f"  Eval Report: {self.prompt_name} @ {self.prompt_version}",
            f"  Model: {self.model}",
            sep,
            f"  Samples evaluated : {len(self.results)}",
            f"  Accuracy          : {self.accuracy:.2%}",
            f"  Hallucination rate: {self.hallucination_rate:.2%}",
            f"  Avg latency       : {self.avg_latency_s:.2f}s",
            f"  Avg cost          : ${self.avg_cost_usd:.4f}/sample",
            f"  Total cost        : ${self.total_cost_usd:.4f}",
            f"  Error rate        : {self.error_rate:.2%}",
            sep,
        ]
        return "\n".join(lines)

    def as_metrics_dict(self) -> Dict[str, float]:
        return {
            "accuracy": round(self.accuracy, 4),
            "hallucination_rate": round(self.hallucination_rate, 4),
            "avg_latency_s": round(self.avg_latency_s, 4),
            "avg_cost_usd": round(self.avg_cost_usd, 6),
            "total_cost_usd": round(self.total_cost_usd, 6),
            "error_rate": round(self.error_rate, 4),
            "n_samples": len(self.results),
        }


# ─────────────────────────────────────────────────────────────
# Built-in model adapters
# ─────────────────────────────────────────────────────────────

ModelCallable = Callable[[str], str]


def _openai_adapter(model: str = "gpt-4o") -> ModelCallable:
    """Return a callable that wraps the OpenAI chat completion API."""
    try:
        from openai import OpenAI  # type: ignore
    except ImportError:
        raise ImportError("Install openai: pip install openai")

    client = OpenAI()

    def call(prompt_text: str) -> str:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt_text}],
        )
        return resp.choices[0].message.content or ""

    return call


def _anthropic_adapter(model: str = "claude-3-5-sonnet-20241022") -> ModelCallable:
    """Return a callable that wraps the Anthropic messages API."""
    try:
        import anthropic  # type: ignore
    except ImportError:
        raise ImportError("Install anthropic: pip install anthropic")

    client = anthropic.Anthropic()

    def call(prompt_text: str) -> str:
        msg = client.messages.create(
            model=model,
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt_text}],
        )
        return msg.content[0].text

    return call


def _mock_adapter(responses: Optional[List[str]] = None) -> ModelCallable:
    """Deterministic mock adapter for unit tests."""
    _responses = responses or []
    _idx = [0]

    def call(prompt_text: str) -> str:
        if _idx[0] < len(_responses):
            resp = _responses[_idx[0]]
            _idx[0] += 1
            return resp
        return '{"result": "mock_response"}'

    return call


def get_model_callable(
    model: Union[str, ModelCallable],
) -> tuple[ModelCallable, str]:
    """
    Resolve *model* to a ``(callable, display_name)`` pair.

    Accepts:
    - A bare callable → used directly.
    - ``"gpt-4o"`` / ``"gpt-*"`` → OpenAI adapter.
    - ``"claude-*"`` → Anthropic adapter.
    - ``"mock"`` → Deterministic mock for tests.
    """
    if callable(model):
        return model, getattr(model, "__name__", "custom")

    if model == "mock":
        return _mock_adapter(), "mock"

    if model.startswith("gpt") or model.startswith("o1") or model.startswith("o3"):
        return _openai_adapter(model), model

    if model.startswith("claude"):
        return _anthropic_adapter(model), model

    raise ValueError(
        f"Unknown model '{model}'.  Pass a callable or one of: "
        "'gpt-4o', 'claude-3-5-sonnet-20241022', 'mock'."
    )


# ─────────────────────────────────────────────────────────────
# Cost estimation (rough token-based heuristic)
# ─────────────────────────────────────────────────────────────

_COST_PER_1K_TOKENS: Dict[str, float] = {
    "gpt-4o": 0.005,
    "gpt-4o-mini": 0.00015,
    "gpt-4-turbo": 0.01,
    "claude-3-5-sonnet-20241022": 0.003,
    "claude-3-haiku-20240307": 0.00025,
    "mock": 0.0,
}

def _estimate_cost(model_name: str, text_in: str, text_out: str) -> float:
    rate = _COST_PER_1K_TOKENS.get(model_name, 0.003)
    tokens = (len(text_in) + len(text_out)) / 4  # rough chars-to-tokens
    return (tokens / 1000) * rate


# ─────────────────────────────────────────────────────────────
# Matching / scoring
# ─────────────────────────────────────────────────────────────

def _default_matcher(actual: str, expected: Any) -> bool:
    """
    Default pass/fail matcher:
    - If expected is a dict → parse actual as JSON and check subset match.
    - If expected is a string → case-insensitive substring check.
    - Otherwise → exact equality.
    """
    # JSON subset match
    if isinstance(expected, dict):
        try:
            parsed = json.loads(actual)
            return _dict_subset(expected, parsed)
        except (json.JSONDecodeError, TypeError):
            return False

    if isinstance(expected, str):
        # Try JSON parse first
        try:
            exp_dict = json.loads(expected)
            if isinstance(exp_dict, dict):
                parsed = json.loads(actual)
                return _dict_subset(exp_dict, parsed)
            # Non-dict JSON (numbers, arrays, etc.) → exact equality
            parsed = json.loads(actual)
            return parsed == exp_dict
        except (json.JSONDecodeError, TypeError):
            pass
        # Plain string: substring or exact
        return expected.strip().lower() in actual.strip().lower()

    return actual == expected


def _dict_subset(expected: dict, actual: dict) -> bool:
    """Return True if all keys in expected appear in actual with matching values."""
    for k, v in expected.items():
        if k not in actual:
            return False
        if isinstance(v, dict) and isinstance(actual[k], dict):
            if not _dict_subset(v, actual[k]):
                return False
        elif isinstance(v, list):
            # Check that all expected items appear in actual list
            if not all(item in actual[k] for item in v):
                return False
        else:
            if actual[k] != v:
                return False
    return True


# ─────────────────────────────────────────────────────────────
# Test set loading
# ─────────────────────────────────────────────────────────────

def _load_test_set(test_set: Union[str, Path, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """
    Accept:
    - A list of dicts (already loaded).
    - A path to a JSON file containing a list of dicts.

    Each dict must have:
      - ``"inputs"``: dict of template variable → value
      - ``"expected"``: ground-truth output (str or dict)
    """
    if isinstance(test_set, (str, Path)):
        path = Path(test_set)
        if not path.exists():
            raise FileNotFoundError(f"Test set file not found: {path}")
        with open(path) as f:
            data = json.load(f)
    else:
        data = test_set

    if not isinstance(data, list):
        raise ValueError("Test set must be a JSON array / Python list.")
    return data


# ─────────────────────────────────────────────────────────────
# Main evaluate() function
# ─────────────────────────────────────────────────────────────

def evaluate(
    prompt: Prompt,
    test_set: Union[str, Path, List[Dict[str, Any]]],
    model: Union[str, ModelCallable] = "gpt-4o",
    matcher: Optional[Callable[[str, Any], bool]] = None,
    max_samples: Optional[int] = None,
    verbose: bool = False,
    attach_to_prompt: bool = True,
) -> EvalReport:
    """
    Evaluate *prompt* against *test_set*.

    Parameters
    ----------
    prompt : Prompt
        The prompt to evaluate.
    test_set : str | Path | list
        Path to a JSON file or a list of ``{"inputs": ..., "expected": ...}``
        dicts.
    model : str | callable
        Model identifier (``"gpt-4o"``, ``"claude-3-5-sonnet-20241022"``,
        ``"mock"``) or a bare callable ``(str) -> str``.
    matcher : callable, optional
        Custom ``(actual, expected) -> bool`` function.  Defaults to
        :func:`_default_matcher`.
    max_samples : int, optional
        Truncate the test set to this many samples.
    verbose : bool
        Print per-sample progress.
    attach_to_prompt : bool
        Persist the aggregated metrics back to the Prompt version.

    Returns
    -------
    EvalReport
    """
    model_fn, model_name = get_model_callable(model)
    test_data = _load_test_set(test_set)

    if max_samples is not None:
        test_data = test_data[:max_samples]

    match_fn = matcher or _default_matcher
    report = EvalReport(
        prompt_name=prompt.name,
        prompt_version=prompt.version,
        model=model_name,
    )

    for i, sample in enumerate(test_data, 1):
        inputs: Dict[str, Any] = sample.get("inputs", {})
        expected: Any = sample.get("expected", "")

        # Render
        try:
            rendered = prompt.render(**inputs)
        except KeyError as exc:
            report.results.append(
                SingleResult(
                    input=inputs, expected=expected, actual="",
                    passed=False, latency_s=0.0, cost_usd=0.0,
                    error=str(exc),
                )
            )
            continue

        # Call model
        t0 = time.perf_counter()
        error = None
        actual = ""
        try:
            actual = model_fn(rendered)
        except Exception as exc:
            error = str(exc)
        latency = time.perf_counter() - t0

        cost = _estimate_cost(model_name, rendered, actual)
        passed = match_fn(actual, expected) if not error else False

        result = SingleResult(
            input=inputs, expected=expected, actual=actual,
            passed=passed, latency_s=latency, cost_usd=cost, error=error,
        )
        report.results.append(result)

        if verbose:
            status = "✓" if passed else "✗"
            print(f"  [{i}/{len(test_data)}] {status}  latency={latency:.2f}s")

    if attach_to_prompt:
        prompt.attach_metrics(report.as_metrics_dict())

    return report
