"""
prompt_lab/optimizers/llm_optimizer.py

LLM-based prompt optimizer:  asks a "meta-LLM" to critique the current prompt
and its evaluation failures, then generates improved alternatives.

Strategy
--------
Each generation:
1. Build a meta-prompt that includes:
   - The current prompt template
   - A sample of failed test cases
   - The current metric scores
   - Explicit improvement instructions
2. Call the meta-LLM → parse N improved templates from the response
3. Evaluate each candidate → keep the best
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, List, Optional, Union

from .base import BaseOptimizer
from ..evaluator import EvalReport, get_model_callable


# ─────────────────────────────────────────────────────────────
# Meta-prompt template
# ─────────────────────────────────────────────────────────────

_META_PROMPT = """\
You are an expert prompt engineer. Your task is to improve a prompt template \
so that it performs better on a specific evaluation metric.

## Current prompt template
```
{current_template}
```

## Current performance
{metrics_summary}

## Failure cases (sample of up to {n_failures} cases where the prompt failed)
{failures_block}

## Your task
Generate {n_candidates} improved versions of the prompt template.

Rules:
- Preserve ALL template variables (words wrapped in double curly braces like \
{{{{variable_name}}}})
- Each improved version should address a different failure mode you observed
- Be concrete: add examples, constraints, output format instructions, or \
chain-of-thought cues as appropriate
- Do NOT add new {{{{variables}}}} unless they were already in the original

## Output format
Return ONLY a JSON array of objects, no markdown fences, no explanation:
[
  {{
    "template": "<full improved template text>",
    "rationale": "<one sentence: what specific weakness this targets>"
  }},
  ...
]
"""

_FALLBACK_VARIATIONS = [
    "Let's think step by step.\n\n{original}",
    "{original}\n\nBe concise. Return only the requested output format.",
    "You are an expert assistant. {original}\n\nDouble-check your output.",
    "{original}\n\nIf unsure, say 'I don't know' rather than guessing.",
]


# ─────────────────────────────────────────────────────────────
# LLMOptimizer
# ─────────────────────────────────────────────────────────────

class LLMOptimizer(BaseOptimizer):
    """
    Use a language model to critique and rewrite the current prompt.

    Parameters
    ----------
    model : str | callable
        The model used *both* for generating improved prompts AND for
        evaluating them (unless ``eval_model`` is set separately).
    metric : str
        Optimization target (default: ``"accuracy"``).
    n_candidates : int
        Number of candidate templates to generate per generation.
    n_generations : int
        How many rounds of critique-and-improve to run.
    n_failures : int
        How many failed test-cases to include in the meta-prompt (for
        context without blowing the context window).
    temperature : float
        Sampling temperature for the meta-LLM call.
    eval_model : str | callable, optional
        Separate model to use for evaluation (cheaper model for eval,
        smarter model for optimization is a common pattern).
    verbose : bool
        Print progress.
    """

    def __init__(
        self,
        model: Union[str, Callable] = "gpt-4o",
        metric: str = "accuracy",
        n_candidates: int = 4,
        n_generations: int = 3,
        n_failures: int = 5,
        temperature: float = 0.8,
        eval_model: Optional[Union[str, Callable]] = None,
        verbose: bool = False,
    ):
        super().__init__(
            model=model,
            metric=metric,
            n_candidates=n_candidates,
            n_generations=n_generations,
            eval_model=eval_model,
            verbose=verbose,
        )
        self.n_failures = n_failures
        self.temperature = temperature
        self._model_fn, self._model_name = get_model_callable(model)

    @property
    def name(self) -> str:
        return "llm"

    # ── candidate generation ───────────────────────────────────

    def _generate_candidates(
        self,
        current_template: str,
        current_report: EvalReport,
        generation: int,
        **kwargs,
    ) -> list[tuple[str, str]]:
        meta_prompt = self._build_meta_prompt(current_template, current_report)
        raw_response = self._call_meta_llm(meta_prompt)
        candidates = self._parse_candidates(raw_response, current_template)
        return candidates

    # ── meta-prompt construction ───────────────────────────────

    def _build_meta_prompt(self, template: str, report: EvalReport) -> str:
        metrics = report.as_metrics_dict()
        metrics_summary = "\n".join(
            f"  {k}: {v}" for k, v in metrics.items()
        )

        # Collect failures
        failures = [r for r in report.results if not r.passed and not r.error][:self.n_failures]
        if failures:
            failure_items = []
            for i, f in enumerate(failures, 1):
                item = {
                    "inputs": f.input,
                    "expected": f.expected,
                    "actual": f.actual[:300],  # truncate long outputs
                }
                failure_items.append(f"Case {i}:\n{json.dumps(item, indent=2)}")
            failures_block = "\n\n".join(failure_items)
        else:
            failures_block = "(No failures recorded — all test cases passed.)"

        return _META_PROMPT.format(
            current_template=template,
            metrics_summary=metrics_summary,
            n_failures=self.n_failures,
            failures_block=failures_block,
            n_candidates=self.n_candidates,
        )

    # ── LLM call ──────────────────────────────────────────────

    def _call_meta_llm(self, meta_prompt: str) -> str:
        """Call the meta-LLM with the optimization prompt."""
        # For models that support temperature we try to pass it; fall back
        # gracefully if the adapter doesn't accept kwargs.
        try:
            # OpenAI path: check if we can pass temperature directly
            from openai import OpenAI  # type: ignore
            if self._model_name.startswith("gpt") or self._model_name.startswith("o"):
                client = OpenAI()
                resp = client.chat.completions.create(
                    model=self._model_name,
                    messages=[{"role": "user", "content": meta_prompt}],
                    temperature=self.temperature,
                )
                return resp.choices[0].message.content or ""
        except (ImportError, Exception):
            pass

        try:
            import anthropic  # type: ignore
            if self._model_name.startswith("claude"):
                client = anthropic.Anthropic()
                msg = client.messages.create(
                    model=self._model_name,
                    max_tokens=2048,
                    messages=[{"role": "user", "content": meta_prompt}],
                )
                return msg.content[0].text
        except (ImportError, Exception):
            pass

        # Generic fallback: use the stored callable directly
        return self._model_fn(meta_prompt)

    # ── response parsing ───────────────────────────────────────

    def _parse_candidates(
        self, raw: str, original_template: str
    ) -> list[tuple[str, str]]:
        """
        Parse the meta-LLM response into (template, rationale) pairs.
        Falls back to hard-coded variations on parse failure.
        """
        # Strip possible markdown fences
        cleaned = re.sub(r"```(?:json)?\s*", "", raw).strip().rstrip("`")

        try:
            data = json.loads(cleaned)
            if isinstance(data, list):
                results = []
                for item in data[:self.n_candidates]:
                    if isinstance(item, dict) and "template" in item:
                        tmpl = item["template"].strip()
                        rationale = item.get("rationale", "LLM-generated variant")
                        if tmpl and tmpl != original_template:
                            results.append((tmpl, rationale))
                if results:
                    return results
        except (json.JSONDecodeError, TypeError):
            pass

        # Fallback: use deterministic variations seeded from the original
        if self.verbose:
            print("  [LLMOptimizer] JSON parse failed — using fallback variations.")
        return [
            (v.replace("{original}", original_template), f"fallback variation {i+1}")
            for i, v in enumerate(_FALLBACK_VARIATIONS[: self.n_candidates])
        ]
