"""
prompt_lab/optimizers/dspy_optimizer.py

DSPy-based optimizer bridge.

DSPy (https://github.com/stanfordnlp/dspy) compiles LLM pipelines using
automated prompt optimization (MIPRO, BootstrapFewShot, etc.).

This module wraps DSPy's optimizers so they plug into prompt-lab's
BaseOptimizer interface.  DSPy is an optional dependency:

    pip install dspy-ai

If DSPy is not installed, importing this module raises an ImportError with
a clear install message.

Architecture
------------
Because DSPy programs are structured around typed Signatures (not raw string
templates), we bridge between the two worlds:

1.  We parse the current prompt template to extract:
    - Input fields  ({{variable}} placeholders)
    - An implicit single output field named "output"

2.  We dynamically build a dspy.Signature class matching that spec.

3.  We wrap a dspy.Predict module and compile it with the chosen optimizer.

4.  After compilation, we reconstruct a plain-text template from the
    optimized few-shot demos DSPy injects, so the result integrates
    cleanly back into prompt-lab's versioning system.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Optional, Union

from .base import BaseOptimizer, OptimizationResult, extract_score
from ..prompt import Prompt
from ..evaluator import EvalReport, evaluate as pl_evaluate


# ─────────────────────────────────────────────────────────────
# Lazy DSPy import
# ─────────────────────────────────────────────────────────────

def _require_dspy():
    try:
        import dspy  # type: ignore
        return dspy
    except ImportError:
        raise ImportError(
            "DSPy is required for DSPyOptimizer.\n"
            "Install it with:  pip install dspy-ai"
        )


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────

def _extract_variables(template: str) -> List[str]:
    return list(dict.fromkeys(re.findall(r"\{\{(\w+)\}\}", template)))


def _build_signature(input_fields: List[str], output_field: str = "output"):
    """
    Dynamically construct a dspy.Signature class with the given fields.
    """
    dspy = _require_dspy()

    annotations: Dict[str, Any] = {}
    for f in input_fields:
        annotations[f] = dspy.InputField(desc=f"Input: {f}")
    annotations[output_field] = dspy.OutputField(desc="Generated output")

    sig_cls = type(
        "DynamicSignature",
        (dspy.Signature,),
        {"__annotations__": annotations},
    )
    return sig_cls


def _test_set_to_dspy_examples(test_set: List[Dict], input_fields: List[str]):
    """Convert prompt-lab test set items into dspy.Example objects."""
    dspy = _require_dspy()
    examples = []
    for item in test_set:
        inputs  = item.get("inputs", {})
        expected = item.get("expected", "")
        expected_str = (
            expected if isinstance(expected, str) else str(expected)
        )
        ex = dspy.Example(
            **{f: inputs.get(f, "") for f in input_fields},
            output=expected_str,
        ).with_inputs(*input_fields)
        examples.append(ex)
    return examples


def _reconstruct_template(compiled_module, original_template: str, input_fields: List[str]) -> str:
    """
    Extract demos from a compiled DSPy module and turn them back into a
    prompt-lab template string.

    The reconstructed template:
    - Preserves the original instruction text
    - Appends a "## Examples" block from DSPy's few-shot demos
    """
    try:
        demos = compiled_module.predict.demos  # type: ignore
    except AttributeError:
        return original_template  # No demos compiled — return as-is

    if not demos:
        return original_template

    lines = [original_template.strip(), "", "## Examples"]
    for i, demo in enumerate(demos, 1):
        lines.append(f"\n### Example {i}")
        for field in input_fields:
            val = getattr(demo, field, "")
            lines.append(f"**{field}**: {val}")
        output_val = getattr(demo, "output", "")
        lines.append(f"**output**: {output_val}")

    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────
# DSPy metric wrapper
# ─────────────────────────────────────────────────────────────

def _make_dspy_metric(matcher):
    """Wrap a prompt-lab matcher into a DSPy metric function."""
    def metric(example, prediction, trace=None):
        actual   = getattr(prediction, "output", "")
        expected = getattr(example, "output", "")
        return float(matcher(actual, expected))
    return metric


# ─────────────────────────────────────────────────────────────
# DSPyOptimizer
# ─────────────────────────────────────────────────────────────

class DSPyOptimizer(BaseOptimizer):
    """
    Optimize a prompt using DSPy's compiled few-shot bootstrapping.

    Supported methods
    -----------------
    ``"bootstrap"``   BootstrapFewShot — simple, reliable, few deps
    ``"mipro"``       MIPRO — more powerful, requires more calls
    ``"copro"``       COPRO — optimises instructions via coordinate ascent

    Parameters
    ----------
    model : str | callable
        Language model identifier (same as other optimizers; used to
        configure dspy.LM).
    metric : str
        prompt-lab metric name.  Mapped to a DSPy metric internally.
    dspy_method : str
        Which DSPy optimizer to use (``"bootstrap"``, ``"mipro"``, ``"copro"``).
    max_bootstrapped_demos : int
        For BootstrapFewShot: max number of few-shot demos to add.
    max_labeled_demos : int
        For BootstrapFewShot: max labeled demos from training set.
    dspy_lm_kwargs : dict, optional
        Extra kwargs forwarded to ``dspy.LM(model, **kwargs)``.
    eval_model : str | callable, optional
        Separate evaluation model (defaults to *model*).
    verbose : bool
    """

    def __init__(
        self,
        model: Union[str, Callable] = "gpt-4o",
        metric: str = "accuracy",
        dspy_method: str = "bootstrap",
        max_bootstrapped_demos: int = 3,
        max_labeled_demos: int = 4,
        dspy_lm_kwargs: Optional[Dict[str, Any]] = None,
        eval_model: Optional[Union[str, Callable]] = None,
        verbose: bool = False,
    ):
        # DSPy runs its own eval loop, so n_candidates/n_generations are
        # less relevant — we expose them for interface consistency.
        super().__init__(
            model=model,
            metric=metric,
            n_candidates=max_bootstrapped_demos,
            n_generations=1,
            eval_model=eval_model,
            verbose=verbose,
        )
        self.dspy_method = dspy_method
        self.max_bootstrapped_demos = max_bootstrapped_demos
        self.max_labeled_demos      = max_labeled_demos
        self.dspy_lm_kwargs         = dspy_lm_kwargs or {}

    @property
    def name(self) -> str:
        return f"dspy:{self.dspy_method}"

    def _generate_candidates(self, *args, **kwargs):
        # DSPy's optimization is handled in optimize() directly; this method
        # is not used by DSPyOptimizer.
        return []

    # ── main entry point ───────────────────────────────────────

    def optimize(self, prompt: Prompt, test_set=None, **kwargs) -> OptimizationResult:
        dspy = _require_dspy()
        from ..evaluator import evaluate as pl_evaluate, _default_matcher, _load_test_set

        ts = test_set or self.test_set
        if ts is None:
            raise ValueError("A test_set must be provided.")

        test_data = _load_test_set(ts)
        input_fields = _extract_variables(prompt.template)
        if not input_fields:
            raise ValueError(
                "DSPyOptimizer requires at least one {{variable}} in the prompt template."
            )

        # ── configure DSPy LM ──────────────────────────────────
        model_str = self.model if isinstance(self.model, str) else "custom"
        if isinstance(self.model, str):
            lm = dspy.LM(model=model_str, **self.dspy_lm_kwargs)
            dspy.configure(lm=lm)

        # ── baseline ───────────────────────────────────────────
        if self.verbose:
            print(f"[{self.name}] Evaluating baseline…")
        baseline_report = pl_evaluate(
            prompt, ts, model=self.eval_model or self.model,
            attach_to_prompt=True, verbose=False,
        )
        baseline_score = extract_score(baseline_report, self.metric)

        # ── build DSPy program ─────────────────────────────────
        sig_cls = _build_signature(input_fields)
        program = dspy.Predict(sig_cls)

        # ── build DSPy training set ────────────────────────────
        examples = _test_set_to_dspy_examples(test_data, input_fields)
        train_set = examples[: int(len(examples) * 0.8)] or examples
        metric_fn = _make_dspy_metric(_default_matcher)

        # ── choose optimizer ───────────────────────────────────
        method = self.dspy_method.lower()
        if method == "bootstrap":
            optimizer_cls = dspy.teleprompt.BootstrapFewShot
            opt_kwargs = {
                "metric": metric_fn,
                "max_bootstrapped_demos": self.max_bootstrapped_demos,
                "max_labeled_demos": self.max_labeled_demos,
            }
        elif method == "mipro":
            optimizer_cls = dspy.teleprompt.MIPROv2
            opt_kwargs = {"metric": metric_fn, "verbose": self.verbose}
        elif method == "copro":
            optimizer_cls = dspy.teleprompt.COPRO
            opt_kwargs = {"metric": metric_fn, "verbose": self.verbose}
        else:
            raise ValueError(f"Unknown dspy_method: '{method}'. Choose 'bootstrap', 'mipro', or 'copro'.")

        if self.verbose:
            print(f"[{self.name}] Running DSPy {method} optimizer on {len(train_set)} examples…")

        dspy_optimizer = optimizer_cls(**opt_kwargs)
        compiled = dspy_optimizer.compile(program, trainset=train_set)

        # ── reconstruct template ───────────────────────────────
        improved_template = _reconstruct_template(compiled, prompt.template, input_fields)

        # ── commit and evaluate ────────────────────────────────
        improved_prompt = prompt.commit(
            improved_template,
            commit_message=f"[dspy:{method}] compiled with {len(train_set)} examples",
        )
        improved_report = pl_evaluate(
            improved_prompt, ts, model=self.eval_model or self.model,
            attach_to_prompt=True, verbose=False,
        )
        improved_score = extract_score(improved_report, self.metric)

        from .base import CandidateResult
        cr = CandidateResult(
            template=improved_template,
            report=improved_report,
            score=improved_score,
            generation=1,
            provenance=f"dspy:{method} compiled",
        )

        best_prompt   = improved_prompt if improved_score >= baseline_score else prompt
        best_score    = max(improved_score, baseline_score)
        improvement   = best_score - baseline_score

        return OptimizationResult(
            original_prompt=prompt,
            best_prompt=best_prompt,
            best_score=best_score,
            baseline_score=baseline_score,
            improvement=improvement,
            metric=self.metric,
            method=self.name,
            generations=1,
            candidates=[cr],
            notes=f"DSPy {method} compiled {len(train_set)} training examples.",
        )
