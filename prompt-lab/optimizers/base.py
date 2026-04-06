"""
prompt_lab/optimizers/base.py
Abstract base class and shared data models for all optimizers.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Union

from ..prompt import Prompt
from ..evaluator import EvalReport


# ─────────────────────────────────────────────────────────────
# Shared result model
# ─────────────────────────────────────────────────────────────

@dataclass
class CandidateResult:
    """Evaluation outcome for a single candidate prompt."""
    template: str
    report: EvalReport
    score: float                        # Scalar derived from the chosen metric
    generation: int = 0                 # For genetic: which generation produced this
    provenance: str = ""                # Human-readable explanation of how it was made


@dataclass
class OptimizationResult:
    """
    Full trace of an optimization run.

    The winning prompt has already been committed to the store as a new
    version of the original prompt.
    """
    original_prompt: Prompt
    best_prompt: Prompt                 # New Prompt object at the winning version
    best_score: float
    baseline_score: float
    improvement: float                  # best_score - baseline_score
    metric: str
    method: str
    generations: int
    candidates: List[CandidateResult] = field(default_factory=list)
    notes: str = ""

    def summary(self) -> str:
        sep = "═" * 50
        direction = "▲" if self.improvement >= 0 else "▼"
        lines = [
            f"\n{sep}",
            f"  Optimization Complete — {self.method}",
            sep,
            f"  Metric          : {self.metric}",
            f"  Baseline score  : {self.baseline_score:.4f}",
            f"  Best score      : {self.best_score:.4f}",
            f"  Improvement     : {direction} {abs(self.improvement):.4f}",
            f"  Candidates tried: {len(self.candidates)}",
            f"  Generations     : {self.generations}",
            f"  Best version    : {self.best_prompt.version}",
            sep,
            "  Best template (truncated):",
            f"  {self.best_prompt.template[:200].strip()!r}",
            sep,
        ]
        if self.notes:
            lines.insert(-1, f"  Notes: {self.notes}")
        return "\n".join(lines)


# ─────────────────────────────────────────────────────────────
# Metric extractor
# ─────────────────────────────────────────────────────────────

HIGHER_IS_BETTER = {"accuracy", "f1", "precision", "recall", "score"}
LOWER_IS_BETTER  = {"hallucination_rate", "cost", "avg_cost_usd", "latency",
                    "avg_latency_s", "error_rate"}


def extract_score(report: EvalReport, metric: str) -> float:
    """Pull a scalar score from an EvalReport for a given metric name."""
    d = report.as_metrics_dict()
    if metric not in d:
        raise ValueError(
            f"Metric '{metric}' not available. "
            f"Available metrics: {list(d.keys())}"
        )
    raw = d[metric]
    # For lower-is-better metrics, negate so that optimizers always maximise
    if metric in LOWER_IS_BETTER:
        return -float(raw)
    return float(raw)


# ─────────────────────────────────────────────────────────────
# Abstract base
# ─────────────────────────────────────────────────────────────

class BaseOptimizer(ABC):
    """
    All optimizers share this interface.

    Subclasses implement ``_generate_candidates`` which produces a list of
    candidate template strings given the current best template and its
    evaluation report.  The base class handles the eval loop, scoring, and
    committing the winner.
    """

    def __init__(
        self,
        model: Union[str, Callable],
        metric: str = "accuracy",
        n_candidates: int = 4,
        n_generations: int = 3,
        test_set=None,
        eval_model: Optional[Union[str, Callable]] = None,
        verbose: bool = False,
    ):
        self.model = model              # Model used by the optimizer itself
        self.metric = metric
        self.n_candidates = n_candidates
        self.n_generations = n_generations
        self.test_set = test_set        # Can be overridden in optimize()
        self.eval_model = eval_model or model  # Model used for evaluation
        self.verbose = verbose

    # ── public API ─────────────────────────────────────────────

    def optimize(
        self,
        prompt: Prompt,
        test_set=None,
        **kwargs,
    ) -> OptimizationResult:
        """
        Run the optimization loop.

        Parameters
        ----------
        prompt : Prompt
            Starting point.  The winning candidate will be committed as a
            new version of this prompt.
        test_set : list | str | Path, optional
            Override the test set passed at construction time.
        """
        from ..evaluator import evaluate  # local import to avoid circular

        ts = test_set or self.test_set
        if ts is None:
            raise ValueError("A test_set must be provided either at construction or in optimize().")

        # ── baseline ───────────────────────────────────────────
        if self.verbose:
            print(f"[{self.name}] Evaluating baseline ({prompt.version})…")

        baseline_report = evaluate(
            prompt, ts,
            model=self.eval_model,
            attach_to_prompt=True,
            verbose=False,
        )
        baseline_score = extract_score(baseline_report, self.metric)

        all_candidates: List[CandidateResult] = []
        current_best_template = prompt.template
        current_best_score    = baseline_score
        current_best_report   = baseline_report

        # ── generational loop ──────────────────────────────────
        for gen in range(1, self.n_generations + 1):
            if self.verbose:
                print(f"\n[{self.name}] Generation {gen}/{self.n_generations} — "
                      f"current best {self.metric}={current_best_score:.4f}")

            candidates = self._generate_candidates(
                current_template=current_best_template,
                current_report=current_best_report,
                generation=gen,
                **kwargs,
            )

            for i, (cand_template, provenance) in enumerate(candidates, 1):
                if self.verbose:
                    print(f"  Candidate {i}/{len(candidates)}: {provenance[:60]}…")

                # Build a temporary Prompt for evaluation (not committed yet)
                cand_prompt = prompt.commit(
                    cand_template,
                    commit_message=f"[{self.name}] gen{gen} candidate {i}",
                )
                cand_report = evaluate(
                    cand_prompt, ts,
                    model=self.eval_model,
                    attach_to_prompt=True,
                    verbose=False,
                )
                score = extract_score(cand_report, self.metric)

                cr = CandidateResult(
                    template=cand_template,
                    report=cand_report,
                    score=score,
                    generation=gen,
                    provenance=provenance,
                )
                all_candidates.append(cr)

                if score > current_best_score:
                    current_best_score    = score
                    current_best_template = cand_template
                    current_best_report   = cand_report
                    if self.verbose:
                        print(f"  ✓ New best: {self.metric}={score:.4f}")

        # ── commit winner ──────────────────────────────────────
        # The best template was already committed during evaluation above;
        # find the matching candidate and return its Prompt.
        best_candidate = max(all_candidates, key=lambda c: c.score)
        # Locate the committed version by SHA
        from ..prompt import _sha
        best_sha = _sha(best_candidate.template)
        best_prompt = self._find_version_by_sha(prompt, best_sha) or prompt

        improvement = current_best_score - baseline_score

        return OptimizationResult(
            original_prompt=prompt,
            best_prompt=best_prompt,
            best_score=current_best_score,
            baseline_score=baseline_score,
            improvement=improvement,
            metric=self.metric,
            method=self.name,
            generations=self.n_generations,
            candidates=all_candidates,
        )

    # ── subclass interface ─────────────────────────────────────

    @property
    @abstractmethod
    def name(self) -> str:
        """Short display name for this optimizer (e.g. 'llm', 'genetic')."""

    @abstractmethod
    def _generate_candidates(
        self,
        current_template: str,
        current_report: EvalReport,
        generation: int,
        **kwargs,
    ) -> List[tuple[str, str]]:
        """
        Generate candidate templates for one generation.

        Returns
        -------
        list of (template_str, provenance_str)
        """

    # ── helpers ────────────────────────────────────────────────

    @staticmethod
    def _find_version_by_sha(prompt: Prompt, sha: str) -> Optional[Prompt]:
        versions = prompt._store.load_all(prompt.name)
        for pv in versions:
            if pv.sha == sha:
                p = object.__new__(Prompt)
                p._store = prompt._store
                p.name = prompt.name
                p._current = pv
                return p
        return None
