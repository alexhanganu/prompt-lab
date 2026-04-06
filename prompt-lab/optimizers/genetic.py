"""
prompt_lab/optimizers/genetic.py

Genetic algorithm optimizer for prompts.

Each "chromosome" is a prompt template.  Evolution proceeds via:
  - Selection   — keep the top-k candidates ("elites") from the current generation
  - Crossover   — splice together two parents at a sentence boundary
  - Mutation    — ask an LLM to perturb a single sentence/clause, OR apply
                  a deterministic mutation (add CoT cue, add format constraint, etc.)

This optimizer is especially useful when you want to explore the search space
broadly before committing to a direction, or when you have many initial
variants to compare.
"""

from __future__ import annotations

import random
import re
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from .base import BaseOptimizer
from ..evaluator import EvalReport, get_model_callable


# ─────────────────────────────────────────────────────────────
# Deterministic mutations (no LLM required)
# ─────────────────────────────────────────────────────────────

_COT_SUFFIXES = [
    "\n\nThink step by step before answering.",
    "\n\nReason through this carefully.",
    "\n\nWork through the problem methodically.",
]

_FORMAT_CONSTRAINTS = [
    "\n\nReturn ONLY valid JSON. No prose, no markdown.",
    "\n\nRespond in plain text. No bullet points.",
    "\n\nBe concise. Your response must not exceed 200 words.",
]

_PERSONA_PREFIXES = [
    "You are a world-class expert. ",
    "You are a careful, precise analyst. ",
    "You are a meticulous scientist. ",
]

_NEGATIVE_CONSTRAINTS = [
    "\n\nDo not hallucinate. If you are unsure, say 'unknown'.",
    "\n\nAvoid speculation. Only state what is directly supported by the input.",
    "\n\nDo not invent information that is not present in the provided text.",
]

_ALL_MUTATIONS = _COT_SUFFIXES + _FORMAT_CONSTRAINTS + _PERSONA_PREFIXES + _NEGATIVE_CONSTRAINTS


def _deterministic_mutations(template: str, n: int, rng: random.Random) -> list[str]:
    """Return up to *n* mutated templates using hard-coded rules."""
    mutations = []
    pool = _ALL_MUTATIONS[:]
    rng.shuffle(pool)
    for snippet in pool[:n]:
        if snippet.startswith("\n\n"):
            mutations.append(template + snippet)
        else:
            mutations.append(snippet + template)
    return mutations


def _crossover(parent_a: str, parent_b: str, rng: random.Random) -> str:
    """
    Single-point crossover at a sentence boundary.

    Split each parent into sentences; take the first half of A and the
    second half of B.  Falls back to simple concatenation if splitting
    produces fewer than 2 sentences.
    """
    def split_sentences(text: str) -> list[str]:
        # Naive sentence splitter that preserves newlines as boundaries too
        parts = re.split(r"(?<=[.!?\n])\s+", text.strip())
        return [p for p in parts if p.strip()]

    sents_a = split_sentences(parent_a)
    sents_b = split_sentences(parent_b)

    if len(sents_a) < 2 or len(sents_b) < 2:
        # Not enough structure — just concatenate with a separator
        return parent_a.strip() + "\n\n" + parent_b.strip()

    cut_a = rng.randint(1, len(sents_a) - 1)
    cut_b = rng.randint(1, len(sents_b) - 1)

    child = " ".join(sents_a[:cut_a] + sents_b[cut_b:])
    return child


# ─────────────────────────────────────────────────────────────
# Optional LLM-based mutation
# ─────────────────────────────────────────────────────────────

_LLM_MUTATION_PROMPT = """\
You are a prompt engineer. Slightly mutate the following prompt template to \
create a variation that might perform better.

Rules:
- Keep all template variables ({{{{variable}}}} syntax) intact
- Change only ONE thing: rephrase a single instruction, add a concrete \
  example, change the output format spec, or add a constraint
- Return ONLY the new template text with no explanation

Original template:
{template}
"""


def _llm_mutate(template: str, model_fn, model_name: str) -> Optional[str]:
    """Ask an LLM to produce one mutated template. Returns None on failure."""
    prompt = _LLM_MUTATION_PROMPT.format(template=template)
    try:
        result = model_fn(prompt)
        result = result.strip()
        if result and result != template:
            return result
    except Exception:
        pass
    return None


# ─────────────────────────────────────────────────────────────
# GeneticOptimizer
# ─────────────────────────────────────────────────────────────

class GeneticOptimizer(BaseOptimizer):
    """
    Evolve prompts using selection, crossover, and mutation.

    Parameters
    ----------
    model : str | callable
        Model used for LLM-based mutations (and for evaluation if
        ``eval_model`` is not set).
    metric : str
        Optimization target (default: ``"accuracy"``).
    n_candidates : int
        Population size per generation (total candidates evaluated).
    n_generations : int
        Number of evolutionary generations.
    elite_fraction : float
        Fraction of top candidates carried forward unchanged (elitism).
    crossover_fraction : float
        Fraction of the new population produced by crossover.
    mutation_fraction : float
        Fraction produced by mutation (LLM or deterministic).
    llm_mutation_prob : float
        Probability [0,1] of using LLM mutation vs deterministic mutation.
        Set to 0 to disable LLM mutations entirely (useful for offline testing).
    seed : int, optional
        Random seed for reproducibility.
    initial_population : list[str], optional
        Seed the first generation with these templates in addition to the
        original.  Useful when you already have a few hand-crafted variants.
    eval_model : str | callable, optional
        Separate model for evaluation.
    verbose : bool
        Print per-generation progress.
    """

    def __init__(
        self,
        model: Union[str, Callable] = "gpt-4o",
        metric: str = "accuracy",
        n_candidates: int = 6,
        n_generations: int = 3,
        elite_fraction: float = 0.3,
        crossover_fraction: float = 0.4,
        mutation_fraction: float = 0.3,
        llm_mutation_prob: float = 0.5,
        seed: Optional[int] = None,
        initial_population: Optional[List[str]] = None,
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
        self.elite_fraction    = elite_fraction
        self.crossover_fraction = crossover_fraction
        self.mutation_fraction  = mutation_fraction
        self.llm_mutation_prob  = llm_mutation_prob
        self.initial_population = initial_population or []
        self._rng = random.Random(seed)
        self._model_fn, self._model_name = get_model_callable(model)

        # Internal state: the scored population from the previous generation
        # list of (template, score) — populated during optimize()
        self._population: List[Tuple[str, float]] = []

    @property
    def name(self) -> str:
        return "genetic"

    # ── BaseOptimizer hook ─────────────────────────────────────

    def _generate_candidates(
        self,
        current_template: str,
        current_report: EvalReport,
        generation: int,
        **kwargs,
    ) -> list[tuple[str, str]]:
        """
        Produce the next generation's population.

        On generation 1: bootstrap with the initial_population (if any) plus
        deterministic mutations of the original.
        On subsequent generations: apply genetic operators to the
        scored population from the previous round.
        """
        n = self.n_candidates

        if generation == 1:
            return self._bootstrap(current_template, n)

        # Use scored population from previous generation
        return self._evolve(n)

    # ── bootstrap (gen 1) ──────────────────────────────────────

    def _bootstrap(self, template: str, n: int) -> list[tuple[str, str]]:
        candidates = []

        # 1. Seed with provided initial_population
        for t in self.initial_population:
            if t != template:
                candidates.append((t, "initial_population seed"))
            if len(candidates) >= n:
                break

        # 2. Fill remaining slots with deterministic mutations
        remaining = n - len(candidates)
        if remaining > 0:
            for t in _deterministic_mutations(template, remaining, self._rng):
                candidates.append((t, "deterministic mutation (bootstrap)"))

        return candidates[:n]

    # ── evolution (gen > 1) ────────────────────────────────────

    def _evolve(self, n: int) -> list[tuple[str, str]]:
        if not self._population:
            return []

        # Sort population by score descending
        sorted_pop = sorted(self._population, key=lambda x: x[1], reverse=True)
        templates  = [t for t, _ in sorted_pop]

        n_elite    = max(1, round(n * self.elite_fraction))
        n_cross    = max(0, round(n * self.crossover_fraction))
        n_mutate   = max(0, n - n_elite - n_cross)

        candidates = []

        # Elites (pass through unchanged)
        for t in templates[:n_elite]:
            candidates.append((t, "elite (carried forward)"))

        # Crossover
        for _ in range(n_cross):
            if len(templates) < 2:
                break
            pa, pb = self._rng.sample(templates[:max(2, n_elite * 2)], 2)
            child = _crossover(pa, pb, self._rng)
            if child not in [c[0] for c in candidates]:
                candidates.append((child, f"crossover({templates.index(pa)+1}×{templates.index(pb)+1})"))

        # Mutations
        for _ in range(n_mutate):
            parent = self._rng.choice(templates[:max(1, n_elite)])
            if self._rng.random() < self.llm_mutation_prob:
                mutated = _llm_mutate(parent, self._model_fn, self._model_name)
                if mutated:
                    candidates.append((mutated, "LLM mutation"))
                    continue
            # Deterministic fallback
            dm = _deterministic_mutations(parent, 1, self._rng)
            if dm:
                candidates.append((dm[0], "deterministic mutation"))

        return candidates[:n]

    # ── override optimize() to update _population after each gen ──

    def optimize(self, prompt, test_set=None, **kwargs):
        """
        Wrap the base optimize() to keep ``_population`` updated between
        generations so the genetic operators have scored parents to work with.
        """
        from ..evaluator import evaluate
        from .base import extract_score, CandidateResult, OptimizationResult

        ts = test_set or self.test_set
        if ts is None:
            raise ValueError("A test_set must be provided.")

        # Baseline
        if self.verbose:
            print(f"[{self.name}] Evaluating baseline ({prompt.version})…")
        baseline_report = evaluate(prompt, ts, model=self.eval_model,
                                   attach_to_prompt=True, verbose=False)
        baseline_score = extract_score(baseline_report, self.metric)

        # Seed population with the original template
        self._population = [(prompt.template, baseline_score)]

        all_candidates: List[CandidateResult] = []
        current_best_template = prompt.template
        current_best_score    = baseline_score
        current_best_report   = baseline_report

        for gen in range(1, self.n_generations + 1):
            if self.verbose:
                print(f"\n[{self.name}] Generation {gen}/{self.n_generations} — "
                      f"pop={len(self._population)}  best={current_best_score:.4f}")

            candidates = self._generate_candidates(
                current_template=current_best_template,
                current_report=current_best_report,
                generation=gen,
            )

            gen_population: List[Tuple[str, float]] = list(self._population)

            for i, (cand_template, provenance) in enumerate(candidates, 1):
                if self.verbose:
                    print(f"  [{i}/{len(candidates)}] {provenance[:60]}")

                cand_prompt = prompt.commit(
                    cand_template,
                    commit_message=f"[{self.name}] gen{gen} candidate {i}",
                )
                cand_report = evaluate(cand_prompt, ts, model=self.eval_model,
                                       attach_to_prompt=True, verbose=False)
                score = extract_score(cand_report, self.metric)

                cr = CandidateResult(
                    template=cand_template,
                    report=cand_report,
                    score=score,
                    generation=gen,
                    provenance=provenance,
                )
                all_candidates.append(cr)
                gen_population.append((cand_template, score))

                if score > current_best_score:
                    current_best_score    = score
                    current_best_template = cand_template
                    current_best_report   = cand_report
                    if self.verbose:
                        print(f"  ✓ New best: {score:.4f}")

            # Update population for next generation (keep best n_candidates)
            self._population = sorted(
                gen_population, key=lambda x: x[1], reverse=True
            )[: self.n_candidates]

        best_candidate = max(all_candidates, key=lambda c: c.score) if all_candidates else None
        if best_candidate:
            from ..prompt import _sha
            best_sha = _sha(best_candidate.template)
            best_prompt = self._find_version_by_sha(prompt, best_sha) or prompt
        else:
            best_prompt = prompt

        return OptimizationResult(
            original_prompt=prompt,
            best_prompt=best_prompt,
            best_score=current_best_score,
            baseline_score=baseline_score,
            improvement=current_best_score - baseline_score,
            metric=self.metric,
            method=self.name,
            generations=self.n_generations,
            candidates=all_candidates,
        )
