"""
prompt_lab/optimizer.py
Top-level optimize() convenience function.
"""

from __future__ import annotations

from typing import Any, Callable, List, Optional, Union

from .prompt import Prompt
from .optimizers.base import OptimizationResult
from .optimizers.llm_optimizer import LLMOptimizer
from .optimizers.genetic import GeneticOptimizer


def optimize(
    prompt: Prompt,
    test_set,
    method: str = "llm",
    metric: str = "accuracy",
    model: Union[str, Callable] = "gpt-4o",
    n_candidates: int = 4,
    n_generations: int = 3,
    eval_model: Optional[Union[str, Callable]] = None,
    verbose: bool = False,
    **kwargs: Any,
) -> OptimizationResult:
    """
    Optimize *prompt* against *test_set* using the specified method.

    Parameters
    ----------
    prompt : Prompt
        The starting prompt.  A new version will be committed for each
        candidate tried, and the winner becomes the latest version.
    test_set : list | str | Path
        Ground-truth test set (same format as :func:`evaluate`).
    method : str
        Optimization strategy:

        ``"llm"``      — Use a language model to critique and rewrite the
                         prompt.  Fast, no extra dependencies, works for any
                         task type.  *(default)*

        ``"genetic"``  — Evolve the prompt through selection, crossover,
                         and mutation.  Better for broad search when you
                         have many starting hypotheses.

        ``"dspy"``     — Compile with DSPy (requires ``pip install dspy-ai``).
                         Best for structured extraction tasks with typed I/O.

    metric : str
        The metric to maximise.  One of: ``"accuracy"``, ``"f1"``,
        ``"precision"``, ``"recall"`` (higher is better) or
        ``"hallucination_rate"``, ``"avg_cost_usd"``, ``"avg_latency_s"``,
        ``"error_rate"`` (lower is better — automatically negated internally).

    model : str | callable
        Model used by the optimizer to generate or mutate candidates.

    n_candidates : int
        Number of candidate templates to generate per generation.

    n_generations : int
        Number of optimization rounds.

    eval_model : str | callable, optional
        Separate model used for evaluation.  Defaults to *model*.
        Common pattern: ``model="gpt-4o"`` for generation,
        ``eval_model="gpt-4o-mini"`` for cheaper eval.

    verbose : bool
        Print per-step progress.

    **kwargs
        Extra keyword arguments forwarded to the optimizer constructor
        (e.g. ``llm_mutation_prob=0`` to disable LLM mutations in genetic,
        or ``dspy_method="mipro"`` for DSPy).

    Returns
    -------
    OptimizationResult
        Contains the best prompt, all candidates, scores, and a summary.

    Examples
    --------
    >>> from prompt_lab import Prompt, evaluate, optimize
    >>> p = Prompt(name="extractor", template="Extract: {{text}}")
    >>> result = optimize(p, test_set="tests/data.json", method="llm",
    ...                   model="gpt-4o", metric="accuracy", n_generations=2)
    >>> print(result.summary())
    >>> print(result.best_prompt.version)
    """
    method = method.lower()

    if method == "llm":
        optimizer = LLMOptimizer(
            model=model,
            metric=metric,
            n_candidates=n_candidates,
            n_generations=n_generations,
            eval_model=eval_model,
            verbose=verbose,
            **{k: v for k, v in kwargs.items()
               if k in ("n_failures", "temperature")},
        )

    elif method == "genetic":
        optimizer = GeneticOptimizer(
            model=model,
            metric=metric,
            n_candidates=n_candidates,
            n_generations=n_generations,
            eval_model=eval_model,
            verbose=verbose,
            **{k: v for k, v in kwargs.items()
               if k in ("elite_fraction", "crossover_fraction",
                        "mutation_fraction", "llm_mutation_prob",
                        "seed", "initial_population")},
        )

    elif method in ("dspy", "dspy:bootstrap", "dspy:mipro", "dspy:copro"):
        from .optimizers.dspy_optimizer import DSPyOptimizer
        dspy_method = method.split(":", 1)[1] if ":" in method else kwargs.get("dspy_method", "bootstrap")
        optimizer = DSPyOptimizer(
            model=model,
            metric=metric,
            dspy_method=dspy_method,
            eval_model=eval_model,
            verbose=verbose,
            **{k: v for k, v in kwargs.items()
               if k in ("max_bootstrapped_demos", "max_labeled_demos",
                        "dspy_lm_kwargs")},
        )

    else:
        raise ValueError(
            f"Unknown method '{method}'. Choose 'llm', 'genetic', or 'dspy'."
        )

    return optimizer.optimize(prompt, test_set=test_set)
