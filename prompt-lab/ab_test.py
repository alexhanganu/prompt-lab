"""
prompt_lab/ab_test.py

Statistical A/B testing between two prompt versions.

Design
------
Both prompts are evaluated on the *same* test set in the same order, producing
paired samples.  This matters: pairing controls for test-case difficulty and
gives a much more sensitive test than unpaired comparison.

Statistical tests used
----------------------
- **McNemar's test**  for binary metrics (accuracy: pass/fail per sample).
  Exact two-sided test via the binomial distribution; no normal approximation.
  Appropriate for n < 25 discordant pairs where chi-squared would be unreliable.

- **Paired t-test**   for continuous metrics (latency, cost).
  Tests whether the mean difference across paired samples is zero.
  Falls back to a simple sign test if scipy is not installed.

Interpretation
--------------
  p < 0.05  →  "significant"   (reject H0: the two prompts perform equally)
  p < 0.01  →  "highly significant"
  p >= 0.05 →  "not significant" (cannot conclude one is better)

Note: statistical significance does not equal practical significance.
Always inspect the raw delta alongside the p-value.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from .prompt import Prompt
from .evaluator import EvalReport, SingleResult, evaluate
from .optimizers.base import extract_score, HIGHER_IS_BETTER, LOWER_IS_BETTER


# ─────────────────────────────────────────────────────────────
# Statistical helpers
# ─────────────────────────────────────────────────────────────

def _mcnemar_exact_p(b: int, c: int) -> float:
    """
    Exact two-sided McNemar p-value using the binomial distribution.

    b = cases where A passed, B failed
    c = cases where A failed, B passed

    H0: P(B=0|A=1) = P(B=1|A=0)  i.e. b/(b+c) = 0.5

    Under H0, min(b,c) ~ Binomial(b+c, 0.5).
    p-value = 2 * P(X <= min(b,c))   (two-sided, capped at 1.0)
    """
    n = b + c
    if n == 0:
        return 1.0  # no discordant pairs → no evidence of difference

    k = min(b, c)
    # P(X <= k) where X ~ Binomial(n, 0.5)
    p_one_tail = sum(_binom_pmf(n, i, 0.5) for i in range(k + 1))
    return min(1.0, 2.0 * p_one_tail)


def _binom_pmf(n: int, k: int, p: float) -> float:
    """Binomial PMF: P(X=k) for X~Bin(n,p)."""
    return _comb(n, k) * (p ** k) * ((1 - p) ** (n - k))


def _comb(n: int, k: int) -> float:
    """Binomial coefficient C(n,k)."""
    if k < 0 or k > n:
        return 0.0
    if k == 0 or k == n:
        return 1.0
    k = min(k, n - k)
    result = 1.0
    for i in range(k):
        result = result * (n - i) / (i + 1)
    return result


def _paired_t_p(diffs: List[float]) -> float:
    """
    Two-sided paired t-test p-value for a list of differences.
    Returns 1.0 if the test cannot be computed (n<2 or zero variance).
    Falls back to scipy if available for better accuracy with small n.
    """
    n = len(diffs)
    if n < 2:
        return 1.0

    mean_d = sum(diffs) / n
    var_d  = sum((x - mean_d) ** 2 for x in diffs) / (n - 1)
    if var_d == 0.0:
        return 1.0 if mean_d == 0.0 else 0.0

    t_stat = mean_d / math.sqrt(var_d / n)
    df     = n - 1

    # Try scipy first (more accurate CDF)
    try:
        from scipy import stats  # type: ignore
        p = float(stats.t.sf(abs(t_stat), df) * 2)
        return p
    except ImportError:
        pass

    # Pure-Python approximation of the t CDF via regularised incomplete beta
    return _t_pvalue_approx(t_stat, df)


def _t_pvalue_approx(t: float, df: int) -> float:
    """
    Approximate two-sided p-value for the t-distribution using the
    regularised incomplete beta function identity:
        p = I(df/(df+t²), df/2, 1/2)
    """
    t2 = t * t
    x  = df / (df + t2)
    p_one = _regularised_incomplete_beta(x, df / 2.0, 0.5) / 2.0
    return min(1.0, 2.0 * p_one)


def _regularised_incomplete_beta(x: float, a: float, b: float) -> float:
    """
    Continued-fraction approximation of the regularised incomplete beta
    function I_x(a,b).  Lentz's algorithm.
    Sufficient precision for p-value approximation (|error| < 1e-7).
    """
    if x < 0.0 or x > 1.0:
        raise ValueError("x must be in [0,1]")
    if x == 0.0:
        return 0.0
    if x == 1.0:
        return 1.0

    # Use the reflection formula for better convergence
    if x > (a + 1) / (a + b + 2):
        return 1.0 - _regularised_incomplete_beta(1 - x, b, a)

    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(math.log(x) * a + math.log(1 - x) * b - lbeta) / a

    # Lentz continued fraction
    f = 1.0; c = 1.0; d = 1.0 - (a + b) * x / (a + 1)
    if abs(d) < 1e-30: d = 1e-30
    d = 1.0 / d; f = d

    for m in range(1, 200):
        for s in (1, -1):
            if s == 1:
                nm = m * (b - m) * x / ((a + 2*m - 1) * (a + 2*m))
            else:
                nm = -(a + m) * (a + b + m) * x / ((a + 2*m) * (a + 2*m + 1))
            d = 1.0 + nm * d
            if abs(d) < 1e-30: d = 1e-30
            c = 1.0 + nm / c
            if abs(c) < 1e-30: c = 1e-30
            d = 1.0 / d
            delta = c * d
            f *= delta
            if abs(delta - 1.0) < 1e-8:
                break

    return front * (f - 1.0)


def _significance_label(p: float) -> str:
    if p < 0.01:
        return "highly significant (p<0.01)"
    if p < 0.05:
        return "significant (p<0.05)"
    return "not significant (p≥0.05)"


def _effect_size_label(delta: float, baseline: float) -> str:
    """Relative change as a percentage string."""
    if baseline == 0.0:
        return "N/A"
    pct = abs(delta / baseline) * 100
    if pct < 1:
        return f"{pct:.2f}% (negligible)"
    if pct < 5:
        return f"{pct:.1f}% (small)"
    if pct < 15:
        return f"{pct:.1f}% (moderate)"
    return f"{pct:.1f}% (large)"


# ─────────────────────────────────────────────────────────────
# Per-metric result
# ─────────────────────────────────────────────────────────────

@dataclass
class MetricComparison:
    """Statistical comparison for a single metric."""
    metric: str
    score_a: float              # Raw score for prompt A
    score_b: float              # Raw score for prompt B
    delta: float                # score_b - score_a  (positive = B better)
    p_value: float
    test_used: str              # "mcnemar" | "paired_t" | "sign_test"
    significant: bool           # p < 0.05
    higher_is_better: bool

    @property
    def winner(self) -> str:
        """'A', 'B', or 'tie'."""
        if abs(self.delta) < 1e-9:
            return "tie"
        b_is_better = (self.delta > 0) == self.higher_is_better
        return "B" if b_is_better else "A"

    @property
    def significance_label(self) -> str:
        return _significance_label(self.p_value)


# ─────────────────────────────────────────────────────────────
# Main result
# ─────────────────────────────────────────────────────────────

@dataclass
class ABTestResult:
    """Full result of an A/B test between two prompt versions."""
    prompt_a: Prompt
    prompt_b: Prompt
    report_a: EvalReport
    report_b: EvalReport
    comparisons: Dict[str, MetricComparison]
    primary_metric: str
    model: str

    # ── derived properties ─────────────────────────────────────

    @property
    def primary(self) -> MetricComparison:
        return self.comparisons[self.primary_metric]

    @property
    def winner(self) -> Optional[Prompt]:
        """The winning Prompt, or None if the difference is not significant."""
        mc = self.primary
        if not mc.significant:
            return None
        return self.prompt_b if mc.winner == "B" else self.prompt_a

    @property
    def winner_label(self) -> str:
        mc = self.primary
        if mc.winner == "tie":
            return "Tie"
        label = f"{mc.winner} ({self.prompt_b.version if mc.winner == 'B' else self.prompt_a.version})"
        if not mc.significant:
            label += " [not significant]"
        return label

    # ── display ────────────────────────────────────────────────

    def summary(self) -> str:
        sep  = "═" * 56
        sep2 = "─" * 56
        lines = [
            f"\n{sep}",
            f"  A/B Test Results",
            sep2,
            f"  Prompt A : {self.prompt_a.name} @ {self.prompt_a.version}",
            f"  Prompt B : {self.prompt_b.name} @ {self.prompt_b.version}",
            f"  Model    : {self.model}",
            f"  Samples  : {len(self.report_a.results)} per prompt",
            sep2,
        ]

        # Primary metric highlighted
        mc = self.primary
        direction = "▲" if mc.delta > 0 else ("▼" if mc.delta < 0 else "=")
        lines += [
            f"  PRIMARY METRIC: {self.primary_metric}",
            f"    A: {mc.score_a:.4f}   B: {mc.score_b:.4f}   "
            f"Δ: {direction}{abs(mc.delta):.4f}",
            f"    Test: {mc.test_used}   p={mc.p_value:.4f}   "
            f"{mc.significance_label}",
            f"    Winner: {self.winner_label}",
            sep2,
        ]

        # Secondary metrics table
        secondary = {k: v for k, v in self.comparisons.items()
                     if k != self.primary_metric}
        if secondary:
            lines.append("  SECONDARY METRICS")
            lines.append(f"  {'Metric':<22} {'A':>8} {'B':>8} {'Δ':>8} {'p':>7}  {'sig':>3}")
            lines.append(f"  {'─'*22} {'─'*8} {'─'*8} {'─'*8} {'─'*7}  {'─'*3}")
            for name, mc2 in secondary.items():
                sig = "✓" if mc2.significant else " "
                d = mc2.delta
                d_str = f"{'+'if d>=0 else ''}{d:.4f}"
                lines.append(
                    f"  {name:<22} {mc2.score_a:>8.4f} {mc2.score_b:>8.4f} "
                    f"{d_str:>8} {mc2.p_value:>7.4f}  {sig:>3}"
                )

        lines.append(sep)
        return "\n".join(lines)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "prompt_a": {"name": self.prompt_a.name, "version": self.prompt_a.version},
            "prompt_b": {"name": self.prompt_b.name, "version": self.prompt_b.version},
            "primary_metric": self.primary_metric,
            "winner": self.winner_label,
            "significant": self.primary.significant,
            "p_value": self.primary.p_value,
            "comparisons": {
                k: {
                    "score_a": v.score_a,
                    "score_b": v.score_b,
                    "delta": v.delta,
                    "p_value": v.p_value,
                    "significant": v.significant,
                    "winner": v.winner,
                }
                for k, v in self.comparisons.items()
            },
        }


# ─────────────────────────────────────────────────────────────
# Per-sample paired comparison
# ─────────────────────────────────────────────────────────────

def _compare_binary(
    results_a: List[SingleResult],
    results_b: List[SingleResult],
) -> Tuple[float, float, str]:
    """
    McNemar's test on pass/fail pairs.
    Returns (score_a, score_b, p_value, test_name).
    """
    n = min(len(results_a), len(results_b))
    b = sum(1 for i in range(n) if results_a[i].passed and not results_b[i].passed)
    c = sum(1 for i in range(n) if not results_a[i].passed and results_b[i].passed)
    score_a = sum(r.passed for r in results_a[:n]) / n
    score_b = sum(r.passed for r in results_b[:n]) / n
    p = _mcnemar_exact_p(b, c)
    return score_a, score_b, p, "mcnemar"


def _compare_continuous(
    results_a: List[SingleResult],
    results_b: List[SingleResult],
    extractor: Callable[[SingleResult], float],
) -> Tuple[float, float, float, str]:
    """
    Paired t-test on a continuous per-sample metric.
    Returns (mean_a, mean_b, p_value, test_name).
    """
    n = min(len(results_a), len(results_b))
    vals_a = [extractor(r) for r in results_a[:n]]
    vals_b = [extractor(r) for r in results_b[:n]]
    mean_a = sum(vals_a) / n if n else 0.0
    mean_b = sum(vals_b) / n if n else 0.0
    diffs  = [b - a for a, b in zip(vals_a, vals_b)]
    try:
        p = _paired_t_p(diffs)
        test = "paired_t"
    except Exception:
        # Sign test fallback
        pos = sum(1 for d in diffs if d > 0)
        p   = _mcnemar_exact_p(pos, n - pos)
        test = "sign_test"
    return mean_a, mean_b, p, test


# ─────────────────────────────────────────────────────────────
# Main ab_test() function
# ─────────────────────────────────────────────────────────────

def ab_test(
    prompt_a: Prompt,
    prompt_b: Prompt,
    test_set,
    model: Union[str, Callable] = "gpt-4o",
    primary_metric: str = "accuracy",
    metrics: Optional[List[str]] = None,
    matcher: Optional[Callable[[str, Any], bool]] = None,
    max_samples: Optional[int] = None,
    verbose: bool = False,
    attach_to_prompts: bool = True,
) -> ABTestResult:
    """
    Run a paired A/B test between two prompt versions.

    Both prompts are evaluated on the *same* test cases in the *same* order,
    giving paired samples.  Statistical significance is assessed via:
    - McNemar's exact test   for accuracy (binary pass/fail)
    - Paired t-test          for latency and cost (continuous)

    Parameters
    ----------
    prompt_a, prompt_b : Prompt
        The two prompts to compare.  They may be different versions of the
        same prompt name, or completely different prompts.
    test_set : list | str | Path
        Ground-truth test set (same format as :func:`evaluate`).
    model : str | callable
        Model used to generate responses for both prompts.
    primary_metric : str
        The metric used to declare a winner (default: ``"accuracy"``).
    metrics : list[str], optional
        Additional metrics to compare.  Defaults to
        ``["accuracy", "hallucination_rate", "avg_latency_s", "avg_cost_usd"]``.
    matcher : callable, optional
        Custom ``(actual, expected) -> bool`` for pass/fail scoring.
    max_samples : int, optional
        Truncate the test set.
    verbose : bool
        Print progress.
    attach_to_prompts : bool
        Persist A/B metrics to both prompt versions in the store.

    Returns
    -------
    ABTestResult
        Contains per-metric comparisons, p-values, and a formatted summary.

    Examples
    --------
    >>> result = ab_test(p_v1, p_v3, "data/test.json", model="gpt-4o")
    >>> print(result.summary())
    >>> if result.winner:
    ...     print(f"Deploy {result.winner.version}")
    """
    if verbose:
        print(f"[ab_test] Evaluating prompt A ({prompt_a.version})…")

    report_a = evaluate(
        prompt_a, test_set,
        model=model,
        matcher=matcher,
        max_samples=max_samples,
        verbose=False,
        attach_to_prompt=attach_to_prompts,
    )

    if verbose:
        print(f"[ab_test] Evaluating prompt B ({prompt_b.version})…")

    report_b = evaluate(
        prompt_b, test_set,
        model=model,
        matcher=matcher,
        max_samples=max_samples,
        verbose=False,
        attach_to_prompt=attach_to_prompts,
    )

    # Determine which metrics to compare
    default_metrics = ["accuracy", "hallucination_rate", "avg_latency_s", "avg_cost_usd"]
    all_metrics = list(dict.fromkeys(
        [primary_metric] + (metrics or default_metrics)
    ))

    # ── per-metric comparisons ─────────────────────────────────
    comparisons: Dict[str, MetricComparison] = {}

    for metric in all_metrics:
        higher = metric in HIGHER_IS_BETTER

        if metric == "accuracy":
            score_a, score_b, p, test = _compare_binary(
                report_a.results, report_b.results
            )
        elif metric == "avg_latency_s":
            score_a, score_b, p, test = _compare_continuous(
                report_a.results, report_b.results,
                lambda r: r.latency_s,
            )
        elif metric in ("avg_cost_usd", "cost"):
            score_a, score_b, p, test = _compare_continuous(
                report_a.results, report_b.results,
                lambda r: r.cost_usd,
            )
        elif metric == "hallucination_rate":
            # Treat as binary per-sample: does the response contain extra keys?
            def _hallucinated(r: SingleResult) -> bool:
                import json as _json
                try:
                    actual = _json.loads(r.actual)
                    expected = r.expected if isinstance(r.expected, dict) else _json.loads(r.expected)
                    return bool(set(actual.keys()) - set(expected.keys()))
                except Exception:
                    return False

            n = min(len(report_a.results), len(report_b.results))
            hall_a = [_hallucinated(r) for r in report_a.results[:n]]
            hall_b = [_hallucinated(r) for r in report_b.results[:n]]
            score_a = sum(hall_a) / n if n else 0.0
            score_b = sum(hall_b) / n if n else 0.0
            b_ = sum(1 for a, b in zip(hall_a, hall_b) if a and not b)
            c_ = sum(1 for a, b in zip(hall_a, hall_b) if not a and b)
            p  = _mcnemar_exact_p(b_, c_)
            test = "mcnemar"
        else:
            # Generic: pull from report metrics dict, use sign test
            metrics_a = report_a.as_metrics_dict()
            metrics_b = report_b.as_metrics_dict()
            if metric not in metrics_a:
                continue
            score_a = float(metrics_a[metric])
            score_b = float(metrics_b[metric])
            # No per-sample data for custom aggregate metrics → no significance test
            p    = 1.0
            test = "none"

        delta = score_b - score_a
        comparisons[metric] = MetricComparison(
            metric=metric,
            score_a=score_a,
            score_b=score_b,
            delta=delta,
            p_value=p,
            test_used=test,
            significant=(p < 0.05),
            higher_is_better=higher,
        )

    # Ensure primary metric is present
    if primary_metric not in comparisons:
        raise ValueError(
            f"Primary metric '{primary_metric}' could not be computed. "
            f"Available: {list(comparisons.keys())}"
        )

    from .evaluator import get_model_callable
    _, model_name = get_model_callable(model)

    result = ABTestResult(
        prompt_a=prompt_a,
        prompt_b=prompt_b,
        report_a=report_a,
        report_b=report_b,
        comparisons=comparisons,
        primary_metric=primary_metric,
        model=model_name,
    )

    if verbose:
        print(result.summary())

    return result
