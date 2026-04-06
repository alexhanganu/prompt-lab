"""
tests/test_ab_test.py
Comprehensive tests for the A/B testing module.
Covers: statistical helpers, MetricComparison, ABTestResult, ab_test().
No API keys required — all tests use mock models.
"""

from __future__ import annotations

import json
import os
import sys
import math

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from prompt_lab.prompt import Prompt
from prompt_lab.evaluator import _mock_adapter
from prompt_lab.ab_test import (
    ab_test,
    ABTestResult,
    MetricComparison,
    _mcnemar_exact_p,
    _paired_t_p,
    _binom_pmf,
    _comb,
    _significance_label,
    _effect_size_label,
    _compare_binary,
    _compare_continuous,
)
from prompt_lab.evaluator import SingleResult


# ─────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────

@pytest.fixture
def tmp_db(tmp_path):
    return str(tmp_path / "test.db")


@pytest.fixture
def test_set():
    return [
        {"inputs": {"text": "Alice met Bob in Paris."},
         "expected": {"entities": ["Alice", "Bob", "Paris"]}},
        {"inputs": {"text": "BRCA1 is linked to breast cancer."},
         "expected": {"entities": ["BRCA1", "breast cancer"]}},
        {"inputs": {"text": "Einstein was born in Ulm."},
         "expected": {"entities": ["Einstein", "Ulm"]}},
        {"inputs": {"text": "Tesla founded a company in California."},
         "expected": {"entities": ["Tesla", "California"]}},
        {"inputs": {"text": "Marie Curie discovered polonium."},
         "expected": {"entities": ["Marie Curie", "polonium"]}},
        {"inputs": {"text": "The Nile flows through Egypt."},
         "expected": {"entities": ["Nile", "Egypt"]}},
    ]


def make_prompt(name, template, db, commit_message="init"):
    return Prompt(name=name, template=template, db_path=db,
                  commit_message=commit_message)


def perfect_responses():
    return [
        '{"entities": ["Alice", "Bob", "Paris"]}',
        '{"entities": ["BRCA1", "breast cancer"]}',
        '{"entities": ["Einstein", "Ulm"]}',
        '{"entities": ["Tesla", "California"]}',
        '{"entities": ["Marie Curie", "polonium"]}',
        '{"entities": ["Nile", "Egypt"]}',
    ] * 10


def failing_responses():
    return ['{"entities": ["wrong"]}'] * 60


def partial_responses(n_correct: int, n_total: int = 6):
    """n_correct perfect followed by (n_total - n_correct) failures."""
    good = perfect_responses()[:n_correct]
    bad  = ['{"entities": ["wrong"]}'] * (n_total - n_correct)
    return good + bad


# ─────────────────────────────────────────────────────────────
# Statistical helper tests
# ─────────────────────────────────────────────────────────────

class TestBinomPMF:
    def test_known_values(self):
        assert _binom_pmf(10, 5, 0.5) == pytest.approx(0.24609375, rel=1e-6)
        assert _binom_pmf(1, 1, 0.5)  == pytest.approx(0.5)
        assert _binom_pmf(4, 0, 0.5)  == pytest.approx(0.0625)

    def test_extremes(self):
        assert _binom_pmf(5, 0, 0.0) == pytest.approx(1.0)
        assert _binom_pmf(5, 5, 1.0) == pytest.approx(1.0)
        assert _binom_pmf(5, 3, 0.0) == pytest.approx(0.0)

    def test_sums_to_one(self):
        n, p = 8, 0.3
        total = sum(_binom_pmf(n, k, p) for k in range(n + 1))
        assert total == pytest.approx(1.0, abs=1e-9)


class TestComb:
    def test_known_values(self):
        assert _comb(5, 2)  == pytest.approx(10.0)
        assert _comb(10, 3) == pytest.approx(120.0)
        assert _comb(0, 0)  == pytest.approx(1.0)
        assert _comb(5, 0)  == pytest.approx(1.0)
        assert _comb(5, 5)  == pytest.approx(1.0)

    def test_symmetry(self):
        assert _comb(8, 3) == _comb(8, 5)

    def test_invalid(self):
        assert _comb(3, 5) == 0.0
        assert _comb(3, -1) == 0.0


class TestMcNemarExactP:
    def test_no_discordant_pairs(self):
        # b=0, c=0 → p=1.0 (no evidence of difference)
        assert _mcnemar_exact_p(0, 0) == pytest.approx(1.0)

    def test_perfect_concordance_one_direction(self):
        # b=10, c=0 → A always wins when discordant → small p
        p = _mcnemar_exact_p(10, 0)
        assert p < 0.01

    def test_symmetric_is_not_significant(self):
        # b=5, c=5 → symmetric → p ~ 1.0
        p = _mcnemar_exact_p(5, 5)
        assert p > 0.9

    def test_asymmetric_is_significant(self):
        # b=1, c=10 → B wins most discordant pairs
        p = _mcnemar_exact_p(1, 10)
        assert p < 0.05

    def test_p_value_in_range(self):
        for b, c in [(0, 5), (3, 1), (8, 2), (0, 0)]:
            p = _mcnemar_exact_p(b, c)
            assert 0.0 <= p <= 1.0

    def test_symmetry(self):
        # p(b=2, c=8) == p(b=8, c=2) — two-sided
        assert _mcnemar_exact_p(2, 8) == pytest.approx(_mcnemar_exact_p(8, 2))

    def test_known_value(self):
        # b=0, c=6: exact p = 2 * (0.5^6) = 0.03125
        p = _mcnemar_exact_p(0, 6)
        assert p == pytest.approx(0.03125, rel=1e-6)


class TestPairedTP:
    def test_identical_diffs_zero_variance(self):
        # All differences identical and non-zero → no variance → p=0
        diffs = [1.0, 1.0, 1.0, 1.0, 1.0]
        p = _paired_t_p(diffs)
        assert p == pytest.approx(0.0, abs=1e-9)

    def test_all_zero_diffs(self):
        diffs = [0.0, 0.0, 0.0, 0.0]
        p = _paired_t_p(diffs)
        assert p == pytest.approx(1.0)

    def test_single_sample(self):
        assert _paired_t_p([1.5]) == pytest.approx(1.0)

    def test_large_consistent_difference(self):
        # Large, consistent positive difference → small p
        diffs = [1.0, 1.1, 0.9, 1.05, 0.95, 1.0, 1.1, 0.9]
        p = _paired_t_p(diffs)
        assert p < 0.01

    def test_noisy_small_difference(self):
        # Small mean difference buried in noise → large p
        diffs = [0.1, -0.2, 0.05, -0.1, 0.15, -0.05, 0.0, 0.1]
        p = _paired_t_p(diffs)
        assert p > 0.2

    def test_p_in_range(self):
        for diffs in [
            [1.0, -1.0, 1.0, -1.0],
            [0.5, 0.5, 0.5],
            [-2.0, -2.0, -2.0, -2.0],
        ]:
            p = _paired_t_p(diffs)
            assert 0.0 <= p <= 1.0


class TestSignificanceLabel:
    def test_highly_significant(self):
        assert "highly significant" in _significance_label(0.001)

    def test_significant(self):
        assert "significant" in _significance_label(0.03)
        assert "highly" not in _significance_label(0.03)

    def test_not_significant(self):
        assert "not significant" in _significance_label(0.5)

    def test_boundary_values(self):
        # p=0.05 is NOT significant (< 0.05 required)
        assert "not significant" in _significance_label(0.05)
        # p=0.049 is significant
        assert "significant" in _significance_label(0.049)


class TestEffectSizeLabel:
    def test_negligible(self):
        assert "negligible" in _effect_size_label(0.005, 1.0)

    def test_small(self):
        assert "small" in _effect_size_label(0.03, 1.0)

    def test_moderate(self):
        assert "moderate" in _effect_size_label(0.1, 1.0)

    def test_large(self):
        assert "large" in _effect_size_label(0.2, 1.0)

    def test_zero_baseline(self):
        assert _effect_size_label(0.1, 0.0) == "N/A"


# ─────────────────────────────────────────────────────────────
# Compare helpers
# ─────────────────────────────────────────────────────────────

def _make_results(passed_flags, latencies=None, costs=None):
    """Build a list of SingleResult from simple pass/fail flags."""
    results = []
    for i, p in enumerate(passed_flags):
        results.append(SingleResult(
            input={}, expected="x", actual="x" if p else "wrong",
            passed=bool(p),
            latency_s=latencies[i] if latencies else 0.1,
            cost_usd=costs[i] if costs else 0.001,
        ))
    return results


class TestCompareBinary:
    def test_a_wins_all(self):
        ra = _make_results([1, 1, 1, 1, 1, 1])
        rb = _make_results([0, 0, 0, 0, 0, 0])
        score_a, score_b, p, test = _compare_binary(ra, rb)
        assert score_a == pytest.approx(1.0)
        assert score_b == pytest.approx(0.0)
        assert p < 0.05
        assert test == "mcnemar"

    def test_b_wins_all(self):
        ra = _make_results([0, 0, 0, 0, 0, 0])
        rb = _make_results([1, 1, 1, 1, 1, 1])
        score_a, score_b, p, test = _compare_binary(ra, rb)
        assert score_b == pytest.approx(1.0)
        assert p < 0.05

    def test_tied(self):
        ra = _make_results([1, 1, 1, 0, 0, 0])
        rb = _make_results([1, 1, 1, 0, 0, 0])
        score_a, score_b, p, test = _compare_binary(ra, rb)
        assert score_a == score_b
        assert p == pytest.approx(1.0)

    def test_partial_difference(self):
        # A: 5/6 correct, B: 3/6 correct
        ra = _make_results([1, 1, 1, 1, 1, 0])
        rb = _make_results([1, 1, 1, 0, 0, 0])
        score_a, score_b, p, _ = _compare_binary(ra, rb)
        assert score_a > score_b


class TestCompareContinuous:
    def test_a_faster(self):
        ra = _make_results([1]*4, latencies=[0.1, 0.1, 0.1, 0.1])
        rb = _make_results([1]*4, latencies=[1.0, 1.0, 1.0, 1.0])
        mean_a, mean_b, p, test = _compare_continuous(ra, rb, lambda r: r.latency_s)
        assert mean_a < mean_b
        assert p < 0.01

    def test_equal_latency_not_significant(self):
        ra = _make_results([1]*4, latencies=[0.5, 0.5, 0.5, 0.5])
        rb = _make_results([1]*4, latencies=[0.5, 0.5, 0.5, 0.5])
        mean_a, mean_b, p, _ = _compare_continuous(ra, rb, lambda r: r.latency_s)
        assert mean_a == mean_b
        assert p == pytest.approx(1.0)


# ─────────────────────────────────────────────────────────────
# MetricComparison
# ─────────────────────────────────────────────────────────────

class TestMetricComparison:
    def _mc(self, score_a, score_b, p, higher=True):
        return MetricComparison(
            metric="accuracy",
            score_a=score_a,
            score_b=score_b,
            delta=score_b - score_a,
            p_value=p,
            test_used="mcnemar",
            significant=p < 0.05,
            higher_is_better=higher,
        )

    def test_winner_b_higher_is_better(self):
        mc = self._mc(0.7, 0.9, 0.01)
        assert mc.winner == "B"

    def test_winner_a_higher_is_better(self):
        mc = self._mc(0.9, 0.7, 0.01)
        assert mc.winner == "A"

    def test_winner_tie(self):
        mc = self._mc(0.8, 0.8, 1.0)
        assert mc.winner == "tie"

    def test_winner_lower_is_better(self):
        # Lower cost is better; B has lower cost → B wins
        mc = MetricComparison(
            metric="avg_cost_usd",
            score_a=0.02, score_b=0.01,
            delta=-0.01, p_value=0.01,
            test_used="paired_t",
            significant=True,
            higher_is_better=False,
        )
        assert mc.winner == "B"

    def test_significance_label(self):
        mc = self._mc(0.7, 0.9, 0.005)
        assert "highly significant" in mc.significance_label


# ─────────────────────────────────────────────────────────────
# ABTestResult
# ─────────────────────────────────────────────────────────────

class TestABTestResult:
    def _make_result(self, tmp_db, score_a=0.7, score_b=0.9, p=0.02):
        from prompt_lab.evaluator import EvalReport
        pa = make_prompt("p", "Template A {{text}}", tmp_db, "v1")
        pb = pa.commit("Template B {{text}}", "v2")
        ra = EvalReport(prompt_name="p", prompt_version="v1", model="mock")
        rb = EvalReport(prompt_name="p", prompt_version="v2", model="mock")
        mc = MetricComparison(
            metric="accuracy",
            score_a=score_a, score_b=score_b,
            delta=score_b - score_a,
            p_value=p,
            test_used="mcnemar",
            significant=p < 0.05,
            higher_is_better=True,
        )
        return ABTestResult(
            prompt_a=pa, prompt_b=pb,
            report_a=ra, report_b=rb,
            comparisons={"accuracy": mc},
            primary_metric="accuracy",
            model="mock",
        )

    def test_winner_when_significant(self, tmp_db):
        r = self._make_result(tmp_db, score_a=0.7, score_b=0.9, p=0.02)
        assert r.winner is not None
        assert r.winner.version == r.prompt_b.version

    def test_no_winner_when_not_significant(self, tmp_db):
        r = self._make_result(tmp_db, p=0.5)
        assert r.winner is None

    def test_winner_label_contains_version(self, tmp_db):
        r = self._make_result(tmp_db, p=0.02)
        assert r.prompt_b.version in r.winner_label

    def test_summary_contains_key_fields(self, tmp_db):
        r = self._make_result(tmp_db)
        s = r.summary()
        assert "accuracy" in s
        assert "mcnemar" in s
        assert "mock" in s

    def test_as_dict_structure(self, tmp_db):
        r = self._make_result(tmp_db)
        d = r.as_dict()
        assert "primary_metric" in d
        assert "winner" in d
        assert "comparisons" in d
        assert "accuracy" in d["comparisons"]
        assert "score_a" in d["comparisons"]["accuracy"]


# ─────────────────────────────────────────────────────────────
# ab_test() end-to-end
# ─────────────────────────────────────────────────────────────

class TestAbTestFunction:

    def test_b_wins_significantly(self, tmp_db):
        """
        B correct on all 6, A correct on none → 6 discordant pairs all in B's
        favour → p = 2*(0.5^6) = 0.03125 < 0.05 → significant.
        """
        pa = make_prompt("ab1", 'Extract: {{text}}\nReturn JSON: {"entities": [...]}', tmp_db)
        pb = pa.commit('Expert: {{text}}\nReturn JSON: {"entities": [...]}')

        ts = [
            {"inputs": {"text": f"Sample {i}."}, "expected": {"entities": [f"E{i}"]}}
            for i in range(6)
        ]
        responses_a = ['{"entities": ["wrong"]}'] * 6
        responses_b = [f'{{"entities": ["E{i}"]}}' for i in range(6)]

        result = ab_test(
            pa, pb, ts,
            model=_mock_adapter(responses_a + responses_b),
            primary_metric="accuracy",
            attach_to_prompts=False,
        )
        assert isinstance(result, ABTestResult)
        assert result.primary.score_a == pytest.approx(0.0)
        assert result.primary.score_b == pytest.approx(1.0)
        assert result.primary.p_value == pytest.approx(0.03125, rel=1e-5)
        assert result.winner is not None
        assert result.winner.version == pb.version

    def test_tie_no_winner(self, tmp_db, test_set):
        """Identical prompts evaluated with identical responses → tie, p=1."""
        pa = make_prompt("ab2", 'Extract: {{text}}\nReturn JSON: {"entities": [...]}', tmp_db)
        pb = pa.commit('Extract: {{text}}\nReturn JSON: {"entities": [...]}')

        responses = perfect_responses()[:6] * 2  # same for both
        result = ab_test(
            pa, pb, test_set,
            model=_mock_adapter(responses),
            attach_to_prompts=False,
        )
        assert result.primary.winner == "tie"
        assert result.winner is None

    def test_a_wins(self, tmp_db, test_set):
        """A has perfect accuracy, B fails — A should be declared winner."""
        pa = make_prompt("ab3", 'Extract: {{text}}\nReturn JSON: {"entities": [...]}', tmp_db)
        pb = pa.commit('Worse prompt: {{text}}')

        responses = perfect_responses()[:6] + failing_responses()[:6]
        result = ab_test(
            pa, pb, test_set,
            model=_mock_adapter(responses),
            attach_to_prompts=False,
        )
        assert result.primary.winner == "A"
        assert result.winner.version == pa.version

    def test_summary_output(self, tmp_db, test_set):
        pa = make_prompt("ab4", 'Extract: {{text}}\nReturn JSON: {"entities": [...]}', tmp_db)
        pb = pa.commit('Better: {{text}}\nReturn JSON: {"entities": [...]}')
        responses = partial_responses(2) + perfect_responses()[:6]
        result = ab_test(
            pa, pb, test_set,
            model=_mock_adapter(responses),
            attach_to_prompts=False,
        )
        s = result.summary()
        assert "PRIMARY METRIC" in s
        assert "accuracy" in s
        assert pa.version in s
        assert pb.version in s

    def test_secondary_metrics_included(self, tmp_db, test_set):
        pa = make_prompt("ab5", 'Extract: {{text}}\nReturn JSON: {"entities": [...]}', tmp_db)
        pb = pa.commit('Better: {{text}}\nReturn JSON: {"entities": [...]}')
        responses = perfect_responses()[:6] * 2
        result = ab_test(
            pa, pb, test_set,
            model=_mock_adapter(responses),
            metrics=["accuracy", "avg_latency_s", "avg_cost_usd"],
            attach_to_prompts=False,
        )
        assert "avg_latency_s" in result.comparisons
        assert "avg_cost_usd" in result.comparisons

    def test_attaches_metrics_to_prompts(self, tmp_db, test_set):
        pa = make_prompt("ab6", 'Extract: {{text}}\nReturn JSON: {"entities": [...]}', tmp_db)
        pb = pa.commit('Better: {{text}}\nReturn JSON: {"entities": [...]}')
        responses = perfect_responses()[:6] * 2
        ab_test(
            pa, pb, test_set,
            model=_mock_adapter(responses),
            attach_to_prompts=True,
        )
        # Metrics should have been persisted
        assert pa.metrics.get("accuracy") is not None
        assert pb.metrics.get("accuracy") is not None

    def test_hallucination_rate_comparison(self, tmp_db, test_set):
        """Prompt B returns extra keys — higher hallucination rate."""
        pa = make_prompt("ab7", 'Extract: {{text}}\nReturn JSON: {"entities": [...]}', tmp_db)
        pb = pa.commit('Alt: {{text}}')

        # A returns clean entities; B returns extra key "extra"
        clean = [
            '{"entities": ["Alice", "Bob", "Paris"]}',
            '{"entities": ["BRCA1", "breast cancer"]}',
            '{"entities": ["Einstein", "Ulm"]}',
            '{"entities": ["Tesla", "California"]}',
            '{"entities": ["Marie Curie", "polonium"]}',
            '{"entities": ["Nile", "Egypt"]}',
        ]
        hallucinated = [
            '{"entities": ["Alice"], "extra": "bad"}',
        ] * 6

        result = ab_test(
            pa, pb, test_set,
            model=_mock_adapter(clean + hallucinated),
            metrics=["accuracy", "hallucination_rate"],
            attach_to_prompts=False,
        )
        assert "hallucination_rate" in result.comparisons
        hr = result.comparisons["hallucination_rate"]
        assert hr.score_a == pytest.approx(0.0)   # A has no extra keys
        assert hr.score_b == pytest.approx(1.0)   # B always hallucinates

    def test_different_prompt_names(self, tmp_db, test_set):
        """A/B test works across prompts with different names."""
        pa = make_prompt("name_a", 'Extract A: {{text}}\nReturn JSON: {"entities": [...]}', tmp_db)
        pb = make_prompt("name_b", 'Extract B: {{text}}\nReturn JSON: {"entities": [...]}', tmp_db)
        responses = perfect_responses()[:6] * 2
        result = ab_test(
            pa, pb, test_set,
            model=_mock_adapter(responses),
            attach_to_prompts=False,
        )
        assert result.prompt_a.name == "name_a"
        assert result.prompt_b.name == "name_b"

    def test_as_dict_serialisable(self, tmp_db, test_set):
        pa = make_prompt("ab9", 'Extract: {{text}}\nReturn JSON: {"entities": [...]}', tmp_db)
        pb = pa.commit('Better: {{text}}\nReturn JSON: {"entities": [...]}')
        responses = perfect_responses()[:6] * 2
        result = ab_test(pa, pb, test_set, model=_mock_adapter(responses),
                         attach_to_prompts=False)
        d = result.as_dict()
        # Should be JSON-serialisable
        serialised = json.dumps(d)
        assert "accuracy" in serialised

    def test_verbose_does_not_raise(self, tmp_db, test_set, capsys):
        pa = make_prompt("abv", 'Extract: {{text}}\nReturn JSON: {"entities": [...]}', tmp_db)
        pb = pa.commit('Better: {{text}}\nReturn JSON: {"entities": [...]}')
        responses = perfect_responses()[:6] * 2
        ab_test(pa, pb, test_set, model=_mock_adapter(responses),
                verbose=True, attach_to_prompts=False)
        captured = capsys.readouterr()
        assert "PRIMARY METRIC" in captured.out

    def test_max_samples_respected(self, tmp_db, test_set):
        pa = make_prompt("abms", 'Extract: {{text}}\nReturn JSON: {"entities": [...]}', tmp_db)
        pb = pa.commit('Better: {{text}}\nReturn JSON: {"entities": [...]}')
        responses = perfect_responses()[:3] * 2   # only 3 per prompt needed
        result = ab_test(pa, pb, test_set, model=_mock_adapter(responses),
                         max_samples=3, attach_to_prompts=False)
        assert len(result.report_a.results) == 3
        assert len(result.report_b.results) == 3


# ─────────────────────────────────────────────────────────────
# Integration: optimize → ab_test workflow
# ─────────────────────────────────────────────────────────────

class TestOptimizeThenABTest:
    """Smoke test: full optimize → ab_test pipeline."""

    def test_pipeline(self, tmp_db, test_set):
        from prompt_lab.optimizers.genetic import GeneticOptimizer
        from prompt_lab.evaluator import _mock_adapter

        original = make_prompt(
            "pipeline",
            'Extract from {{text}}. Return JSON: {"entities": [...]}',
            tmp_db,
        )

        # Optimization mock: all evaluations return perfect scores
        opt_mock = _mock_adapter(perfect_responses() * 30)
        optimizer = GeneticOptimizer(
            model=opt_mock,
            n_candidates=2,
            n_generations=1,
            llm_mutation_prob=0.0,
            seed=0,
        )
        opt_result = optimizer.optimize(original, test_set=test_set)

        # A/B test original vs best
        ab_mock = _mock_adapter(
            partial_responses(3, 6) +   # original: 3/6
            perfect_responses()[:6]     # best: 6/6
        )
        ab_result = ab_test(
            original,
            opt_result.best_prompt,
            test_set,
            model=ab_mock,
            attach_to_prompts=False,
        )

        assert isinstance(ab_result, ABTestResult)
        # The optimized prompt scored higher
        assert ab_result.primary.score_b >= ab_result.primary.score_a
