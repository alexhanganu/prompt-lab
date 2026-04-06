"""
tests/test_optimizer.py
Comprehensive tests for all three optimizers.
All tests use mock models — no API keys required.
"""

from __future__ import annotations

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from prompt_lab.prompt import Prompt
from prompt_lab.evaluator import _mock_adapter, evaluate
from prompt_lab.optimizer import optimize
from prompt_lab.optimizers.base import (
    BaseOptimizer,
    OptimizationResult,
    CandidateResult,
    extract_score,
    HIGHER_IS_BETTER,
    LOWER_IS_BETTER,
)
from prompt_lab.optimizers.llm_optimizer import LLMOptimizer, _FALLBACK_VARIATIONS
from prompt_lab.optimizers.genetic import (
    GeneticOptimizer,
    _crossover,
    _deterministic_mutations,
)
import random


# ─────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────

@pytest.fixture
def tmp_db(tmp_path):
    return str(tmp_path / "test.db")


@pytest.fixture
def base_prompt(tmp_db):
    return Prompt(
        name="extractor",
        template='Extract entities from: {{text}}\nReturn JSON: {"entities": [...]}',
        commit_message="initial",
        db_path=tmp_db,
    )


@pytest.fixture
def test_set():
    return [
        {
            "inputs": {"text": "Alice met Bob in Paris."},
            "expected": {"entities": ["Alice", "Bob", "Paris"]},
        },
        {
            "inputs": {"text": "BRCA1 is linked to breast cancer."},
            "expected": {"entities": ["BRCA1", "breast cancer"]},
        },
        {
            "inputs": {"text": "Einstein was born in Ulm."},
            "expected": {"entities": ["Einstein", "Ulm"]},
        },
    ]


def perfect_mock():
    """Mock that always returns a passing response."""
    responses = [
        '{"entities": ["Alice", "Bob", "Paris"]}',
        '{"entities": ["BRCA1", "breast cancer"]}',
        '{"entities": ["Einstein", "Ulm"]}',
    ] * 20  # plenty for multi-generation runs
    return _mock_adapter(responses)


def failing_mock():
    """Mock that always returns a wrong response."""
    return _mock_adapter(['{"entities": ["wrong"]}'] * 60)


def improving_mock(n_perfect_after: int = 2):
    """
    Returns wrong answers for first n_perfect_after*3 calls, then perfect.
    Simulates an improving prompt.
    """
    bad  = ['{"entities": ["wrong"]}'] * (n_perfect_after * 3)
    good = [
        '{"entities": ["Alice", "Bob", "Paris"]}',
        '{"entities": ["BRCA1", "breast cancer"]}',
        '{"entities": ["Einstein", "Ulm"]}',
    ] * 20
    return _mock_adapter(bad + good)


# ─────────────────────────────────────────────────────────────
# extract_score tests
# ─────────────────────────────────────────────────────────────

class TestExtractScore:
    def test_higher_is_better_metrics(self, base_prompt, test_set):
        report = evaluate(base_prompt, test_set, model=perfect_mock(), attach_to_prompt=False)
        score = extract_score(report, "accuracy")
        assert score == pytest.approx(1.0)

    def test_lower_is_better_negated(self, base_prompt, test_set):
        report = evaluate(base_prompt, test_set, model=failing_mock(), attach_to_prompt=False)
        # error_rate is lower-is-better → should be negated (0 or negative)
        score = extract_score(report, "error_rate")
        assert score <= 0.0

    def test_unknown_metric_raises(self, base_prompt, test_set):
        report = evaluate(base_prompt, test_set, model=perfect_mock(), attach_to_prompt=False)
        with pytest.raises(ValueError, match="Metric 'nonexistent'"):
            extract_score(report, "nonexistent")

    def test_cost_is_negated(self, base_prompt, test_set):
        report = evaluate(base_prompt, test_set, model=perfect_mock(), attach_to_prompt=False)
        score = extract_score(report, "avg_cost_usd")
        assert score <= 0.0


# ─────────────────────────────────────────────────────────────
# OptimizationResult tests
# ─────────────────────────────────────────────────────────────

class TestOptimizationResult:
    def _make_result(self, tmp_db):
        p = Prompt(name="res_test", template="Hello {{x}}", db_path=tmp_db)
        return OptimizationResult(
            original_prompt=p,
            best_prompt=p,
            best_score=0.9,
            baseline_score=0.7,
            improvement=0.2,
            metric="accuracy",
            method="llm",
            generations=2,
            candidates=[],
        )

    def test_summary_contains_key_fields(self, tmp_db):
        r = self._make_result(tmp_db)
        s = r.summary()
        assert "accuracy" in s
        assert "llm" in s
        assert "0.9000" in s
        assert "0.7000" in s

    def test_improvement_shown(self, tmp_db):
        r = self._make_result(tmp_db)
        assert "▲" in r.summary()

    def test_regression_shown(self, tmp_db):
        p = Prompt(name="reg_test", template="Hi {{x}}", db_path=tmp_db)
        r = OptimizationResult(
            original_prompt=p, best_prompt=p,
            best_score=0.5, baseline_score=0.7, improvement=-0.2,
            metric="accuracy", method="genetic", generations=1, candidates=[],
        )
        assert "▼" in r.summary()


# ─────────────────────────────────────────────────────────────
# Genetic building blocks
# ─────────────────────────────────────────────────────────────

class TestGeneticBuildingBlocks:
    def test_crossover_produces_content(self):
        rng = random.Random(42)
        a = "Extract names from text. Return a JSON list. Be precise."
        b = "You are an expert. Find all entities. Output valid JSON only."
        child = _crossover(a, b, rng)
        assert len(child) > 0
        assert child != a
        assert child != b

    def test_crossover_short_parents(self):
        rng = random.Random(1)
        a = "Extract names."
        b = "Find entities."
        child = _crossover(a, b, rng)
        # Falls back to concatenation
        assert "Extract names" in child or "Find entities" in child

    def test_deterministic_mutations_returns_n(self):
        rng = random.Random(0)
        template = "Summarize: {{text}}"
        mutations = _deterministic_mutations(template, 3, rng)
        assert len(mutations) == 3
        for m in mutations:
            assert "{{text}}" in m  # variable preserved
            assert m != template    # actually mutated

    def test_deterministic_mutations_preserves_variables(self):
        rng = random.Random(7)
        template = "Process {{input}} and {{context}}."
        mutations = _deterministic_mutations(template, 4, rng)
        for m in mutations:
            assert "{{input}}" in m
            assert "{{context}}" in m


# ─────────────────────────────────────────────────────────────
# LLMOptimizer tests
# ─────────────────────────────────────────────────────────────

class TestLLMOptimizer:
    def _make_llm_mock(self, n_gens: int, n_cands: int):
        """
        Mock that returns:
        - For evaluation calls: perfect JSON answers
        - For meta-LLM calls: a valid JSON array of candidate templates
        """
        # The meta-LLM returns candidate JSON
        cands_json = json.dumps([
            {
                "template": f'You are an expert. Extract entities from: {{{{text}}}}\nAttempt {i}\nReturn JSON: {{"entities": [...]}}',
                "rationale": f"variant {i}",
            }
            for i in range(1, n_cands + 2)
        ])

        # Interleave: first 3 calls are eval (per test sample), then 1 meta call, repeat
        # We use a stateful counter
        eval_responses = [
            '{"entities": ["Alice", "Bob", "Paris"]}',
            '{"entities": ["BRCA1", "breast cancer"]}',
            '{"entities": ["Einstein", "Ulm"]}',
        ]

        responses = []
        # baseline eval (3 samples)
        responses.extend(eval_responses)
        # each generation: meta call + n_cands * 3 eval calls
        for _ in range(n_gens):
            responses.append(cands_json)             # meta-LLM
            for _c in range(n_cands):
                responses.extend(eval_responses)     # eval per candidate
        return _mock_adapter(responses)

    def test_llm_optimizer_runs(self, base_prompt, test_set, tmp_db):
        mock = self._make_llm_mock(n_gens=1, n_cands=2)
        opt = LLMOptimizer(
            model=mock,
            metric="accuracy",
            n_candidates=2,
            n_generations=1,
            verbose=False,
        )
        result = opt.optimize(base_prompt, test_set=test_set)
        assert isinstance(result, OptimizationResult)
        assert result.method == "llm"
        assert len(result.candidates) > 0

    def test_llm_optimizer_commits_versions(self, base_prompt, test_set):
        mock = self._make_llm_mock(n_gens=1, n_cands=2)
        opt = LLMOptimizer(model=mock, n_candidates=2, n_generations=1)
        result = opt.optimize(base_prompt, test_set=test_set)
        # At least one new version should have been committed
        history = base_prompt._store.load_all(base_prompt.name)
        assert len(history) > 1

    def test_llm_optimizer_fallback_on_bad_json(self, base_prompt, test_set):
        """If the meta-LLM returns garbage, fallback variations are used."""
        # First call (baseline eval), then garbage meta response, then evals
        eval_responses = [
            '{"entities": ["Alice", "Bob", "Paris"]}',
            '{"entities": ["BRCA1", "breast cancer"]}',
            '{"entities": ["Einstein", "Ulm"]}',
        ]
        responses = eval_responses  # baseline
        responses += ["THIS IS NOT JSON AT ALL!!!"]  # meta call
        responses += eval_responses * 4  # evals for fallback candidates

        mock = _mock_adapter(responses)
        opt = LLMOptimizer(model=mock, n_candidates=2, n_generations=1, verbose=False)
        result = opt.optimize(base_prompt, test_set=test_set)
        # Should still complete without raising
        assert isinstance(result, OptimizationResult)

    def test_meta_prompt_contains_template(self, base_prompt, test_set):
        """The meta-prompt should contain the current template."""
        from prompt_lab.evaluator import evaluate
        report = evaluate(base_prompt, test_set, model=perfect_mock(), attach_to_prompt=False)
        opt = LLMOptimizer(model="mock", n_candidates=2)
        meta = opt._build_meta_prompt(base_prompt.template, report)
        assert "Extract entities" in meta
        assert "{{text}}" in meta

    def test_meta_prompt_includes_failures(self, base_prompt, test_set):
        report = evaluate(base_prompt, test_set, model=failing_mock(), attach_to_prompt=False)
        opt = LLMOptimizer(model="mock", n_candidates=2)
        meta = opt._build_meta_prompt(base_prompt.template, report)
        # Should include failure cases
        assert "Case" in meta or "No failures" in meta

    def test_parse_candidates_valid_json(self, base_prompt):
        opt = LLMOptimizer(model="mock", n_candidates=3)
        raw = json.dumps([
            {"template": "New template {{text}} v1", "rationale": "r1"},
            {"template": "New template {{text}} v2", "rationale": "r2"},
            {"template": "New template {{text}} v3", "rationale": "r3"},
        ])
        result = opt._parse_candidates(raw, base_prompt.template)
        assert len(result) == 3
        assert all(isinstance(t, str) for t, _ in result)

    def test_parse_candidates_strips_fences(self, base_prompt):
        opt = LLMOptimizer(model="mock", n_candidates=2)
        raw = '```json\n[{"template": "Test {{text}}", "rationale": "ok"}]\n```'
        result = opt._parse_candidates(raw, base_prompt.template)
        assert len(result) >= 1


# ─────────────────────────────────────────────────────────────
# GeneticOptimizer tests
# ─────────────────────────────────────────────────────────────

class TestGeneticOptimizer:
    def _eval_mock(self):
        """Stateless perfect mock for evaluation."""
        return _mock_adapter([
            '{"entities": ["Alice", "Bob", "Paris"]}',
            '{"entities": ["BRCA1", "breast cancer"]}',
            '{"entities": ["Einstein", "Ulm"]}',
        ] * 50)

    def test_genetic_bootstrap_generation(self, base_prompt, test_set):
        opt = GeneticOptimizer(
            model=self._eval_mock(),
            metric="accuracy",
            n_candidates=3,
            n_generations=1,
            llm_mutation_prob=0.0,  # disable LLM mutations
            seed=42,
        )
        result = opt.optimize(base_prompt, test_set=test_set)
        assert isinstance(result, OptimizationResult)
        assert result.method == "genetic"
        assert len(result.candidates) > 0

    def test_genetic_multi_generation(self, base_prompt, test_set):
        opt = GeneticOptimizer(
            model=self._eval_mock(),
            n_candidates=3,
            n_generations=2,
            llm_mutation_prob=0.0,
            seed=1,
        )
        result = opt.optimize(base_prompt, test_set=test_set)
        # Should have candidates from 2 generations
        gens = {c.generation for c in result.candidates}
        assert len(gens) == 2

    def test_genetic_initial_population(self, base_prompt, test_set):
        seeds = [
            "Expert extractor: {{text}} → JSON entities list",
            "Step by step: find all entities in {{text}}",
        ]
        opt = GeneticOptimizer(
            model=self._eval_mock(),
            n_candidates=4,
            n_generations=1,
            llm_mutation_prob=0.0,
            initial_population=seeds,
            seed=0,
        )
        result = opt.optimize(base_prompt, test_set=test_set)
        # At least some candidates should come from the seed population
        seed_provenances = [c for c in result.candidates if "initial_population" in c.provenance]
        assert len(seed_provenances) > 0

    def test_genetic_variable_preservation(self, base_prompt, test_set):
        opt = GeneticOptimizer(
            model=self._eval_mock(),
            n_candidates=4,
            n_generations=1,
            llm_mutation_prob=0.0,
            seed=5,
        )
        result = opt.optimize(base_prompt, test_set=test_set)
        for c in result.candidates:
            assert "{{text}}" in c.template, (
                f"Template lost variable {{text}}:\n{c.template}"
            )

    def test_genetic_population_shrinks_correctly(self, base_prompt, test_set):
        """_population should never exceed n_candidates after each generation."""
        opt = GeneticOptimizer(
            model=self._eval_mock(),
            n_candidates=3,
            n_generations=2,
            llm_mutation_prob=0.0,
            seed=99,
        )
        opt.optimize(base_prompt, test_set=test_set)
        assert len(opt._population) <= 3

    def test_genetic_elitism(self):
        """The best template from gen N must appear in gen N+1's population."""
        rng = random.Random(42)
        templates_and_scores = [
            ("Template A {{x}}", 0.9),
            ("Template B {{x}}", 0.5),
            ("Template C {{x}}", 0.3),
        ]
        opt = GeneticOptimizer(
            model="mock",
            n_candidates=3,
            n_generations=1,
            elite_fraction=0.33,
            llm_mutation_prob=0.0,
            seed=42,
        )
        opt._population = templates_and_scores
        opt._rng = rng
        evolutions = opt._evolve(3)
        # "Template A" (best) should appear as elite
        elite_templates = [t for t, _ in evolutions if _ == "elite (carried forward)"]
        elite_texts = [t for t, prov in evolutions if prov == "elite (carried forward)"]
        assert any("Template A" in t for t in elite_texts)

    def test_genetic_reproducible_with_seed(self, base_prompt, test_set, tmp_db):
        """Same seed → same candidate templates (deterministic mutations only)."""
        mock1 = self._eval_mock()
        mock2 = self._eval_mock()

        def run():
            p = Prompt(name="seed_test", template=base_prompt.template,
                       commit_message="init", db_path=tmp_db)
            opt = GeneticOptimizer(
                model=mock1, n_candidates=3, n_generations=1,
                llm_mutation_prob=0.0, seed=123,
            )
            r = opt.optimize(p, test_set=test_set)
            return [c.template for c in r.candidates]

        run1 = run()
        # Reset db and re-run
        import os; os.unlink(tmp_db)
        mock1 = self._eval_mock()
        run2 = run()
        assert run1 == run2


# ─────────────────────────────────────────────────────────────
# Top-level optimize() function
# ─────────────────────────────────────────────────────────────

class TestOptimizeFunction:
    def _make_prompt(self, tmp_db):
        return Prompt(
            name="fn_test",
            template='Extract from {{text}}. Return JSON: {"entities": [...]}',
            db_path=tmp_db,
        )

    def _eval_mock(self):
        return _mock_adapter([
            '{"entities": ["Alice", "Bob", "Paris"]}',
            '{"entities": ["BRCA1", "breast cancer"]}',
            '{"entities": ["Einstein", "Ulm"]}',
        ] * 50)

    def _make_llm_mock(self):
        cands = json.dumps([
            {"template": f'Expert extractor. {{{{text}}}} → Variant {i}\nJSON: {{"entities": [...]}}',
             "rationale": f"r{i}"}
            for i in range(1, 6)
        ])
        eval_r = [
            '{"entities": ["Alice", "Bob", "Paris"]}',
            '{"entities": ["BRCA1", "breast cancer"]}',
            '{"entities": ["Einstein", "Ulm"]}',
        ]
        responses = eval_r + [cands] + eval_r * 5
        return _mock_adapter(responses)

    def test_optimize_llm_method(self, tmp_db, test_set):
        p = self._make_prompt(tmp_db)
        result = optimize(
            p, test_set=test_set, method="llm",
            model=self._make_llm_mock(),
            eval_model=self._eval_mock(),
            n_candidates=2, n_generations=1,
        )
        assert isinstance(result, OptimizationResult)
        assert result.method == "llm"

    def test_optimize_genetic_method(self, tmp_db, test_set):
        p = self._make_prompt(tmp_db)
        result = optimize(
            p, test_set=test_set, method="genetic",
            model=self._eval_mock(),
            n_candidates=3, n_generations=1,
            llm_mutation_prob=0.0, seed=7,
        )
        assert isinstance(result, OptimizationResult)
        assert result.method == "genetic"

    def test_optimize_unknown_method_raises(self, tmp_db, test_set):
        p = self._make_prompt(tmp_db)
        with pytest.raises(ValueError, match="Unknown method"):
            optimize(p, test_set=test_set, method="magic_beans",
                     model="mock")

    def test_optimize_no_test_set_raises(self, tmp_db):
        p = self._make_prompt(tmp_db)
        with pytest.raises(ValueError):
            optimize(p, test_set=None, method="llm", model="mock")

    def test_optimize_returns_best_prompt_with_new_version(self, tmp_db, test_set):
        p = self._make_prompt(tmp_db)
        original_version = p.version
        result = optimize(
            p, test_set=test_set, method="genetic",
            model=self._eval_mock(),
            n_candidates=2, n_generations=1,
            llm_mutation_prob=0.0, seed=0,
        )
        # Best prompt is either a new version or the original (if no improvement)
        assert result.best_prompt is not None
        assert isinstance(result.best_prompt.template, str)

    def test_optimize_metric_accuracy(self, tmp_db, test_set):
        p = self._make_prompt(tmp_db)
        result = optimize(
            p, test_set=test_set, method="genetic",
            model=self._eval_mock(),
            metric="accuracy", n_candidates=2, n_generations=1,
            llm_mutation_prob=0.0, seed=3,
        )
        assert result.metric == "accuracy"

    def test_optimize_metric_cost(self, tmp_db, test_set):
        p = self._make_prompt(tmp_db)
        result = optimize(
            p, test_set=test_set, method="genetic",
            model=self._eval_mock(),
            metric="avg_cost_usd", n_candidates=2, n_generations=1,
            llm_mutation_prob=0.0, seed=4,
        )
        assert result.metric == "avg_cost_usd"
        # Scores for lower-is-better metrics are negated internally
        assert result.best_score <= 0.0


# ─────────────────────────────────────────────────────────────
# DSPyOptimizer import guard
# ─────────────────────────────────────────────────────────────

class TestDSPyOptimizer:
    def test_import_without_dspy_raises(self):
        """Importing DSPyOptimizer without dspy installed raises ImportError."""
        import importlib
        import unittest.mock as mock

        # Temporarily hide dspy
        with mock.patch.dict("sys.modules", {"dspy": None}):
            from prompt_lab.optimizers.dspy_optimizer import _require_dspy
            with pytest.raises(ImportError, match="dspy-ai"):
                _require_dspy()

    def test_optimize_via_function_raises_without_dspy(self, tmp_db, test_set):
        import unittest.mock as mock
        p = Prompt(name="dspy_test", template="Extract {{text}}", db_path=tmp_db)
        with mock.patch.dict("sys.modules", {"dspy": None}):
            with pytest.raises(ImportError):
                optimize(p, test_set=test_set, method="dspy", model="mock")
