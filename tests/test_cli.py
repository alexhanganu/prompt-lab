"""
tests/test_cli.py

CLI tests using Click's CliRunner (no subprocess, no API keys).
Each test seeds its own isolated SQLite database via tmp_path.
"""

from __future__ import annotations

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from click.testing import CliRunner
from prompt_lab.ui.cli import cli
from prompt_lab.prompt import Prompt
from prompt_lab.evaluator import _mock_adapter


# ─────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────

@pytest.fixture
def runner():
    return CliRunner()


@pytest.fixture
def db(tmp_path):
    return str(tmp_path / "test.db")


@pytest.fixture
def test_set_file(tmp_path):
    data = [
        {"inputs": {"text": "Alice met Bob in Paris."},
         "expected": {"entities": ["Alice", "Bob", "Paris"]}},
        {"inputs": {"text": "BRCA1 is linked to breast cancer."},
         "expected": {"entities": ["BRCA1", "breast cancer"]}},
        {"inputs": {"text": "Einstein was born in Ulm."},
         "expected": {"entities": ["Einstein", "Ulm"]}},
    ]
    path = tmp_path / "test_data.json"
    path.write_text(json.dumps(data))
    return str(path)


@pytest.fixture
def seeded_db(db):
    """Database pre-populated with 3 versions of 'extractor'."""
    p1 = Prompt(name="extractor",
                template='Extract: {{text}}\nReturn JSON: {"entities": [...]}',
                commit_message="initial", db_path=db)
    p2 = p1.commit('Expert. Extract: {{text}}\nReturn JSON: {"entities": [...]}',
                   "add persona")
    p3 = p2.commit('Step by step. Extract: {{text}}\nReturn JSON: {"entities": [...]}',
                   "add cot")
    p1.attach_metrics({"accuracy": 0.72, "avg_cost_usd": 0.0015})
    p2.attach_metrics({"accuracy": 0.85, "avg_cost_usd": 0.0018})
    p3.attach_metrics({"accuracy": 0.91, "avg_cost_usd": 0.0022})
    return db, p1, p2, p3


def perfect_mock_responses(n=3):
    return [
        '{"entities": ["Alice", "Bob", "Paris"]}',
        '{"entities": ["BRCA1", "breast cancer"]}',
        '{"entities": ["Einstein", "Ulm"]}',
    ][:n] * 10


# ─────────────────────────────────────────────────────────────
# Global help / version
# ─────────────────────────────────────────────────────────────

class TestGlobal:
    def test_help(self, runner):
        result = runner.invoke(cli, ["--help"])
        assert result.exit_code == 0
        assert "prompt-lab" in result.output.lower()

    def test_subcommand_list_shown(self, runner):
        result = runner.invoke(cli, ["--help"])
        for cmd in ["list", "history", "eval", "optimize", "ab-test", "show"]:
            assert cmd in result.output

    def test_each_subcommand_has_help(self, runner):
        for cmd in ["list", "history", "eval", "optimize", "ab-test", "show"]:
            result = runner.invoke(cli, [cmd, "--help"])
            assert result.exit_code == 0, f"'{cmd} --help' failed: {result.output}"


# ─────────────────────────────────────────────────────────────
# list
# ─────────────────────────────────────────────────────────────

class TestList:
    def test_empty_db(self, runner, db):
        result = runner.invoke(cli, ["--db", db, "list"])
        assert result.exit_code == 0
        assert "No prompts" in result.output

    def test_shows_prompt_name(self, runner, seeded_db):
        db_path = seeded_db[0]
        result = runner.invoke(cli, ["--db", db_path, "list"])
        assert result.exit_code == 0
        assert "extractor" in result.output

    def test_shows_version_count(self, runner, seeded_db):
        db_path = seeded_db[0]
        result = runner.invoke(cli, ["--db", db_path, "list"])
        assert "3" in result.output

    def test_shows_best_accuracy(self, runner, seeded_db):
        db_path = seeded_db[0]
        result = runner.invoke(cli, ["--db", db_path, "list"])
        # 91% best accuracy should appear
        assert "91" in result.output

    def test_multiple_prompts(self, runner, db):
        Prompt(name="alpha", template="A {{x}}", db_path=db)
        Prompt(name="beta",  template="B {{x}}", db_path=db)
        result = runner.invoke(cli, ["--db", db, "list"])
        assert "alpha" in result.output
        assert "beta" in result.output


# ─────────────────────────────────────────────────────────────
# history
# ─────────────────────────────────────────────────────────────

class TestHistory:
    def test_shows_all_versions(self, runner, seeded_db):
        db_path = seeded_db[0]
        result = runner.invoke(cli, ["--db", db_path, "history", "extractor"])
        assert result.exit_code == 0
        assert "v1" in result.output
        assert "v2" in result.output
        assert "v3" in result.output

    def test_shows_commit_messages(self, runner, seeded_db):
        db_path = seeded_db[0]
        result = runner.invoke(cli, ["--db", db_path, "history", "extractor"])
        assert "initial" in result.output
        assert "persona" in result.output

    def test_shows_accuracy_metrics(self, runner, seeded_db):
        db_path = seeded_db[0]
        result = runner.invoke(cli, ["--db", db_path, "history", "extractor"])
        assert "72" in result.output
        assert "85" in result.output
        assert "91" in result.output

    def test_verbose_flag(self, runner, seeded_db):
        db_path = seeded_db[0]
        result = runner.invoke(cli, ["--db", db_path, "history", "extractor", "--verbose"])
        assert result.exit_code == 0
        # Verbose should show template previews
        assert "Extract" in result.output

    def test_nonexistent_prompt_exits_with_error(self, runner, db):
        result = runner.invoke(cli, ["--db", db, "history", "does_not_exist"])
        assert result.exit_code != 0


# ─────────────────────────────────────────────────────────────
# show
# ─────────────────────────────────────────────────────────────

class TestShow:
    def test_shows_template(self, runner, seeded_db):
        db_path = seeded_db[0]
        result = runner.invoke(cli, ["--db", db_path, "show", "extractor"])
        assert result.exit_code == 0
        assert "Extract" in result.output
        assert "{{text}}" in result.output

    def test_shows_specific_version(self, runner, seeded_db):
        db_path = seeded_db[0]
        result = runner.invoke(cli, ["--db", db_path, "show", "extractor", "--version", "v1"])
        assert "initial" in result.output or "v1" in result.output

    def test_shows_variables(self, runner, seeded_db):
        db_path = seeded_db[0]
        result = runner.invoke(cli, ["--db", db_path, "show", "extractor"])
        assert "text" in result.output

    def test_shows_metrics_when_present(self, runner, seeded_db):
        db_path = seeded_db[0]
        result = runner.invoke(cli, ["--db", db_path, "show", "extractor"])
        assert "accuracy" in result.output.lower()
        assert "0.91" in result.output

    def test_nonexistent_prompt(self, runner, db):
        result = runner.invoke(cli, ["--db", db, "show", "ghost"])
        assert result.exit_code != 0


# ─────────────────────────────────────────────────────────────
# eval
# ─────────────────────────────────────────────────────────────

class TestEval:
    def _run_eval(self, runner, db, test_set_file, model_name="mock"):
        """Patch the model callable and invoke eval."""
        import unittest.mock as mock
        from prompt_lab import evaluator as ev_module

        original = ev_module.get_model_callable

        def patched_get_model(model):
            if model == "mock" or callable(model):
                return _mock_adapter(perfect_mock_responses()), "mock"
            return original(model)

        with mock.patch.object(ev_module, "get_model_callable", patched_get_model):
            return runner.invoke(cli, [
                "--db", db, "eval", "extractor",
                "--test-set", test_set_file,
                "--model", "mock",
            ])

    def test_eval_runs(self, runner, seeded_db, test_set_file):
        db_path = seeded_db[0]
        result = self._run_eval(runner, db_path, test_set_file)
        assert result.exit_code == 0

    def test_eval_shows_accuracy(self, runner, seeded_db, test_set_file):
        db_path = seeded_db[0]
        result = self._run_eval(runner, db_path, test_set_file)
        assert "accuracy" in result.output.lower()

    def test_eval_specific_version(self, runner, seeded_db, test_set_file, tmp_path):
        import unittest.mock as mock
        from prompt_lab import evaluator as ev_module
        db_path = seeded_db[0]

        def patched(model):
            return _mock_adapter(perfect_mock_responses()), "mock"

        with mock.patch.object(ev_module, "get_model_callable", patched):
            result = runner.invoke(cli, [
                "--db", db_path, "eval", "extractor",
                "--version", "v1",
                "--test-set", test_set_file,
                "--model", "mock",
            ])
        assert result.exit_code == 0
        assert "v1" in result.output

    def test_eval_output_file(self, runner, seeded_db, test_set_file, tmp_path):
        import unittest.mock as mock
        from prompt_lab import evaluator as ev_module
        db_path = seeded_db[0]
        out_file = str(tmp_path / "report.json")

        def patched(model):
            return _mock_adapter(perfect_mock_responses()), "mock"

        with mock.patch.object(ev_module, "get_model_callable", patched):
            result = runner.invoke(cli, [
                "--db", db_path, "eval", "extractor",
                "--test-set", test_set_file,
                "--model", "mock",
                "--output", out_file,
            ])

        assert result.exit_code == 0
        assert os.path.exists(out_file)
        data = json.loads(open(out_file).read())
        assert "accuracy" in data

    def test_eval_nonexistent_prompt(self, runner, db, test_set_file):
        result = runner.invoke(cli, [
            "--db", db, "eval", "ghost",
            "--test-set", test_set_file, "--model", "mock",
        ])
        assert result.exit_code != 0

    def test_eval_max_samples(self, runner, seeded_db, test_set_file):
        import unittest.mock as mock
        from prompt_lab import evaluator as ev_module
        db_path = seeded_db[0]

        def patched(model):
            return _mock_adapter(perfect_mock_responses()), "mock"

        with mock.patch.object(ev_module, "get_model_callable", patched):
            result = runner.invoke(cli, [
                "--db", db_path, "eval", "extractor",
                "--test-set", test_set_file,
                "--model", "mock",
                "--max-samples", "1",
            ])
        assert result.exit_code == 0


# ─────────────────────────────────────────────────────────────
# optimize
# ─────────────────────────────────────────────────────────────

class TestOptimize:
    def _patch_optimize(self, mock_result):
        """Return a context manager that patches prompt_lab.optimize."""
        import unittest.mock as mock
        import prompt_lab.ui.cli as cli_module
        return mock.patch("prompt_lab.optimizer.optimize", return_value=mock_result)

    def _make_opt_result(self, db):
        from prompt_lab.optimizers.base import OptimizationResult, CandidateResult
        from prompt_lab.evaluator import EvalReport
        p = Prompt(name="extractor",
                   template='Extract: {{text}}\nReturn JSON: {"entities": [...]}',
                   commit_message="base", db_path=db)
        p2 = p.commit('Better: {{text}}\nReturn JSON: {"entities": [...]}', "opt")
        r = EvalReport(prompt_name="extractor", prompt_version="v1", model="mock")
        return OptimizationResult(
            original_prompt=p, best_prompt=p2,
            best_score=0.91, baseline_score=0.72, improvement=0.19,
            metric="accuracy", method="llm", generations=2,
            candidates=[
                CandidateResult(template="t1", report=r, score=0.85,
                                generation=1, provenance="llm variant 1"),
                CandidateResult(template="t2", report=r, score=0.91,
                                generation=2, provenance="llm variant 2"),
            ],
        )

    def test_optimize_runs(self, runner, seeded_db, test_set_file):
        import unittest.mock as mock
        db_path, p1, p2, p3 = seeded_db
        opt_result = self._make_opt_result(db_path)

        with mock.patch("prompt_lab.optimizer.optimize", return_value=opt_result):
            result = runner.invoke(cli, [
                "--db", db_path, "optimize", "extractor",
                "--test-set", test_set_file,
                "--model", "mock",
                "--method", "llm",
                "--n-generations", "1",
                "--n-candidates", "2",
            ])
        assert result.exit_code == 0

    def test_optimize_shows_improvement(self, runner, seeded_db, test_set_file):
        import unittest.mock as mock
        db_path, *_ = seeded_db
        opt_result = self._make_opt_result(db_path)

        # CLI does `from prompt_lab import load_prompt, optimize` inside the fn,
        # so we patch at the prompt_lab package level.
        with mock.patch("prompt_lab.optimizer.optimize", return_value=opt_result), \
             mock.patch("prompt_lab.optimize", return_value=opt_result):
            result = runner.invoke(cli, [
                "--db", db_path, "optimize", "extractor",
                "--test-set", test_set_file,
                "--model", "mock",
            ])
        # The mocked result has best_score=0.91 and baseline=0.72
        assert result.exit_code == 0
        assert "llm" in result.output
        assert "accuracy" in result.output

    def test_optimize_output_file(self, runner, seeded_db, test_set_file, tmp_path):
        import unittest.mock as mock
        db_path, *_ = seeded_db
        opt_result = self._make_opt_result(db_path)
        out_file = str(tmp_path / "opt.json")

        with mock.patch("prompt_lab.optimizer.optimize", return_value=opt_result):
            result = runner.invoke(cli, [
                "--db", db_path, "optimize", "extractor",
                "--test-set", test_set_file,
                "--model", "mock",
                "--output", out_file,
            ])

        assert result.exit_code == 0
        assert os.path.exists(out_file)
        data = json.loads(open(out_file).read())
        assert "best_score" in data
        assert "improvement" in data

    def test_optimize_method_choices(self, runner, seeded_db, test_set_file):
        import unittest.mock as mock
        db_path, *_ = seeded_db
        opt_result = self._make_opt_result(db_path)

        for method in ["llm", "genetic"]:
            with mock.patch("prompt_lab.optimizer.optimize", return_value=opt_result):
                result = runner.invoke(cli, [
                    "--db", db_path, "optimize", "extractor",
                    "--test-set", test_set_file,
                    "--model", "mock",
                    "--method", method,
                ])
            assert result.exit_code == 0, f"method={method} failed: {result.output}"

    def test_optimize_invalid_method(self, runner, seeded_db, test_set_file):
        db_path, *_ = seeded_db
        result = runner.invoke(cli, [
            "--db", db_path, "optimize", "extractor",
            "--test-set", test_set_file,
            "--model", "mock",
            "--method", "magic_beans",
        ])
        assert result.exit_code != 0


# ─────────────────────────────────────────────────────────────
# ab-test
# ─────────────────────────────────────────────────────────────

class TestAbTestCmd:
    def _make_ab_result(self, db):
        from prompt_lab.ab_test import ABTestResult, MetricComparison
        from prompt_lab.evaluator import EvalReport
        p1 = Prompt(name="extractor",
                    template='Extract: {{text}}\nReturn JSON: {"entities": [...]}',
                    commit_message="v1", db_path=db)
        p2 = p1.commit('Better: {{text}}\nReturn JSON: {"entities": [...]}', "v2")
        ra = EvalReport(prompt_name="extractor", prompt_version="v1", model="mock")
        rb = EvalReport(prompt_name="extractor", prompt_version="v2", model="mock")
        mc = MetricComparison(
            metric="accuracy", score_a=0.7, score_b=0.9,
            delta=0.2, p_value=0.03, test_used="mcnemar",
            significant=True, higher_is_better=True,
        )
        return ABTestResult(
            prompt_a=p1, prompt_b=p2,
            report_a=ra, report_b=rb,
            comparisons={"accuracy": mc},
            primary_metric="accuracy",
            model="mock",
        )

    def test_ab_test_runs(self, runner, seeded_db, test_set_file):
        import unittest.mock as mock
        db_path, *_ = seeded_db
        ab_result = self._make_ab_result(db_path)

        with mock.patch("prompt_lab.ab_test.ab_test", return_value=ab_result):
            result = runner.invoke(cli, [
                "--db", db_path, "ab-test", "extractor", "v1", "v2",
                "--test-set", test_set_file,
                "--model", "mock",
            ])
        assert result.exit_code == 0

    def test_ab_test_shows_scores(self, runner, seeded_db, test_set_file):
        import unittest.mock as mock
        db_path, *_ = seeded_db
        ab_result = self._make_ab_result(db_path)

        with mock.patch("prompt_lab.ab_test.ab_test", return_value=ab_result):
            result = runner.invoke(cli, [
                "--db", db_path, "ab-test", "extractor", "v1", "v2",
                "--test-set", test_set_file,
                "--model", "mock",
            ])
        assert "0.7" in result.output
        assert "0.9" in result.output

    def test_ab_test_output_file(self, runner, seeded_db, test_set_file, tmp_path):
        import unittest.mock as mock
        db_path, *_ = seeded_db
        ab_result = self._make_ab_result(db_path)
        out_file = str(tmp_path / "ab.json")

        with mock.patch("prompt_lab.ab_test.ab_test", return_value=ab_result):
            result = runner.invoke(cli, [
                "--db", db_path, "ab-test", "extractor", "v1", "v2",
                "--test-set", test_set_file,
                "--model", "mock",
                "--output", out_file,
            ])

        assert result.exit_code == 0
        assert os.path.exists(out_file)
        data = json.loads(open(out_file).read())
        assert "comparisons" in data
        assert "accuracy" in data["comparisons"]

    def test_ab_test_nonexistent_version(self, runner, db, test_set_file):
        Prompt(name="extractor", template="A {{text}}", db_path=db)
        result = runner.invoke(cli, [
            "--db", db, "ab-test", "extractor", "v1", "v99",
            "--test-set", test_set_file, "--model", "mock",
        ])
        assert result.exit_code != 0

    def test_ab_test_shows_p_value(self, runner, seeded_db, test_set_file):
        import unittest.mock as mock
        db_path, *_ = seeded_db
        ab_result = self._make_ab_result(db_path)

        with mock.patch("prompt_lab.ab_test.ab_test", return_value=ab_result):
            result = runner.invoke(cli, [
                "--db", db_path, "ab-test", "extractor", "v1", "v2",
                "--test-set", test_set_file, "--model", "mock",
            ])
        assert "0.03" in result.output or "p-value" in result.output.lower() or "mcnemar" in result.output.lower()


# ─────────────────────────────────────────────────────────────
# DB env variable
# ─────────────────────────────────────────────────────────────

class TestDbEnvVar:
    def test_env_var_used(self, runner, tmp_path):
        db_path = str(tmp_path / "env.db")
        Prompt(name="env_test", template="Hello {{x}}", db_path=db_path)
        result = runner.invoke(cli, ["list"], env={"PROMPT_LAB_DB": db_path})
        assert result.exit_code == 0
        assert "env_test" in result.output

    def test_flag_overrides_env(self, runner, tmp_path):
        db1 = str(tmp_path / "db1.db")
        db2 = str(tmp_path / "db2.db")
        Prompt(name="in_db1", template="A {{x}}", db_path=db1)
        Prompt(name="in_db2", template="B {{x}}", db_path=db2)

        result = runner.invoke(
            cli, ["--db", db2, "list"],
            env={"PROMPT_LAB_DB": db1},
        )
        assert "in_db2" in result.output
        assert "in_db1" not in result.output
