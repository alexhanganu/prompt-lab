"""
tests/test_prompt.py  +  tests/test_evaluator.py
Combined test module — run with:  python -m pytest tests/ -v
"""

import json
import os
import tempfile

import pytest

# ── fix import path ────────────────────────────────────────────
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from prompt_lab.prompt import Prompt, load_prompt, _sha
from prompt_lab.evaluator import (
    evaluate,
    _default_matcher,
    _dict_subset,
    _mock_adapter,
    get_model_callable,
)


# ─────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────

@pytest.fixture
def tmp_db(tmp_path):
    return str(tmp_path / "test.db")


@pytest.fixture
def basic_prompt(tmp_db):
    return Prompt(
        name="test_prompt",
        template="Summarize: {{text}}",
        commit_message="initial",
        db_path=tmp_db,
    )


@pytest.fixture
def json_prompt(tmp_db):
    return Prompt(
        name="json_extractor",
        template='Extract entities from: {{text}}\nReturn JSON: {"entities": [...]}',
        commit_message="initial",
        db_path=tmp_db,
    )


@pytest.fixture
def test_set():
    return [
        {"inputs": {"text": "Alice met Bob in Paris."}, "expected": {"entities": ["Alice", "Bob", "Paris"]}},
        {"inputs": {"text": "The drug targets BRCA1."}, "expected": {"entities": ["BRCA1"]}},
    ]


# ─────────────────────────────────────────────────────────────
# Prompt tests
# ─────────────────────────────────────────────────────────────

class TestPromptCreation:
    def test_creates_with_version(self, tmp_db):
        p = Prompt(name="p1", template="Hello {{name}}", version="v1", db_path=tmp_db)
        assert p.version == "v1"
        assert p.name == "p1"

    def test_auto_version_increments(self, tmp_db):
        p1 = Prompt(name="inc", template="A", db_path=tmp_db)
        p2 = Prompt(name="inc", template="B", db_path=tmp_db)
        assert p1.version == "v1"
        assert p2.version == "v2"

    def test_sha_is_stable(self, tmp_db):
        template = "Hello {{name}}"
        p = Prompt(name="sha_test", template=template, db_path=tmp_db)
        assert p.sha == _sha(template)

    def test_repr(self, basic_prompt):
        assert "test_prompt" in repr(basic_prompt)
        assert basic_prompt.version in repr(basic_prompt)


class TestPromptRendering:
    def test_simple_render(self, basic_prompt):
        rendered = basic_prompt.render(text="Hello world")
        assert "Hello world" in rendered

    def test_multiple_variables(self, tmp_db):
        p = Prompt(
            name="multi", template="{{a}} and {{b}}", db_path=tmp_db
        )
        assert p.render(a="foo", b="bar") == "foo and bar"

    def test_missing_variable_raises(self, basic_prompt):
        with pytest.raises(KeyError, match="Missing template variables"):
            basic_prompt.render()

    def test_variables_property(self, tmp_db):
        p = Prompt(name="v_test", template="{{x}} {{y}} {{x}}", db_path=tmp_db)
        # Deduplicated, order-preserving
        assert p.variables == ["x", "y"]

    def test_no_variables(self, tmp_db):
        p = Prompt(name="static", template="No variables here.", db_path=tmp_db)
        assert p.variables == []
        assert p.render() == "No variables here."


class TestVersioning:
    def test_commit_increments_version(self, basic_prompt, tmp_db):
        p2 = basic_prompt.commit("Updated: {{text}}", commit_message="update")
        assert p2.version != basic_prompt.version

    def test_commit_tracks_parent(self, basic_prompt):
        p2 = basic_prompt.commit("v2 template {{text}}")
        assert p2._current.parent_version == basic_prompt.version

    def test_checkout(self, tmp_db):
        p1 = Prompt(name="co_test", template="Template A", db_path=tmp_db)
        p2 = p1.commit("Template B")
        p1_again = p2.checkout(p1.version)
        assert p1_again.template == "Template A"

    def test_checkout_invalid_version(self, basic_prompt):
        with pytest.raises(KeyError):
            basic_prompt.checkout("v999")

    def test_history_format(self, tmp_db):
        p = Prompt(name="hist", template="A", commit_message="first", db_path=tmp_db)
        p.commit("B", commit_message="second")
        h = p.history()
        assert "hist" in h
        assert "first" in h
        assert "second" in h

    def test_metrics_attach(self, basic_prompt):
        basic_prompt.attach_metrics({"accuracy": 0.9})
        assert basic_prompt.metrics["accuracy"] == 0.9

    def test_metrics_persist(self, basic_prompt, tmp_db):
        basic_prompt.attach_metrics({"accuracy": 0.88})
        loaded = load_prompt(basic_prompt.name, basic_prompt.version, db_path=tmp_db)
        assert loaded.metrics["accuracy"] == pytest.approx(0.88)


class TestPersistence:
    def test_load_prompt(self, tmp_db):
        Prompt(name="persist", template="Load me {{x}}", version="v1", db_path=tmp_db)
        loaded = load_prompt("persist", "v1", db_path=tmp_db)
        assert loaded.template == "Load me {{x}}"

    def test_load_latest(self, tmp_db):
        Prompt(name="latest", template="A", db_path=tmp_db)
        Prompt(name="latest", template="B", db_path=tmp_db)
        loaded = load_prompt("latest", db_path=tmp_db)
        assert loaded.template == "B"

    def test_load_nonexistent_raises(self, tmp_db):
        with pytest.raises(KeyError):
            load_prompt("does_not_exist", db_path=tmp_db)

    def test_json_roundtrip(self, basic_prompt, tmp_db):
        data = json.loads(basic_prompt.to_json())
        restored = Prompt.from_dict(data, db_path=tmp_db)
        assert restored.template == basic_prompt.template
        assert restored.version == basic_prompt.version


# ─────────────────────────────────────────────────────────────
# Evaluator tests
# ─────────────────────────────────────────────────────────────

class TestMatchers:
    def test_dict_subset_pass(self):
        assert _dict_subset({"a": 1}, {"a": 1, "b": 2})

    def test_dict_subset_fail_missing_key(self):
        assert not _dict_subset({"a": 1, "c": 3}, {"a": 1})

    def test_dict_subset_fail_wrong_value(self):
        assert not _dict_subset({"a": 1}, {"a": 2})

    def test_default_matcher_json(self):
        expected = {"genes": ["BRCA1"]}
        actual = '{"genes": ["BRCA1"], "diseases": []}'
        assert _default_matcher(actual, expected)

    def test_default_matcher_string_substring(self):
        assert _default_matcher("The answer is 42.", "42")

    def test_default_matcher_string_fail(self):
        assert not _default_matcher("No match here.", "xyz123")

    def test_default_matcher_bad_json(self):
        assert not _default_matcher("not json", {"key": "val"})


class TestGetModelCallable:
    def test_mock_model(self):
        fn, name = get_model_callable("mock")
        assert callable(fn)
        assert name == "mock"

    def test_callable_passthrough(self):
        def my_model(text): return "ok"
        fn, name = get_model_callable(my_model)
        assert fn is my_model

    def test_unknown_model_raises(self):
        with pytest.raises(ValueError, match="Unknown model"):
            get_model_callable("llama-9000")


class TestEvaluate:
    def test_basic_eval(self, tmp_db, json_prompt):
        responses = [
            '{"entities": ["Alice", "Bob", "Paris"]}',
            '{"entities": ["BRCA1"]}',
        ]
        mock_fn = _mock_adapter(responses)

        test_set = [
            {"inputs": {"text": "Alice met Bob in Paris."}, "expected": {"entities": ["Alice", "Bob", "Paris"]}},
            {"inputs": {"text": "The drug targets BRCA1."}, "expected": {"entities": ["BRCA1"]}},
        ]

        report = evaluate(json_prompt, test_set, model=mock_fn, attach_to_prompt=False)
        assert report.accuracy == pytest.approx(1.0)
        assert len(report.results) == 2

    def test_partial_accuracy(self, tmp_db, json_prompt):
        responses = [
            '{"entities": ["Alice", "Bob", "Paris"]}',
            '{"entities": ["wrong"]}',   # miss
        ]
        mock_fn = _mock_adapter(responses)
        test_set = [
            {"inputs": {"text": "Alice met Bob in Paris."}, "expected": {"entities": ["Alice", "Bob", "Paris"]}},
            {"inputs": {"text": "The drug targets BRCA1."}, "expected": {"entities": ["BRCA1"]}},
        ]
        report = evaluate(json_prompt, test_set, model=mock_fn, attach_to_prompt=False)
        assert report.accuracy == pytest.approx(0.5)

    def test_metrics_attached_to_prompt(self, tmp_db, json_prompt):
        responses = ['{"entities": ["Alice"]}', '{"entities": ["BRCA1"]}']
        mock_fn = _mock_adapter(responses)
        test_set = [
            {"inputs": {"text": "Alice."}, "expected": {"entities": ["Alice"]}},
            {"inputs": {"text": "BRCA1."}, "expected": {"entities": ["BRCA1"]}},
        ]
        report = evaluate(json_prompt, test_set, model=mock_fn, attach_to_prompt=True)
        assert json_prompt.metrics.get("accuracy") is not None

    def test_missing_input_variable(self, tmp_db, basic_prompt):
        test_set = [{"inputs": {}, "expected": "anything"}]  # missing 'text'
        report = evaluate(basic_prompt, test_set, model="mock", attach_to_prompt=False)
        assert report.results[0].error is not None
        assert not report.results[0].passed

    def test_summary_output(self, tmp_db, basic_prompt):
        test_set = [{"inputs": {"text": "hello"}, "expected": "hello"}]
        mock_fn = _mock_adapter(["hello"])
        report = evaluate(basic_prompt, test_set, model=mock_fn, attach_to_prompt=False)
        summary = report.summary()
        assert "Accuracy" in summary
        assert "Hallucination" in summary

    def test_max_samples(self, tmp_db, basic_prompt):
        test_set = [{"inputs": {"text": str(i)}, "expected": str(i)} for i in range(10)]
        mock_fn = _mock_adapter([str(i) for i in range(10)])
        report = evaluate(basic_prompt, test_set, model=mock_fn, max_samples=3, attach_to_prompt=False)
        assert len(report.results) == 3

    def test_eval_report_as_dict(self, tmp_db, basic_prompt):
        test_set = [{"inputs": {"text": "hi"}, "expected": "hi"}]
        mock_fn = _mock_adapter(["hi"])
        report = evaluate(basic_prompt, test_set, model=mock_fn, attach_to_prompt=False)
        d = report.as_metrics_dict()
        assert "accuracy" in d
        assert "n_samples" in d
