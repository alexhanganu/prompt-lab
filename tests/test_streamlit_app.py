"""
tests/test_streamlit_app.py

Tests for the Streamlit app's pure-Python helper functions.
We test the logic layer directly — no browser, no Streamlit runtime needed.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from prompt_lab.prompt import Prompt
from prompt_lab.evaluator import _mock_adapter


# ─────────────────────────────────────────────────────────────
# Import helpers without triggering st.set_page_config
# ─────────────────────────────────────────────────────────────

# We import only the helper functions, not the module-level st calls.
# The helpers are pure Python and have no Streamlit dependency.

def _import_helpers():
    """Return (_badge, _metric_color, _save_upload, _get_lib_version) from the app."""
    import importlib.util, unittest.mock as mock

    # Stub out streamlit before importing the module
    st_stub = mock.MagicMock()
    st_stub.set_page_config = mock.MagicMock()
    st_stub.markdown = mock.MagicMock()
    st_stub.cache_resource = lambda f: f  # pass-through decorator

    with mock.patch.dict("sys.modules", {"streamlit": st_stub}):
        spec = importlib.util.spec_from_file_location(
            "streamlit_app_test",
            os.path.join(os.path.dirname(__file__),
                         "../prompt_lab/ui/streamlit_app.py"),
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

    return mod


@pytest.fixture(scope="module")
def app():
    return _import_helpers()


# ─────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────

@pytest.fixture
def tmp_db(tmp_path):
    return str(tmp_path / "test.db")


@pytest.fixture
def seeded_db(tmp_db):
    p1 = Prompt(name="extractor",
                template='Extract: {{text}}\nReturn JSON: {"entities": [...]}',
                commit_message="initial", db_path=tmp_db)
    p2 = p1.commit('Expert. Extract: {{text}}\nReturn JSON: {"entities": [...]}', "v2")
    p3 = p2.commit('Step by step. {{text}}\nReturn JSON: {"entities": [...]}', "v3")
    p1.attach_metrics({"accuracy": 0.72, "avg_cost_usd": 0.0015})
    p2.attach_metrics({"accuracy": 0.85, "avg_cost_usd": 0.0018})
    p3.attach_metrics({"accuracy": 0.91, "avg_cost_usd": 0.0022})
    return tmp_db, p1, p2, p3


@pytest.fixture
def test_set_file(tmp_path):
    data = [
        {"inputs": {"text": "Alice met Bob in Paris."},
         "expected": {"entities": ["Alice", "Bob", "Paris"]}},
        {"inputs": {"text": "BRCA1 is linked to breast cancer."},
         "expected": {"entities": ["BRCA1", "breast cancer"]}},
    ]
    path = tmp_path / "test_data.json"
    path.write_text(json.dumps(data))
    return str(path)


# ─────────────────────────────────────────────────────────────
# _badge
# ─────────────────────────────────────────────────────────────

class TestBadge:
    def test_returns_html(self, app):
        result = app._badge("v3")
        assert "<span" in result
        assert "v3" in result

    def test_contains_version(self, app):
        assert "v1-alpha" in app._badge("v1-alpha")


# ─────────────────────────────────────────────────────────────
# _metric_color
# ─────────────────────────────────────────────────────────────

class TestMetricColor:
    def test_accuracy_high_green(self, app):
        result = app._metric_color("accuracy", 0.95)
        assert "3fb950" in result   # green

    def test_accuracy_mid_yellow(self, app):
        result = app._metric_color("accuracy", 0.65)
        assert "f0b429" in result   # amber

    def test_accuracy_low_red(self, app):
        result = app._metric_color("accuracy", 0.3)
        assert "f85149" in result   # red

    def test_hallucination_high_red(self, app):
        result = app._metric_color("hallucination_rate", 0.5)
        assert "f85149" in result

    def test_hallucination_low_green(self, app):
        result = app._metric_color("hallucination_rate", 0.02)
        assert "3fb950" in result

    def test_cost_format(self, app):
        result = app._metric_color("avg_cost_usd", 0.0015)
        assert "$" in result
        assert "0.0015" in result

    def test_latency_format(self, app):
        result = app._metric_color("avg_latency_s", 1.234)
        assert "1.234s" in result

    def test_unknown_metric(self, app):
        # Should not raise, just return something
        result = app._metric_color("custom_metric", 42.0)
        assert "42" in str(result)


# ─────────────────────────────────────────────────────────────
# _save_upload
# ─────────────────────────────────────────────────────────────

class TestSaveUpload:
    def test_saves_to_temp_file(self, app):
        import io
        import unittest.mock as mock

        fake_file = mock.MagicMock()
        fake_file.name = "data.json"
        fake_file.read.return_value = b'[{"inputs": {}, "expected": "x"}]'

        path = app._save_upload(fake_file)
        try:
            assert os.path.exists(path)
            content = open(path).read()
            assert "inputs" in content
        finally:
            os.unlink(path)

    def test_preserves_extension(self, app):
        import unittest.mock as mock
        fake_file = mock.MagicMock()
        fake_file.name = "data.json"
        fake_file.read.return_value = b"{}"
        path = app._save_upload(fake_file)
        try:
            assert path.endswith(".json")
        finally:
            os.unlink(path)


# ─────────────────────────────────────────────────────────────
# _get_lib_version
# ─────────────────────────────────────────────────────────────

class TestGetLibVersion:
    def test_returns_string(self, app):
        v = app._get_lib_version()
        assert isinstance(v, str)
        assert len(v) > 0

    def test_matches_package_version(self, app):
        from prompt_lab import __version__
        assert app._get_lib_version() == __version__


# ─────────────────────────────────────────────────────────────
# _get_store (via app module)
# ─────────────────────────────────────────────────────────────

class TestGetStore:
    def test_returns_store_object(self, app, tmp_db):
        store = app._get_store(tmp_db)
        assert store is not None
        assert hasattr(store, "list_prompts")

    def test_lists_prompts_from_seeded_db(self, app, seeded_db):
        db_path = seeded_db[0]
        store = app._get_store(db_path)
        names = store.list_prompts()
        assert "extractor" in names


# ─────────────────────────────────────────────────────────────
# Integration: helpers against real DB + eval pipeline
# ─────────────────────────────────────────────────────────────

class TestIntegration:
    def test_load_and_eval_via_app_helpers(self, seeded_db, test_set_file):
        """The same load+evaluate flow the UI uses internally."""
        from prompt_lab import load_prompt, evaluate

        db_path, p1, _, _ = seeded_db
        mock = _mock_adapter([
            '{"entities": ["Alice", "Bob", "Paris"]}',
            '{"entities": ["BRCA1", "breast cancer"]}',
        ] * 5)

        prompt = load_prompt("extractor", version="v1", db_path=db_path)
        report = evaluate(prompt, test_set_file, model=mock,
                          max_samples=2, attach_to_prompt=False)

        assert report.accuracy == pytest.approx(1.0)
        assert len(report.results) == 2

    def test_ab_test_via_app_helpers(self, seeded_db, test_set_file):
        """The same ab_test flow the UI uses."""
        from prompt_lab import load_prompt
        from prompt_lab.ab_test import ab_test

        db_path, p1, p2, _ = seeded_db
        responses = (
            ['{"entities": ["wrong"]}'] * 2 +        # A fails both
            ['{"entities": ["Alice", "Bob", "Paris"]}',
             '{"entities": ["BRCA1", "breast cancer"]}']  # B passes both
        )
        mock = _mock_adapter(responses)

        pa = load_prompt("extractor", version="v1", db_path=db_path)
        pb = load_prompt("extractor", version="v2", db_path=db_path)

        result = ab_test(pa, pb, test_set_file, model=mock,
                         max_samples=2, attach_to_prompts=False)

        assert result.primary.score_a == pytest.approx(0.0)
        assert result.primary.score_b == pytest.approx(1.0)

    def test_store_returns_correct_version_count(self, app, seeded_db):
        db_path = seeded_db[0]
        store = app._get_store(db_path)
        versions = store.load_all("extractor")
        assert len(versions) == 3

    def test_metrics_readable_from_store(self, app, seeded_db):
        db_path = seeded_db[0]
        store = app._get_store(db_path)
        versions = store.load_all("extractor")
        accs = [v.metrics.get("accuracy") for v in versions if "accuracy" in v.metrics]
        assert sorted(accs) == pytest.approx([0.72, 0.85, 0.91])


# ─────────────────────────────────────────────────────────────
# CLI ui command
# ─────────────────────────────────────────────────────────────

class TestUiCommand:
    def test_ui_command_registered(self):
        from click.testing import CliRunner
        from prompt_lab.ui.cli import cli
        runner = CliRunner()
        result = runner.invoke(cli, ["ui", "--help"])
        assert result.exit_code == 0
        assert "streamlit" in result.output.lower() or "ui" in result.output.lower()

    def test_ui_command_in_help(self):
        from click.testing import CliRunner
        from prompt_lab.ui.cli import cli
        runner = CliRunner()
        result = runner.invoke(cli, ["--help"])
        assert "ui" in result.output
