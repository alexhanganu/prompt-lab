"""
prompt_lab/ui/streamlit_app.py

Streamlit GUI for prompt-lab.

Run with:
    streamlit run prompt_lab/ui/streamlit_app.py
    # or
    prompt-lab ui   (once CLI ui command is wired up)

Design: dark industrial-terminal aesthetic — monospace type, amber accent,
deep slate background. Feels like a precision instrument, not a toy.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit as st

# ── page config must be first st call ────────────────────────────────────────
st.set_page_config(
    page_title="prompt-lab",
    page_icon="⚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── inject CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;600;700&family=Inter:wght@300;400;600&display=swap');

  /* ── global ── */
  html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: #0d1117;
    color: #c9d1d9;
  }

  /* ── sidebar ── */
  [data-testid="stSidebar"] {
    background-color: #161b22;
    border-right: 1px solid #30363d;
  }
  [data-testid="stSidebar"] .stSelectbox label,
  [data-testid="stSidebar"] .stTextInput label,
  [data-testid="stSidebar"] p {
    color: #8b949e;
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
  }

  /* ── headings ── */
  h1 { font-family: 'JetBrains Mono', monospace; color: #f0f6fc; font-size: 1.5rem; font-weight: 700; }
  h2 { font-family: 'JetBrains Mono', monospace; color: #e6edf3; font-size: 1.1rem; font-weight: 600; }
  h3 { color: #8b949e; font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.1em; font-weight: 600; }

  /* ── tabs ── */
  [data-testid="stTabs"] [role="tab"] {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    font-weight: 600;
    color: #8b949e;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    padding: 0.5rem 1.2rem;
    border-bottom: 2px solid transparent;
  }
  [data-testid="stTabs"] [role="tab"][aria-selected="true"] {
    color: #f0b429;
    border-bottom: 2px solid #f0b429;
  }

  /* ── buttons ── */
  .stButton > button {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    background: transparent;
    border: 1px solid #f0b429;
    color: #f0b429;
    padding: 0.4rem 1.2rem;
    border-radius: 3px;
    transition: all 0.15s;
  }
  .stButton > button:hover {
    background: #f0b429;
    color: #0d1117;
  }

  /* ── metric boxes ── */
  [data-testid="metric-container"] {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 0.8rem;
  }
  [data-testid="metric-container"] label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: #8b949e !important;
  }
  [data-testid="metric-container"] [data-testid="stMetricValue"] {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.4rem;
    color: #f0f6fc;
  }

  /* ── code / template boxes ── */
  .template-box {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82rem;
    line-height: 1.6;
    background: #161b22;
    border: 1px solid #30363d;
    border-left: 3px solid #f0b429;
    padding: 1rem 1.2rem;
    border-radius: 0 6px 6px 0;
    white-space: pre-wrap;
    word-break: break-word;
    color: #e6edf3;
  }

  /* ── version badge ── */
  .version-badge {
    display: inline-block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    font-weight: 700;
    padding: 0.15rem 0.5rem;
    background: #1f2937;
    border: 1px solid #374151;
    border-radius: 3px;
    color: #f0b429;
    letter-spacing: 0.05em;
  }

  /* ── winner badge ── */
  .winner-yes { color: #3fb950; font-weight: 700; }
  .winner-no  { color: #8b949e; }
  .sig-yes    { color: #3fb950; }
  .sig-no     { color: #f85149; }

  /* ── divider ── */
  hr { border-color: #21262d; margin: 1.2rem 0; }

  /* ── dataframes ── */
  [data-testid="stDataFrame"] { border: 1px solid #30363d; border-radius: 6px; }

  /* ── expander ── */
  details { background: #161b22; border: 1px solid #30363d; border-radius: 6px; }

  /* ── selectbox / text input ── */
  .stSelectbox > div > div,
  .stTextInput > div > div > input {
    background-color: #161b22 !important;
    border-color: #30363d !important;
    color: #e6edf3 !important;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.85rem;
  }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────

def _badge(text: str) -> str:
    return f'<span class="version-badge">{text}</span>'


def _metric_color(name: str, value: float) -> str:
    """Return an HTML-colored string for a metric value."""
    if name == "accuracy":
        color = "#3fb950" if value >= 0.8 else ("#f0b429" if value >= 0.5 else "#f85149")
        return f'<span style="color:{color};font-weight:700">{value:.2%}</span>'
    if name in ("hallucination_rate", "error_rate"):
        color = "#f85149" if value > 0.1 else "#3fb950"
        return f'<span style="color:{color}">{value:.2%}</span>'
    if name in ("avg_cost_usd", "total_cost_usd"):
        return f'<span style="color:#8b949e">${value:.4f}</span>'
    if name == "avg_latency_s":
        return f'<span style="color:#8b949e">{value:.3f}s</span>'
    return f"{value}"


def _save_upload(uploaded_file) -> str:
    """Save a Streamlit UploadedFile to a temp path and return that path."""
    suffix = Path(uploaded_file.name).suffix or ".json"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(uploaded_file.read())
    tmp.flush()
    return tmp.name


@st.cache_resource
def _get_store(db_path: str):
    from prompt_lab.prompt import _get_store as gs
    return gs(db_path)


# ─────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────

def render_sidebar() -> tuple[str, Optional[str], Optional[str]]:
    """Render sidebar controls. Returns (db_path, prompt_name, version)."""
    with st.sidebar:
        st.markdown("## ⚗ prompt-lab")
        st.markdown("---")

        db_path = st.text_input(
            "Database",
            value=os.environ.get("PROMPT_LAB_DB", "prompt_lab.db"),
            help="Path to SQLite database file.",
        )

        store = _get_store(db_path)
        prompt_names = store.list_prompts()

        if not prompt_names:
            st.warning("No prompts found.\nCreate one via Python or the CLI.")
            return db_path, None, None

        selected_name = st.selectbox("Prompt", prompt_names)

        versions = store.load_all(selected_name)
        version_labels = [f"{v.version}  ·  {v.sha}" for v in versions]
        version_map    = {label: v.version for label, v in zip(version_labels, versions)}

        selected_label = st.selectbox("Version", version_labels)
        selected_version = version_map[selected_label]

        st.markdown("---")

        # Quick stats for selected version
        pv = next(v for v in versions if v.version == selected_version)
        if pv.metrics:
            acc = pv.metrics.get("accuracy")
            cost = pv.metrics.get("avg_cost_usd")
            if acc is not None:
                st.metric("Accuracy", f"{acc:.1%}")
            if cost is not None:
                st.metric("Avg cost", f"${cost:.4f}")

        st.markdown("---")
        st.caption(f"v{_get_lib_version()}  ·  [GitHub](#)")

    return db_path, selected_name, selected_version


def _get_lib_version() -> str:
    try:
        from prompt_lab import __version__
        return __version__
    except Exception:
        return "0.1"


# ─────────────────────────────────────────────────────────────
# Tab 1 — Browse
# ─────────────────────────────────────────────────────────────

def tab_browse(db_path: str, name: str, version: str):
    st.markdown("## Version History")

    store    = _get_store(db_path)
    versions = store.load_all(name)

    if not versions:
        st.info("No versions found.")
        return

    # Build history dataframe
    import pandas as pd
    rows = []
    for pv in versions:
        rows.append({
            "Version":  pv.version,
            "Date":     pv.created_at[:10],
            "SHA":      pv.sha,
            "Message":  pv.commit_message,
            "Accuracy": f"{pv.metrics['accuracy']:.2%}" if "accuracy" in pv.metrics else "—",
            "Cost":     f"${pv.metrics['avg_cost_usd']:.4f}" if "avg_cost_usd" in pv.metrics else "—",
            "Parent":   pv.parent_version or "—",
        })
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.markdown("---")

    # Template viewer for selected version
    pv = next(v for v in versions if v.version == version)
    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown(f"### Template  {_badge(version)}", unsafe_allow_html=True)
        st.markdown(f'<div class="template-box">{pv.template}</div>', unsafe_allow_html=True)
    with col2:
        st.markdown("### Metadata")
        st.markdown(f"**SHA:** `{pv.sha}`")
        st.markdown(f"**Created:** {pv.created_at[:19]}")
        st.markdown(f"**Parent:** `{pv.parent_version or 'none'}`")
        if pv.metadata:
            st.json(pv.metadata)

    # Metrics if present
    if pv.metrics:
        st.markdown("---")
        st.markdown("### Evaluation Metrics")
        metric_items = [(k, v) for k, v in pv.metrics.items()
                        if isinstance(v, (int, float)) and k != "n_samples"]
        cols = st.columns(min(len(metric_items), 4))
        for i, (k, v) in enumerate(metric_items[:4]):
            with cols[i]:
                if k in ("accuracy",):
                    st.metric(k, f"{v:.2%}")
                elif k in ("avg_cost_usd", "total_cost_usd"):
                    st.metric(k, f"${v:.4f}")
                elif k in ("avg_latency_s",):
                    st.metric(k, f"{v:.3f}s")
                else:
                    st.metric(k, f"{v:.4f}")

    # Accuracy trend chart across all versions with metrics
    acc_data = [(pv.version, pv.metrics["accuracy"])
                for pv in reversed(versions)
                if "accuracy" in pv.metrics]
    if len(acc_data) > 1:
        st.markdown("---")
        st.markdown("### Accuracy Trend")
        import pandas as pd
        chart_df = pd.DataFrame(acc_data, columns=["version", "accuracy"])
        chart_df = chart_df.set_index("version")
        st.line_chart(chart_df, use_container_width=True, height=200)


# ─────────────────────────────────────────────────────────────
# Tab 2 — Evaluate
# ─────────────────────────────────────────────────────────────

def tab_evaluate(db_path: str, name: str, version: str):
    st.markdown("## Evaluate Prompt")

    col1, col2 = st.columns([2, 1])
    with col1:
        model = st.selectbox(
            "Model",
            ["mock", "gpt-4o", "gpt-4o-mini", "gpt-4-turbo",
             "claude-3-5-sonnet-20241022", "claude-3-haiku-20240307"],
            help="'mock' runs without an API key — useful for testing the pipeline.",
        )
    with col2:
        max_samples = st.number_input("Max samples (0 = all)", min_value=0, value=0, step=1)
        max_samples = int(max_samples) or None

    test_file = st.file_uploader(
        "Test set (JSON)",
        type=["json"],
        help='Array of {"inputs": {...}, "expected": ...} objects.',
    )

    # Show a sample test set format
    with st.expander("Test set format"):
        st.code(json.dumps([
            {"inputs": {"text": "Alice met Bob in Paris."},
             "expected": {"entities": ["Alice", "Bob", "Paris"]}},
            {"inputs": {"text": "Einstein was born in Ulm."},
             "expected": {"entities": ["Einstein", "Ulm"]}},
        ], indent=2), language="json")

    if not test_file:
        st.info("Upload a test set JSON file to evaluate.")
        return

    if st.button("▶  Run Evaluation"):
        from prompt_lab import load_prompt, evaluate

        test_path = _save_upload(test_file)

        with st.spinner(f"Evaluating {name}@{version} with {model}…"):
            try:
                prompt = load_prompt(name, version=version, db_path=db_path)
                report = evaluate(
                    prompt, test_path,
                    model=model,
                    max_samples=max_samples,
                    attach_to_prompt=True,
                )
            except Exception as e:
                st.error(f"Evaluation failed: {e}")
                return
            finally:
                os.unlink(test_path)

        st.success(f"Evaluated {len(report.results)} samples.")
        st.markdown("---")

        # Metrics row
        m = report.as_metrics_dict()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy",           f"{m['accuracy']:.2%}")
        c2.metric("Hallucination rate", f"{m['hallucination_rate']:.2%}")
        c3.metric("Avg latency",        f"{m['avg_latency_s']:.3f}s")
        c4.metric("Avg cost",           f"${m['avg_cost_usd']:.4f}")

        # Per-sample results table
        st.markdown("### Per-sample results")
        import pandas as pd
        rows = []
        for i, r in enumerate(report.results, 1):
            rows.append({
                "#":       i,
                "✓":       "✓" if r.passed else "✗",
                "Input":   str(r.input)[:80],
                "Expected": str(r.expected)[:60],
                "Actual":  r.actual[:60],
                "Latency": f"{r.latency_s:.3f}s",
                "Error":   r.error or "",
            })
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True, hide_index=True)

        # Download report
        st.download_button(
            "⬇  Download report JSON",
            data=json.dumps(m | {
                "prompt": name, "version": version, "model": report.model
            }, indent=2),
            file_name=f"eval_{name}_{version}.json",
            mime="application/json",
        )


# ─────────────────────────────────────────────────────────────
# Tab 3 — Optimize
# ─────────────────────────────────────────────────────────────

def tab_optimize(db_path: str, name: str, version: str):
    st.markdown("## Optimize Prompt")

    col1, col2, col3 = st.columns(3)
    with col1:
        method = st.selectbox("Method", ["llm", "genetic", "dspy"],
                              help="llm: critique-and-rewrite  ·  genetic: evolutionary  ·  dspy: compiled few-shot")
        model  = st.selectbox("Model", ["mock", "gpt-4o", "gpt-4o-mini",
                                         "claude-3-5-sonnet-20241022"],
                              key="opt_model")
    with col2:
        metric = st.selectbox("Metric", ["accuracy", "hallucination_rate",
                                          "avg_cost_usd", "avg_latency_s"])
        eval_model = st.selectbox("Eval model (optional)",
                                   ["(same as model)", "gpt-4o-mini", "mock"],
                                   key="opt_eval_model")
        eval_model = None if eval_model == "(same as model)" else eval_model
    with col3:
        n_candidates  = st.slider("Candidates / gen", 2, 8, 4)
        n_generations = st.slider("Generations",      1, 5, 2)

    test_file = st.file_uploader("Test set (JSON)", type=["json"], key="opt_ts")

    if not test_file:
        st.info("Upload a test set JSON file to optimize.")
        return

    if st.button("⚙  Run Optimization"):
        from prompt_lab import load_prompt, optimize

        test_path = _save_upload(test_file)

        progress_bar = st.progress(0, text="Starting…")
        status_text  = st.empty()

        with st.spinner(f"Optimizing with {method}…"):
            try:
                prompt = load_prompt(name, version=version, db_path=db_path)

                # Fake progress updates (optimization is synchronous)
                for pct, msg in [(10, "Baseline evaluation…"),
                                  (30, f"Generation 1/{n_generations}…"),
                                  (60, f"Generation 2/{n_generations}…")]:
                    progress_bar.progress(pct, text=msg)
                    time.sleep(0.1)

                result = optimize(
                    prompt, test_set=test_path,
                    method=method, metric=metric,
                    model=model, eval_model=eval_model,
                    n_candidates=n_candidates,
                    n_generations=n_generations,
                )
                progress_bar.progress(100, text="Done.")
            except Exception as e:
                st.error(f"Optimization failed: {e}")
                progress_bar.empty()
                return
            finally:
                os.unlink(test_path)

        st.success(
            f"Best version: **{result.best_prompt.version}**  ·  "
            f"{metric} {result.baseline_score:.3f} → **{result.best_score:.3f}** "
            f"({'▲' if result.improvement >= 0 else '▼'}{abs(result.improvement):.3f})"
        )

        # Candidate trace chart
        if result.candidates:
            st.markdown("---")
            st.markdown("### Candidate scores")
            import pandas as pd
            cdf = pd.DataFrame([
                {"generation": c.generation, "score": c.score,
                 "provenance": c.provenance[:40]}
                for c in result.candidates
            ])
            # Add baseline reference line as gen 0
            baseline_row = pd.DataFrame([{
                "generation": 0, "score": result.baseline_score,
                "provenance": "baseline"
            }])
            cdf = pd.concat([baseline_row, cdf], ignore_index=True)
            st.scatter_chart(cdf, x="generation", y="score",
                             use_container_width=True, height=260)

            # Best template
            st.markdown("### Best template")
            st.markdown(
                f'<div class="template-box">{result.best_prompt.template}</div>',
                unsafe_allow_html=True,
            )

        # Download
        st.download_button(
            "⬇  Download result JSON",
            data=json.dumps({
                "method": result.method, "metric": result.metric,
                "baseline": result.baseline_score, "best": result.best_score,
                "improvement": result.improvement,
                "best_version": result.best_prompt.version,
                "best_template": result.best_prompt.template,
            }, indent=2),
            file_name=f"optimize_{name}_{version}.json",
            mime="application/json",
        )


# ─────────────────────────────────────────────────────────────
# Tab 4 — A/B Test
# ─────────────────────────────────────────────────────────────

def tab_ab_test(db_path: str, name: str):
    st.markdown("## A/B Test")

    store    = _get_store(db_path)
    versions = store.load_all(name)

    if len(versions) < 2:
        st.warning("Need at least 2 versions to run an A/B test.")
        return

    version_labels = [v.version for v in versions]

    col1, col2, col3 = st.columns(3)
    with col1:
        va = st.selectbox("Version A", version_labels, index=len(version_labels) - 1)
    with col2:
        vb_options = [v for v in version_labels if v != va]
        vb = st.selectbox("Version B", vb_options, index=0)
    with col3:
        model  = st.selectbox("Model", ["mock", "gpt-4o", "gpt-4o-mini",
                                         "claude-3-5-sonnet-20241022"],
                              key="ab_model")
        metric = st.selectbox("Primary metric",
                              ["accuracy", "hallucination_rate",
                               "avg_cost_usd", "avg_latency_s"],
                              key="ab_metric")

    test_file = st.file_uploader("Test set (JSON)", type=["json"], key="ab_ts")

    if not test_file:
        st.info("Upload a test set JSON file to run the A/B test.")
        return

    if st.button("⚖  Run A/B Test"):
        from prompt_lab import load_prompt
        from prompt_lab.ab_test import ab_test

        test_path = _save_upload(test_file)

        with st.spinner(f"Evaluating {va} and {vb}…"):
            try:
                pa = load_prompt(name, version=va, db_path=db_path)
                pb = load_prompt(name, version=vb, db_path=db_path)
                result = ab_test(
                    pa, pb, test_path,
                    model=model,
                    primary_metric=metric,
                    attach_to_prompts=True,
                )
            except Exception as e:
                st.error(f"A/B test failed: {e}")
                return
            finally:
                os.unlink(test_path)

        mc = result.primary

        # Winner banner
        st.markdown("---")
        if result.winner:
            winner_v = result.winner.version
            st.success(f"**Winner: {winner_v}**  ·  {mc.significance_label}  ·  p = {mc.p_value:.4f}")
        else:
            st.warning(f"No significant winner  ·  {mc.significance_label}  ·  p = {mc.p_value:.4f}")

        # Primary metric comparison
        c1, c2, c3 = st.columns(3)
        c1.metric(f"Score A ({va})", f"{mc.score_a:.4f}")
        c2.metric(f"Score B ({vb})", f"{mc.score_b:.4f}",
                  delta=f"{mc.delta:+.4f}")
        sig_label = "✓ Significant" if mc.significant else "✗ Not significant"
        c3.metric("p-value", f"{mc.p_value:.4f}", delta=sig_label,
                  delta_color="normal" if mc.significant else "off")

        # All metrics table
        st.markdown("---")
        st.markdown("### All metrics")
        import pandas as pd
        rows = []
        for mname, mc2 in result.comparisons.items():
            rows.append({
                "Metric":     mname,
                "A":          f"{mc2.score_a:.4f}",
                "B":          f"{mc2.score_b:.4f}",
                "Δ (B−A)":   f"{'+'if mc2.delta>=0 else ''}{mc2.delta:.4f}",
                "p-value":    f"{mc2.p_value:.4f}",
                "Test":       mc2.test_used,
                "Significant": "✓" if mc2.significant else "",
                "Winner":     mc2.winner,
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        # Template diff side-by-side
        st.markdown("---")
        st.markdown("### Template comparison")
        ta_col, tb_col = st.columns(2)
        with ta_col:
            st.markdown(f"**{va}**")
            st.markdown(f'<div class="template-box">{pa.template}</div>',
                        unsafe_allow_html=True)
        with tb_col:
            st.markdown(f"**{vb}**")
            st.markdown(f'<div class="template-box">{pb.template}</div>',
                        unsafe_allow_html=True)

        # Download
        st.download_button(
            "⬇  Download result JSON",
            data=json.dumps(result.as_dict(), indent=2),
            file_name=f"abtest_{name}_{va}_vs_{vb}.json",
            mime="application/json",
        )


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────

def main():
    # Header
    st.markdown(
        '<h1>⚗ prompt-lab</h1>'
        '<p style="color:#8b949e;font-size:0.85rem;margin-top:-0.5rem;">'
        'Version · Evaluate · Optimize · A/B Test your LLM prompts'
        '</p>',
        unsafe_allow_html=True,
    )
    st.markdown("---")

    db_path, name, version = render_sidebar()

    if not name:
        st.markdown("""
        ### Getting started

        ```bash
        # Create your first prompt
        python3 - <<'EOF'
        from prompt_lab import Prompt
        p = Prompt(
            name="my_prompt",
            template="Summarize this text: {{text}}",
            commit_message="initial version",
        )
        print(p)
        EOF

        # Or use the CLI
        prompt-lab list
        prompt-lab history my_prompt
        ```
        """)
        return

    tab1, tab2, tab3, tab4 = st.tabs(["BROWSE", "EVALUATE", "OPTIMIZE", "A/B TEST"])

    with tab1:
        tab_browse(db_path, name, version)

    with tab2:
        tab_evaluate(db_path, name, version)

    with tab3:
        tab_optimize(db_path, name, version)

    with tab4:
        tab_ab_test(db_path, name)


if __name__ == "__main__":
    main()
