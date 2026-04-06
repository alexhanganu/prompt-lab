"""
prompt_lab/ui/cli.py

Command-line interface for prompt-lab.

Usage after install:
    prompt-lab --help
    prompt-lab list
    prompt-lab history <prompt-name>
    prompt-lab eval   <prompt-name> --test-set data.json --model gpt-4o
    prompt-lab optimize <prompt-name> --test-set data.json --method llm
    prompt-lab ab-test  <prompt-name> <version-a> <version-b> --test-set data.json

Can also be invoked directly:
    python -m prompt_lab.ui.cli --help
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Optional

import click

# ── rich imports (graceful degradation if not installed) ──────────────────────
try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from rich.text import Text
    from rich import box
    from rich.progress import Progress, SpinnerColumn, TextColumn
    from rich.syntax import Syntax
    _RICH = True
except ImportError:
    _RICH = False

# ─────────────────────────────────────────────────────────────
# Output helpers
# ─────────────────────────────────────────────────────────────

console = Console() if _RICH else None


def _print(msg: str, style: str = ""):
    if _RICH:
        console.print(msg, style=style)
    else:
        print(msg)


def _success(msg: str):
    _print(f"✓  {msg}", style="bold green")


def _warn(msg: str):
    _print(f"⚠  {msg}", style="bold yellow")


def _error(msg: str):
    _print(f"✗  {msg}", style="bold red")
    sys.exit(1)


def _header(title: str):
    if _RICH:
        console.print(Panel(Text(title, justify="center", style="bold white"),
                             style="blue", expand=False))
    else:
        print(f"\n{'═'*50}\n  {title}\n{'═'*50}")


def _section(title: str):
    if _RICH:
        console.rule(f"[bold cyan]{title}[/bold cyan]")
    else:
        print(f"\n── {title} ──")


# ─────────────────────────────────────────────────────────────
# Shared options
# ─────────────────────────────────────────────────────────────

_db_option = lambda f: f  # no-op: --db is now a group-level option

_model_option = click.option(
    "--model", "-m",
    default="gpt-4o",
    show_default=True,
    help="Model for inference: gpt-4o, claude-3-5-sonnet-20241022, mock, …",
    metavar="MODEL",
)

_test_set_option = click.option(
    "--test-set", "-t",
    required=True,
    type=click.Path(exists=True, readable=True),
    help="Path to ground-truth JSON test set.",
    metavar="FILE",
)

_metric_option = click.option(
    "--metric",
    default="accuracy",
    show_default=True,
    help="Metric to optimise / display: accuracy, avg_cost_usd, avg_latency_s, …",
    metavar="METRIC",
)


# ─────────────────────────────────────────────────────────────
# CLI group
# ─────────────────────────────────────────────────────────────

@click.group()
@click.version_option(package_name="prompt-lab", prog_name="prompt-lab")
@click.option(
    "--db",
    default=None,
    envvar="PROMPT_LAB_DB",
    show_envvar=True,
    help="Path to SQLite database (default: prompt_lab.db).",
    metavar="PATH",
)
@click.pass_context
def cli(ctx, db):
    """
    \b
    prompt-lab — Git for prompts.
    Version, test, and optimize your LLM prompts automatically.

    \b
    Quick start:
      prompt-lab list
      prompt-lab history my_prompt
      prompt-lab eval my_prompt --test-set data.json --model gpt-4o
      prompt-lab optimize my_prompt --test-set data.json --method llm
      prompt-lab ab-test my_prompt v1 v3 --test-set data.json
    """
    ctx.ensure_object(dict)
    ctx.obj["db"] = db


# ─────────────────────────────────────────────────────────────
# list
# ─────────────────────────────────────────────────────────────

@cli.command("list")
@click.pass_context
def list_prompts(ctx):
    """List all prompts stored in the database."""
    from prompt_lab.prompt import _get_store
    db = ctx.obj["db"]
    store = _get_store(db)
    names = store.list_prompts()

    if not names:
        _warn("No prompts found in the database.")
        return

    if _RICH:
        table = Table(
            title="Stored Prompts",
            box=box.ROUNDED,
            show_header=True,
            header_style="bold cyan",
            min_width=60,
        )
        table.add_column("Name", style="bold white", no_wrap=True)
        table.add_column("Versions", justify="right")
        table.add_column("Latest", style="dim")
        table.add_column("Best accuracy", justify="right")

        for name in names:
            versions = store.load_all(name)
            latest   = versions[0] if versions else None
            best_acc = max(
                (v.metrics.get("accuracy", -1) for v in versions),
                default=None,
            )
            acc_str = f"{best_acc:.2%}" if best_acc is not None and best_acc >= 0 else "—"
            table.add_row(
                name,
                str(len(versions)),
                latest.version if latest else "—",
                acc_str,
            )
        console.print(table)
    else:
        print(f"\n{'Name':<30} {'Versions':>8}  Latest")
        print("─" * 50)
        for name in names:
            versions = store.load_all(name)
            latest   = versions[0].version if versions else "—"
            print(f"{name:<30} {len(versions):>8}  {latest}")


# ─────────────────────────────────────────────────────────────
# history
# ─────────────────────────────────────────────────────────────

@cli.command("history")
@click.argument("name")
@click.option("--verbose", "-v", is_flag=True, help="Show truncated template for each version.")
@click.pass_context
def history(ctx, name: str, verbose: bool):
    """Show version history for a prompt."""
    from prompt_lab.prompt import _get_store
    db = ctx.obj["db"]
    store = _get_store(db)
    versions = store.load_all(name)

    if not versions:
        _error(f"No prompt named '{name}' found in the database.")

    _header(f"History: {name}")

    if _RICH:
        table = Table(box=box.SIMPLE, show_header=True, header_style="bold cyan", min_width=70)
        table.add_column("Version", style="bold")
        table.add_column("Date")
        table.add_column("SHA", style="dim")
        table.add_column("Message")
        table.add_column("Accuracy", justify="right")
        table.add_column("Cost/sample", justify="right")

        for pv in versions:
            acc = pv.metrics.get("accuracy")
            cost = pv.metrics.get("avg_cost_usd")
            acc_str  = f"[green]{acc:.2%}[/green]" if acc is not None else "[dim]—[/dim]"
            cost_str = f"${cost:.4f}" if cost is not None else "[dim]—[/dim]"
            table.add_row(
                pv.version,
                pv.created_at[:10],
                pv.sha,
                (pv.commit_message[:40] + "…") if len(pv.commit_message) > 40 else pv.commit_message,
                acc_str,
                cost_str,
            )
            if verbose:
                preview = pv.template[:120].replace("\n", " ").strip()
                console.print(f"   [dim italic]└─ {preview}…[/dim italic]")

        console.print(table)
    else:
        print(f"\n{'Version':<10} {'Date':<12} {'SHA':<10} {'Message':<35} {'Acc':>6}")
        print("─" * 75)
        for pv in versions:
            acc = pv.metrics.get("accuracy")
            acc_str = f"{acc:.2%}" if acc is not None else "—"
            print(
                f"{pv.version:<10} {pv.created_at[:10]:<12} {pv.sha:<10} "
                f"{pv.commit_message[:34]:<35} {acc_str:>6}"
            )
            if verbose:
                print(f"   └─ {pv.template[:100].strip()!r}…")


# ─────────────────────────────────────────────────────────────
# eval
# ─────────────────────────────────────────────────────────────

@cli.command("eval")
@click.argument("name")
@click.option("--version", "-V", default=None, help="Prompt version (default: latest).")
@_test_set_option
@_model_option
@_metric_option
@click.option("--max-samples", default=None, type=int,
              help="Truncate test set to N samples.", metavar="N")
@click.option("--verbose", "-v", is_flag=True, help="Print per-sample progress.")
@click.option("--output", "-o", default=None,
              help="Save EvalReport JSON to this file.", metavar="FILE")
@click.pass_context
def eval_cmd(
    ctx,
    name: str,
    version: Optional[str],
    test_set: str,
    model: str,
    metric: str,
    max_samples: Optional[int],
    verbose: bool,
    output: Optional[str],
):
    """Evaluate a prompt against a ground-truth test set."""
    from prompt_lab import load_prompt, evaluate
    db = ctx.obj["db"]

    try:
        prompt = load_prompt(name, version=version, db_path=db)
    except KeyError as e:
        _error(str(e))

    _header(f"Evaluating: {name} @ {prompt.version}")
    _print(f"  Model    : [bold]{model}[/bold]" if _RICH else f"  Model: {model}")
    _print(f"  Test set : {test_set}")
    _print("")

    with (_spinner(f"Running {model}…") if _RICH else _noop()):
        try:
            report = evaluate(
                prompt, test_set,
                model=model,
                max_samples=max_samples,
                verbose=verbose,
                attach_to_prompt=True,
            )
        except Exception as e:
            _error(f"Evaluation failed: {e}")

    _render_eval_report(report)

    if output:
        _save_json(report.as_metrics_dict() | {
            "prompt_name": report.prompt_name,
            "prompt_version": report.prompt_version,
            "model": report.model,
        }, output)
        _success(f"Report saved to {output}")


# ─────────────────────────────────────────────────────────────
# optimize
# ─────────────────────────────────────────────────────────────

@cli.command("optimize")
@click.argument("name")
@click.option("--version", "-V", default=None, help="Starting version (default: latest).")
@_test_set_option
@_model_option
@click.option("--eval-model", default=None,
              help="Separate (cheaper) model for evaluation.", metavar="MODEL")
@click.option("--method", default="llm", show_default=True,
              type=click.Choice(["llm", "genetic", "dspy"], case_sensitive=False),
              help="Optimization method.")
@_metric_option
@click.option("--n-candidates", default=4, show_default=True, type=int,
              help="Candidate templates per generation.", metavar="N")
@click.option("--n-generations", default=3, show_default=True, type=int,
              help="Number of optimization rounds.", metavar="N")
@click.option("--seed", default=None, type=int,
              help="Random seed (genetic optimizer).", metavar="INT")
@click.option("--verbose", "-v", is_flag=True)
@click.option("--output", "-o", default=None,
              help="Save OptimizationResult JSON to this file.", metavar="FILE")
@click.pass_context
def optimize_cmd(
    ctx,
    name: str,
    version: Optional[str],
    test_set: str,
    model: str,
    eval_model: Optional[str],
    method: str,
    metric: str,
    n_candidates: int,
    n_generations: int,
    seed: Optional[int],
    verbose: bool,
    output: Optional[str],
):
    """Auto-optimize a prompt using LLM, genetic, or DSPy methods."""
    from prompt_lab import load_prompt, optimize
    db = ctx.obj["db"]

    try:
        prompt = load_prompt(name, version=version, db_path=db)
    except KeyError as e:
        _error(str(e))

    _header(f"Optimizing: {name} @ {prompt.version}")
    _print(f"  Method      : [bold]{method}[/bold]" if _RICH else f"  Method: {method}")
    _print(f"  Model       : {model}")
    _print(f"  Eval model  : {eval_model or model}")
    _print(f"  Metric      : {metric}")
    _print(f"  Generations : {n_generations}  ×  {n_candidates} candidates")
    _print("")

    kwargs = {}
    if seed is not None:
        kwargs["seed"] = seed

    with (_spinner(f"Optimizing with {method}…") if _RICH else _noop()):
        try:
            result = optimize(
                prompt,
                test_set=test_set,
                method=method,
                metric=metric,
                model=model,
                eval_model=eval_model,
                n_candidates=n_candidates,
                n_generations=n_generations,
                verbose=verbose,
                **kwargs,
            )
        except Exception as e:
            _error(f"Optimization failed: {e}")

    _render_optimize_result(result)

    if output:
        _save_json({
            "method": result.method,
            "metric": result.metric,
            "baseline_score": result.baseline_score,
            "best_score": result.best_score,
            "improvement": result.improvement,
            "best_version": result.best_prompt.version,
            "n_candidates": len(result.candidates),
        }, output)
        _success(f"Result saved to {output}")


# ─────────────────────────────────────────────────────────────
# ab-test
# ─────────────────────────────────────────────────────────────

@cli.command("ab-test")
@click.argument("name")
@click.argument("version_a")
@click.argument("version_b")
@_test_set_option
@_model_option
@_metric_option
@click.option("--max-samples", default=None, type=int, metavar="N")
@click.option("--verbose", "-v", is_flag=True)
@click.option("--output", "-o", default=None, metavar="FILE",
              help="Save ABTestResult JSON to this file.")
@click.pass_context
def ab_test_cmd(
    ctx,
    name: str,
    version_a: str,
    version_b: str,
    test_set: str,
    model: str,
    metric: str,
    max_samples: Optional[int],
    verbose: bool,
    output: Optional[str],
):
    """
    Statistical A/B test between two prompt versions.

    \b
    Example:
      prompt-lab ab-test biomarker_extraction v1 v4 \\
        --test-set data/papers.json --model gpt-4o
    """
    from prompt_lab import load_prompt
    from prompt_lab.ab_test import ab_test
    db = ctx.obj["db"]

    try:
        pa = load_prompt(name, version=version_a, db_path=db)
        pb = load_prompt(name, version=version_b, db_path=db)
    except KeyError as e:
        _error(str(e))

    _header(f"A/B Test: {name}  {version_a} vs {version_b}")
    _print(f"  Model    : [bold]{model}[/bold]" if _RICH else f"  Model: {model}")
    _print(f"  Metric   : {metric}")
    _print("")

    with (_spinner("Running A/B test…") if _RICH else _noop()):
        try:
            result = ab_test(
                pa, pb, test_set,
                model=model,
                primary_metric=metric,
                max_samples=max_samples,
                verbose=False,
                attach_to_prompts=True,
            )
        except Exception as e:
            _error(f"A/B test failed: {e}")

    _render_ab_result(result)

    if output:
        _save_json(result.as_dict(), output)
        _success(f"Result saved to {output}")


# ─────────────────────────────────────────────────────────────
# show (show a single prompt's current template)
# ─────────────────────────────────────────────────────────────

@cli.command("show")
@click.argument("name")
@click.option("--version", "-V", default=None, help="Version to show (default: latest).")
@click.pass_context
def show_cmd(ctx, name: str, version: Optional[str]):
    """Show the template for a prompt version."""
    from prompt_lab import load_prompt
    db = ctx.obj["db"]

    try:
        prompt = load_prompt(name, version=version, db_path=db)
    except KeyError as e:
        _error(str(e))

    _header(f"{name} @ {prompt.version}")
    _print(f"  SHA      : {prompt.sha}")
    _print(f"  Created  : {prompt.version}")
    _print(f"  Variables: {prompt.variables or '(none)'}")
    _print("")

    if _RICH:
        syntax = Syntax(prompt.template, "text", theme="monokai",
                        word_wrap=True, background_color="default")
        console.print(Panel(syntax, title="Template", border_style="dim"))
    else:
        print("─" * 50)
        print(prompt.template)
        print("─" * 50)

    if prompt.metrics:
        _section("Metrics")
        for k, v in prompt.metrics.items():
            if isinstance(v, float):
                _print(f"  {k:<24}: {v:.4f}")
            else:
                _print(f"  {k:<24}: {v}")


# ─────────────────────────────────────────────────────────────
# Render helpers
# ─────────────────────────────────────────────────────────────

def _render_eval_report(report):
    from prompt_lab.evaluator import EvalReport

    _section("Results")
    metrics = report.as_metrics_dict()

    if _RICH:
        table = Table(box=box.SIMPLE, show_header=False, min_width=45)
        table.add_column("Metric", style="cyan", min_width=24)
        table.add_column("Value", justify="right")

        _color_val = {
            "accuracy": lambda v: f"[bold green]{v:.2%}[/bold green]" if v >= 0.8
                                   else (f"[yellow]{v:.2%}[/yellow]" if v >= 0.5
                                         else f"[red]{v:.2%}[/red]"),
            "hallucination_rate": lambda v: f"[red]{v:.2%}[/red]" if v > 0.1 else f"[green]{v:.2%}[/green]",
            "error_rate": lambda v: f"[red]{v:.2%}[/red]" if v > 0 else f"[green]{v:.2%}[/green]",
        }

        for k, v in metrics.items():
            if k == "n_samples":
                table.add_row("samples evaluated", str(int(v)))
            elif isinstance(v, float):
                fmt = _color_val.get(k, lambda x: f"{x:.4f}")
                table.add_row(k, fmt(v))
            else:
                table.add_row(k, str(v))

        console.print(table)
    else:
        print(report.summary())


def _render_optimize_result(result):
    _section("Optimization Result")

    direction = "▲" if result.improvement >= 0 else "▼"
    improvement_pct = abs(result.improvement / result.baseline_score * 100) if result.baseline_score else 0

    if _RICH:
        table = Table(box=box.SIMPLE, show_header=False, min_width=50)
        table.add_column("Field", style="cyan", min_width=24)
        table.add_column("Value", justify="right")

        table.add_row("Method", result.method)
        table.add_row("Metric", result.metric)
        table.add_row("Baseline score", f"{result.baseline_score:.4f}")
        table.add_row("Best score",
                      f"[bold green]{result.best_score:.4f}[/bold green]")
        table.add_row("Improvement",
                      f"[bold]{direction} {abs(result.improvement):.4f}  ({improvement_pct:.1f}%)[/bold]")
        table.add_row("Candidates tried", str(len(result.candidates)))
        table.add_row("Best version", f"[bold]{result.best_prompt.version}[/bold]")
        console.print(table)

        # Candidate trace
        if result.candidates:
            _section("Candidate trace")
            ctable = Table(box=box.SIMPLE, header_style="bold cyan", min_width=70)
            ctable.add_column("Gen", justify="right", width=4)
            ctable.add_column("Score", justify="right", width=8)
            ctable.add_column("Δ baseline", justify="right", width=10)
            ctable.add_column("Provenance")

            for c in sorted(result.candidates, key=lambda x: x.score, reverse=True)[:10]:
                delta = c.score - result.baseline_score
                d_str = f"{'+'if delta >= 0 else ''}{delta:.4f}"
                d_color = "green" if delta > 0 else ("red" if delta < 0 else "dim")
                ctable.add_row(
                    str(c.generation),
                    f"{c.score:.4f}",
                    f"[{d_color}]{d_str}[/{d_color}]",
                    c.provenance[:55],
                )
            console.print(ctable)
    else:
        print(result.summary())


def _render_ab_result(result):
    _section("A/B Test Results")

    mc = result.primary
    winner_style = "bold green" if result.winner else "dim"

    if _RICH:
        # Primary metric panel
        direction = "▲" if mc.delta > 0 else ("▼" if mc.delta < 0 else "=")
        sig_str = (
            f"[green]✓ {mc.significance_label}[/green]"
            if mc.significant
            else f"[yellow]✗ {mc.significance_label}[/yellow]"
        )

        table = Table(box=box.SIMPLE, show_header=False, min_width=55)
        table.add_column("Field", style="cyan", min_width=22)
        table.add_column("Value", justify="right")

        table.add_row("Primary metric", f"[bold]{result.primary_metric}[/bold]")
        table.add_row(f"Score A ({result.prompt_a.version})", f"{mc.score_a:.4f}")
        table.add_row(f"Score B ({result.prompt_b.version})", f"{mc.score_b:.4f}")
        table.add_row("Δ (B − A)",
                      f"[bold]{direction} {abs(mc.delta):.4f}[/bold]")
        table.add_row("p-value", f"{mc.p_value:.4f}")
        table.add_row("Significance", sig_str)
        table.add_row(
            "Winner",
            f"[{winner_style}]{result.winner_label}[/{winner_style}]",
        )
        console.print(table)

        # Secondary metrics
        secondary = {k: v for k, v in result.comparisons.items()
                     if k != result.primary_metric}
        if secondary:
            _section("Secondary metrics")
            st = Table(box=box.SIMPLE, header_style="bold cyan", min_width=65)
            st.add_column("Metric", min_width=22)
            st.add_column("A", justify="right")
            st.add_column("B", justify="right")
            st.add_column("Δ", justify="right")
            st.add_column("p", justify="right")
            st.add_column("sig", justify="center", width=4)

            for mname, mc2 in secondary.items():
                d = mc2.delta
                d_color = "green" if (d > 0) == mc2.higher_is_better else "red"
                st.add_row(
                    mname,
                    f"{mc2.score_a:.4f}",
                    f"{mc2.score_b:.4f}",
                    f"[{d_color}]{'+'if d>=0 else ''}{d:.4f}[/{d_color}]",
                    f"{mc2.p_value:.4f}",
                    "✓" if mc2.significant else "",
                )
            console.print(st)
    else:
        print(result.summary())


# ─────────────────────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────────────────────

def _save_json(data: dict, path: str):
    Path(path).write_text(json.dumps(data, indent=2))


class _noop:
    """Context manager that does nothing (fallback when rich not available)."""
    def __enter__(self): return self
    def __exit__(self, *_): pass


def _spinner(label: str):
    """Return a rich Progress spinner context manager."""
    return Progress(
        SpinnerColumn(),
        TextColumn(f"[progress.description]{label}"),
        transient=True,
    )


@cli.command("ui")
@click.option("--port", default=8501, show_default=True, type=int,
              help="Port to run Streamlit on.")
@click.pass_context
def ui_cmd(ctx, port: int):
    """Launch the Streamlit GUI."""
    import subprocess
    app_path = Path(__file__).parent / "streamlit_app.py"
    db = ctx.obj.get("db") or os.environ.get("PROMPT_LAB_DB", "prompt_lab.db")
    env = os.environ.copy()
    env["PROMPT_LAB_DB"] = db
    _print(f"Launching prompt-lab UI on http://localhost:{port}")
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", str(app_path),
         "--server.port", str(port), "--server.headless", "true"],
        env=env,
    )


# ─────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────

def main():
    cli()


if __name__ == "__main__":
    main()
