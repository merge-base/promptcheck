import json
from pathlib import Path
from typing import Optional

import typer

from . import providers, runner
from .stats import paired_bootstrap, regression_pvalue, wilson

app = typer.Typer(no_args_is_help=True, help="pytest for prompts.")


def _line(label: str, k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return f"{label:<28} {k}/{n} = {k / n:5.1%}  95% CI [{lo:.1%}, {hi:.1%}]"


@app.command()
def run(
    suite: Path,
    model: Optional[str] = typer.Option(None, help="Override suite model, e.g. anthropic:claude-haiku-5-5 or mock"),
    judge: Optional[str] = typer.Option(None, help="Model spec for llm_judge assertions"),
    out: Optional[Path] = typer.Option(None, "--out", help="Write results JSON here"),
    min_pass_rate: float = typer.Option(0.0, help="Exit 1 if overall pass rate is below this"),
    no_cache: bool = typer.Option(False, help="Skip the SQLite response cache"),
):
    """Run a suite and print per-case pass rates."""
    s = runner.load_suite(suite)
    spec = model or s.get("model", "mock")
    wrap = (lambda sp, fn: fn) if no_cache else providers.cached
    prov = wrap(spec, providers.get(spec))
    j = runner.make_judge(wrap(judge, providers.get(judge))) if judge else None
    res = runner.run(s, spec, prov, j)
    for c in res["cases"]:
        typer.echo(_line(c["name"], c["passed"], c["n"]))
    typer.echo(_line("OVERALL", res["passed"], res["total"]))
    if out:
        out.write_text(json.dumps(res, indent=2))
    if res["passed"] / res["total"] < min_pass_rate:
        raise typer.Exit(1)


@app.command()
def compare(
    base: Path,
    head: Path,
    alpha: float = typer.Option(0.05, help="Significance level for flagging a regression"),
    method: str = typer.Option("bootstrap", help="bootstrap (case-clustered, paired) or ztest (pooled, optimistic)"),
    iters: int = typer.Option(2000, help="Bootstrap iterations"),
    seed: int = typer.Option(0, help="Bootstrap RNG seed (deterministic CI runs)"),
):
    """Compare two result files. Exit 1 only if head is significantly worse than base."""
    if method not in ("bootstrap", "ztest"):
        raise typer.BadParameter("method must be bootstrap or ztest")
    b, h = json.loads(base.read_text()), json.loads(head.read_text())
    typer.echo(_line(f"base ({b['model']})", b["passed"], b["total"]))
    typer.echo(_line(f"head ({h['model']})", h["passed"], h["total"]))
    hc = {c["name"]: c for c in h["cases"]}
    pairs = [(c, hc[c["name"]]) for c in b["cases"] if c["name"] in hc]
    for c, d in pairs:
        typer.echo(f"  {c['name']:<26} {d['passed'] / d['n'] - c['passed'] / c['n']:+.1%}")
    if len(pairs) < len(b["cases"]) or len(pairs) < len(h["cases"]):
        typer.echo(f"note: only {len(pairs)} cases appear in both files; unmatched cases are ignored")
    if method == "bootstrap" and pairs:
        delta, lo, hi, p = paired_bootstrap(
            [(c["passed"], c["n"]) for c, _ in pairs], [(d["passed"], d["n"]) for _, d in pairs], iters, seed
        )
        typer.echo(f"change = {delta:+.1%}  95% bootstrap CI [{lo:+.1%}, {hi:+.1%}]  (clustered by case, {len(pairs)} cases)")
    else:
        p = regression_pvalue(b["passed"], b["total"], h["passed"], h["total"])
    typer.echo(f"p(head worse than base) = {p:.4f}")
    if p < alpha:
        typer.echo("REGRESSION: statistically significant drop in pass rate")
        raise typer.Exit(1)
    typer.echo("OK: no significant regression")
