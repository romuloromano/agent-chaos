from __future__ import annotations

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from harness.eval.runner import SuiteReport


def _score_color(score: float) -> str:
    if score >= 80:
        return "green"
    if score >= 50:
        return "yellow"
    return "red"


def render_report(report: SuiteReport, console: Console | None = None) -> None:
    """Prints a color-coded Baseline vs. Chaos Resilience report using Rich."""
    console = console or Console()
    color = _score_color(report.resilience_score)

    console.print(
        Panel.fit(
            f"[bold]Resilience Score:[/bold] [{color}]{report.resilience_score:.1f} / 100[/{color}]\n"
            f"[bold]Baseline Pass Rate:[/bold] {report.baseline_pass_rate:.1f}% "
            f"(Grounding: {report.avg_grounding_baseline:.2f} | Tokens: {report.total_tokens_baseline})\n"
            f"[bold]Chaos Pass Rate:[/bold]    {report.chaos_pass_rate:.1f}% "
            f"(Grounding: {report.avg_grounding_chaos:.2f} | Tokens: {report.total_tokens_chaos})",
            title="agent-chaos Eval Summary",
            border_style=color,
        )
    )

    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Case ID", width=18)
    table.add_column("Baseline", justify="center", width=12)
    table.add_column("Chaos ON", justify="center", width=12)
    table.add_column("Grounding (B/C)", justify="center", width=16)
    table.add_column("Notes (Chaos)")

    for b_res, c_res in zip(report.baseline_results, report.chaos_results, strict=True):
        b_badge = "[green]PASS[/green]" if b_res.passed else "[red]FAIL[/red]"
        c_badge = "[green]PASS[/green]" if c_res.passed else "[red]FAIL[/red]"
        table.add_row(
            b_res.case_id,
            b_badge,
            c_badge,
            f"{b_res.grounding_score:.2f} / {c_res.grounding_score:.2f}",
            c_res.notes or "OK",
        )

    console.print(table)