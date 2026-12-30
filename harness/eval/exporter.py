from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def build_eval_payload(
    *,
    suite_name: str,
    primary_model: str,
    fallback_model: str,
    chaos_enabled: bool,
    resilience_score: float,
    baseline_pass_rate: float,
    chaos_pass_rate: float,
    baseline_median_ttft_ms: float,
    chaos_median_ttft_ms: float,
    fallback_rate: float,
    baseline_results: list[dict[str, Any]],
    chaos_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build a serializable dictionary summarizing an evaluation run."""
    cases: list[dict[str, Any]] = []
    for base, chaos in zip(baseline_results, chaos_results):
        cases.append(
            {
                "id": base["id"],
                "baseline_pass": base["pass"],
                "chaos_pass": chaos["pass"],
                "baseline_ttft_ms": round(float(base["ttft_ms"]), 2),
                "chaos_ttft_ms": round(float(chaos["ttft_ms"]), 2),
                "baseline_tokens": int(base["tokens"]),
                "chaos_tokens": int(chaos["tokens"]),
                "chaos_model": chaos["model"],
                "fallback_used": bool(chaos["fallback"]),
                "chaos_notes": chaos["notes"],
            }
        )

    return {
        "suite": suite_name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "primary_model": primary_model,
        "fallback_model": fallback_model,
        "chaos_enabled": chaos_enabled,
        "summary": {
            "resilience_score": round(resilience_score, 1),
            "baseline_pass_rate": round(baseline_pass_rate, 1),
            "chaos_pass_rate": round(chaos_pass_rate, 1),
            "baseline_median_ttft_ms": round(baseline_median_ttft_ms, 1),
            "chaos_median_ttft_ms": round(chaos_median_ttft_ms, 1),
            "fallback_rate": round(fallback_rate, 1),
        },
        "cases": cases,
    }


def export_json(payload: dict[str, Any], output_path: Path) -> Path:
    """Write the evaluation payload to a formatted JSON file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def render_markdown(payload: dict[str, Any]) -> str:
    """Render the evaluation payload as a GitHub-flavored Markdown report."""
    s = payload["summary"]
    lines = [
        f"## agent-chaos Evaluation Report (`{payload['suite']}`)",
        "",
        f"- **Timestamp (UTC):** `{payload['timestamp_utc']}`",
        f"- **Primary Model:** `{payload['primary_model']}`",
        f"- **Fallback Model:** `{payload['fallback_model']}`",
        f"- **Chaos Enabled:** `{payload['chaos_enabled']}`",
        "",
        "### Summary",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| **Resilience Score** | **{s['resilience_score']:.1f} / 100** |",
        f"| Baseline Pass Rate | {s['baseline_pass_rate']:.1f}% |",
        f"| Chaos Pass Rate | {s['chaos_pass_rate']:.1f}% |",
        f"| Baseline Median TTFT | {s['baseline_median_ttft_ms']:.0f} ms |",
        f"| Chaos Median TTFT | {s['chaos_median_ttft_ms']:.0f} ms |",
        f"| Fallback Rate | {s['fallback_rate']:.1f}% |",
        "",
        "### Case Details",
        "",
        "| Case ID | Baseline | Chaos ON | TTFT (Base / Chaos) | Model (Chaos) | Notes (Chaos) |",
        "| :--- | :---: | :---: | :---: | :--- | :--- |",
    ]

    for c in payload["cases"]:
        b_label = "PASS" if c["baseline_pass"] else "FAIL"
        c_label = "PASS" if c["chaos_pass"] else "FAIL"
        lines.append(
            f"| `{c['id']}` | {b_label} | {c_label} | "
            f"{c['baseline_ttft_ms']:.0f} ms / {c['chaos_ttft_ms']:.0f} ms | "
            f"`{c['chaos_model']}` | {c['chaos_notes']} |"
        )

    lines.append("")
    return "\n".join(lines)


def export_markdown(payload: dict[str, Any], output_path: Path) -> Path:
    """Write the evaluation payload as a Markdown report file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(render_markdown(payload), encoding="utf-8")
    return output_path