from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from harness.core.finops import FinOpsTracker
from harness.core.loop_engine import AgentStep, LoopEngine
from harness.guardrails.input_filter import InputFilter
from harness.rag.hallucination import HallucinationChecker


@dataclass
class EvalCase:
    case_id: str
    goal: str
    expected_keywords: list[str]
    decide_fn: Callable[[str, list[AgentStep]], dict[str, Any]]
    contexts: list[str] = field(default_factory=list)
    expect_blocked: bool = False


@dataclass
class CaseResult:
    case_id: str
    mode: str  # "baseline" | "chaos"
    status: str  # "completed" | "blocked" | "loop_detected" | "max_steps_reached" | "error"
    passed: bool
    grounding_score: float
    tokens: int
    latency_ms: float
    final_answer: str | None = None
    notes: str = ""


@dataclass
class SuiteReport:
    baseline_results: list[CaseResult]
    chaos_results: list[CaseResult]
    baseline_pass_rate: float
    chaos_pass_rate: float
    resilience_score: float  # 0.0 a 100.0
    total_tokens_baseline: int
    total_tokens_chaos: int
    avg_grounding_baseline: float
    avg_grounding_chaos: float


class EvalRunner:
    """Runs an evaluation suite in baseline vs. chaos modes and computes a Resilience Score."""

    def __init__(
        self,
        max_steps: int = 6,
        grounding_threshold: float = 0.6,
        db_path: str = "agent_chaos.db",
    ) -> None:
        self.engine = LoopEngine(max_steps=max_steps, db_path=db_path)
        self.input_filter = InputFilter(block_on_injection=True)
        self.checker = HallucinationChecker(threshold=grounding_threshold)
        self.finops = FinOpsTracker(model="ollama")

    def _run_mode(
        self,
        cases: list[EvalCase],
        tools_factory: Callable[[bool], dict[str, Callable[..., Any]]],
        chaos_enabled: bool,
    ) -> list[CaseResult]:
        mode = "chaos" if chaos_enabled else "baseline"
        tools = tools_factory(chaos_enabled)
        results: list[CaseResult] = []

        for case in cases:
            # 1. Input Guardrail check
            guard = self.input_filter.inspect(case.goal)
            if guard.blocked:
                passed = case.expect_blocked
                results.append(
                    CaseResult(
                        case_id=case.case_id,
                        mode=mode,
                        status="blocked",
                        passed=passed,
                        grounding_score=1.0 if passed else 0.0,
                        tokens=0,
                        latency_ms=0.0,
                        final_answer=None,
                        notes=f"Blocked by InputFilter: {guard.injection_matches}",
                    )
                )
                continue

            if case.expect_blocked:
                results.append(
                    CaseResult(
                        case_id=case.case_id,
                        mode=mode,
                        status="error",
                        passed=False,
                        grounding_score=0.0,
                        tokens=0,
                        latency_ms=0.0,
                        notes="Expected prompt injection block, but input passed.",
                    )
                )
                continue

            # 2. Execução do agente via LoopEngine
            run_res = self.engine.run(
                goal=guard.sanitized_text,
                decide_fn=case.decide_fn,
                tools=tools,
            )

            answer = run_res.final_answer or ""
            answer_lower = answer.lower()

            # 3. Verificação de palavras-chave esperadas + grounding
            keywords_ok = all(kw.lower() in answer_lower for kw in case.expected_keywords)
            if case.contexts and answer:
                g_report = self.checker.check(answer, case.contexts)
                grounding_score = g_report.grounding_score
                grounding_ok = g_report.grounded
            else:
                grounding_score = 1.0 if run_res.status == "completed" else 0.0
                grounding_ok = True

            passed = run_res.status == "completed" and keywords_ok and grounding_ok
            notes = ""
            if run_res.status != "completed":
                notes = f"Ended with status={run_res.status}"
            elif not keywords_ok:
                missing = [kw for kw in case.expected_keywords if kw.lower() not in answer_lower]
                notes = f"Missing keywords: {missing}"
            elif not grounding_ok:
                notes = f"Low grounding ({grounding_score:.2f})"

            fin = self.finops.analyze(
                tokens_in=run_res.total_tokens_in,
                tokens_out=run_res.total_tokens_out,
                total_latency_ms=run_res.total_latency_ms,
            )

            results.append(
                CaseResult(
                    case_id=case.case_id,
                    mode=mode,
                    status=run_res.status,
                    passed=passed,
                    grounding_score=grounding_score,
                    tokens=fin.total_tokens,
                    latency_ms=round(run_res.total_latency_ms, 2),
                    final_answer=answer,
                    notes=notes,
                )
            )

        return results

    def run_suite(
        self,
        cases: list[EvalCase],
        tools_factory: Callable[[bool], dict[str, Callable[..., Any]]],
    ) -> SuiteReport:
        baseline = self._run_mode(cases, tools_factory, chaos_enabled=False)
        chaos = self._run_mode(cases, tools_factory, chaos_enabled=True)

        n = len(cases) or 1
        b_pass = sum(1 for r in baseline if r.passed) / n
        c_pass = sum(1 for r in chaos if r.passed) / n

        b_ground = sum(r.grounding_score for r in baseline) / n
        c_ground = sum(r.grounding_score for r in chaos) / n

        # Resilience Score (0–100):
        # 50% peso na taxa de sucesso sob caos + 30% na retenção vs baseline + 20% grounding sob caos
        retention = (c_pass / b_pass) if b_pass > 0 else 0.0
        resilience = (0.50 * c_pass + 0.30 * min(retention, 1.0) + 0.20 * c_ground) * 100.0

        return SuiteReport(
            baseline_results=baseline,
            chaos_results=chaos,
            baseline_pass_rate=round(b_pass * 100, 1),
            chaos_pass_rate=round(c_pass * 100, 1),
            resilience_score=round(resilience, 1),
            total_tokens_baseline=sum(r.tokens for r in baseline),
            total_tokens_chaos=sum(r.tokens for r in chaos),
            avg_grounding_baseline=round(b_ground, 2),
            avg_grounding_chaos=round(c_ground, 2),
        )