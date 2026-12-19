from __future__ import annotations

import hashlib
import json
import sqlite3
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class AgentStep:
    step_index: int
    action: str  # "tool_call" | "final_answer" | "halt"
    tool_name: str | None = None
    tool_args: dict[str, Any] | None = None
    observation: str | None = None
    latency_ms: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    error: str | None = None


@dataclass
class RunResult:
    run_id: str
    status: str  # "completed" | "max_steps_reached" | "loop_detected" | "error"
    final_answer: str | None = None
    steps: list[AgentStep] = field(default_factory=list)
    total_tokens_in: int = 0
    total_tokens_out: int = 0
    total_latency_ms: float = 0.0


class LoopEngine:
    """Deterministic state machine for running AI agents safely with checkpoints."""

    def __init__(
        self,
        max_steps: int = 8,
        max_repeated_calls: int = 2,
        db_path: str | Path = "agent_chaos.db",
    ) -> None:
        self.max_steps = max_steps
        self.max_repeated_calls = max_repeated_calls
        self.db_path = Path(db_path)
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    goal TEXT NOT NULL,
                    final_answer TEXT,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS steps (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    step_index INTEGER NOT NULL,
                    action TEXT NOT NULL,
                    tool_name TEXT,
                    tool_args TEXT,
                    observation TEXT,
                    latency_ms REAL,
                    tokens_in INTEGER,
                    tokens_out INTEGER,
                    error TEXT,
                    FOREIGN KEY (run_id) REFERENCES runs (run_id)
                )
                """
            )

    def _save_run(self, run_id: str, status: str, goal: str, final_answer: str | None) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO runs (run_id, status, goal, final_answer, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (run_id, status, goal, final_answer, time.time()),
            )

    def _save_step(self, run_id: str, step: AgentStep) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO steps (
                    run_id, step_index, action, tool_name, tool_args,
                    observation, latency_ms, tokens_in, tokens_out, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    step.step_index,
                    step.action,
                    step.tool_name,
                    json.dumps(step.tool_args, ensure_ascii=False) if step.tool_args else None,
                    step.observation,
                    step.latency_ms,
                    step.tokens_in,
                    step.tokens_out,
                    step.error,
                ),
            )

    @staticmethod
    def _call_signature(tool_name: str, tool_args: dict[str, Any]) -> str:
        payload = json.dumps({"tool": tool_name, "args": tool_args}, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def run(
        self,
        goal: str,
        decide_fn: Callable[[str, list[AgentStep]], dict[str, Any]],
        tools: dict[str, Callable[..., Any]],
        run_id: str | None = None,
    ) -> RunResult:
        """
        Execute an agent loop with strict step limits, loop detection, and SQLite checkpoints.

        `decide_fn(goal, history)` must return a dict matching one of:
        - {"action": "tool_call", "tool_name": "...", "tool_args": {...}, "tokens_in": 0, "tokens_out": 0}
        - {"action": "final_answer", "answer": "...", "tokens_in": 0, "tokens_out": 0}
        """
        run_id = run_id or str(uuid.uuid4())[:8]
        result = RunResult(run_id=run_id, status="running")
        self._save_run(run_id, result.status, goal, None)

        recent_signatures: list[str] = []

        for step_idx in range(1, self.max_steps + 1):
            t0 = time.perf_counter()
            decision = decide_fn(goal, result.steps)
            action = decision.get("action")
            tokens_in = int(decision.get("tokens_in", 0))
            tokens_out = int(decision.get("tokens_out", 0))

            if action == "final_answer":
                latency = (time.perf_counter() - t0) * 1000
                answer = str(decision.get("answer", ""))
                step = AgentStep(
                    step_index=step_idx,
                    action="final_answer",
                    observation=answer,
                    latency_ms=latency,
                    tokens_in=tokens_in,
                    tokens_out=tokens_out,
                )
                self._record(result, step)
                result.status = "completed"
                result.final_answer = answer
                self._save_run(run_id, result.status, goal, answer)
                return result

            if action == "tool_call":
                tool_name = str(decision.get("tool_name", ""))
                tool_args = dict(decision.get("tool_args") or {})
                sig = self._call_signature(tool_name, tool_args)
                recent_signatures.append(sig)

                # Detecção de loop: mesma tool + mesmos args repetidos em sequência
                if (
                    len(recent_signatures) >= self.max_repeated_calls
                    and len(set(recent_signatures[-self.max_repeated_calls :])) == 1
                ):
                    latency = (time.perf_counter() - t0) * 1000
                    err_msg = (
                        f"Loop detected: tool '{tool_name}' called "
                        f"{self.max_repeated_calls}x consecutively with identical arguments."
                    )
                    step = AgentStep(
                        step_index=step_idx,
                        action="halt",
                        tool_name=tool_name,
                        tool_args=tool_args,
                        latency_ms=latency,
                        tokens_in=tokens_in,
                        tokens_out=tokens_out,
                        error=err_msg,
                    )
                    self._record(result, step)
                    result.status = "loop_detected"
                    self._save_run(run_id, result.status, goal, None)
                    return result

                tool_fn = tools.get(tool_name)
                error: str | None = None
                observation: str | None = None

                if tool_fn is None:
                    error = f"Unknown tool: '{tool_name}'"
                    observation = f"ERROR: {error}"
                else:
                    try:
                        out = tool_fn(**tool_args)
                        observation = (
                            out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)
                        )
                    except Exception as exc:
                        error = f"{type(exc).__name__}: {exc}"
                        observation = f"ERROR: {error}"

                latency = (time.perf_counter() - t0) * 1000
                step = AgentStep(
                    step_index=step_idx,
                    action="tool_call",
                    tool_name=tool_name,
                    tool_args=tool_args,
                    observation=observation,
                    latency_ms=latency,
                    tokens_in=tokens_in,
                    tokens_out=tokens_out,
                    error=error,
                )
                self._record(result, step)
                continue

            # Ação inválida retornada pelo agente/LLM
            latency = (time.perf_counter() - t0) * 1000
            step = AgentStep(
                step_index=step_idx,
                action="halt",
                latency_ms=latency,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                error=f"Invalid action: {action!r}",
            )
            self._record(result, step)
            result.status = "error"
            self._save_run(run_id, result.status, goal, None)
            return result

        result.status = "max_steps_reached"
        self._save_run(run_id, result.status, goal, None)
        return result

    def _record(self, result: RunResult, step: AgentStep) -> None:
        result.steps.append(step)
        result.total_tokens_in += step.tokens_in
        result.total_tokens_out += step.tokens_out
        result.total_latency_ms += step.latency_ms
        self._save_step(result.run_id, step)