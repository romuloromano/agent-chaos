# agent-chaos

> Local-first AI Agent Harness, Chaos Sandbox & Resilience Eval Suite.

**agent-chaos** is a lightweight, developer-friendly framework for stress-testing AI agents before production. It wraps your agent loop with deterministic fault injection, input/output guardrails, local hybrid RAG, hallucination checking, and FinOps token tracking — all running locally on CPU with zero heavy dependencies.

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![CLI](<https://img.shields.io/badge/CLI-Typer%20%2B%20Rich-purple>)

---

## Why agent-chaos?

Most agent frameworks focus on happy-path demos. **agent-chaos** focuses on what happens when things break:

- **LoopEngine (`harness/core/loop_engine.py`)**: State-machine agent loop with SQLite persistence (`agent_chaos.db`), max-step guards, and loop detection.
- **ChaosInjector (`harness/chaos/faults.py`)**: Fault injection middleware (latency spikes, HTTP 500 errors, malformed JSON).
- **FinOpsTracker (`harness/core/finops.py`)**: Token, latency, and estimated cost tracking per run.
- **Guardrails (`harness/guardrails/`)**:
  - `InputFilter`: PII masking (CPF, CNPJ, email, phone, API keys) with reversible vault + prompt injection blocking (EN & PT-BR).
  - `OutputValidator`: Strict Pydantic validation with auto-retry feedback loop.
- **Hybrid RAG & Grounding (`harness/rag/`)**:
  - `HybridSearch`: Lightweight local search combining BM25 + char n-gram cosine similarity via Reciprocal Rank Fusion (RRF).
  - `HallucinationChecker`: Deterministic grounding score and unsupported sentence detection.
- **Eval Runner (`harness/eval/`)**: Runs Baseline vs. Chaos suites and computes a **Resilience Score (0–100)** with color-coded Rich reports.

---

## Quickstart

```bash
git clone [https://github.com/romuloromano/agent-chaos.git](https://github.com/romuloromano/agent-chaos.git)
cd agent-chaos
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e .
```
