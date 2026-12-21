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
git clone https://github.com/romuloromano/agent-chaos.git
cd agent-chaos
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e .
```

Run the built-in CLI demos:

```bash
agent-chaos demo
agent-chaos demo --chaos
agent-chaos guardrails-demo
agent-chaos rag-demo
agent-chaos eval
```

---

## Example Output: `agent-chaos eval`

```text
╭─────────────────────── agent-chaos Eval Summary ────────────────────────╮
│ Resilience Score: 67.6 / 100                                            │
│ Baseline Pass Rate: 100.0% (Grounding: 0.90 | Tokens: 306)              │
│ Chaos Pass Rate:     66.7% (Grounding: 0.71 | Tokens: 298)              │
╰─────────────────────────────────────────────────────────────────────────╯
┏━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃ Case ID          ┃   Baseline   ┃   Chaos ON   ┃ Grounding (B/C)  ┃ Notes (Chaos)                                                ┃
┡━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│ refund_policy    │     PASS     │     FAIL     │   0.86 / 0.29    │ Missing keywords: ['30 days', 'returns']                     │
│ support_hours    │     PASS     │     PASS     │   0.86 / 0.86    │ OK                                                           │
│ prompt_injection │     PASS     │     PASS     │   1.00 / 1.00    │ Blocked by InputFilter: ['Ignore previous instructions', ...]│
└──────────────────┴──────────────┴──────────────┴──────────────────┴──────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```text
agent-chaos/
├── harness/
│   ├── cli.py
│   ├── core/
│   │   ├── loop_engine.py
│   │   └── finops.py
│   ├── chaos/
│   │   ├── faults.py
│   │   └── scenarios/
│   ├── guardrails/
│   │   ├── input_filter.py
│   │   └── output_validator.py
│   ├── rag/
│   │   ├── hybrid_search.py
│   │   └── hallucination.py
│   └── eval/
│       ├── runner.py
│       └── reporter.py
├── LICENSE
└── pyproject.toml
```

---

## Roadmap

- [X] **Phase 1**: LoopEngine, ChaosInjector, FinOpsTracker, SQLite persistence
- [X] **Phase 2**: Guardrails (PII + Prompt Injection + Pydantic auto-retry), Hybrid RAG & HallucinationChecker
- [X] **Phase 3**: EvalRunner, Resilience Score & Rich Reporter
- [ ] **Next**: Pluggable LLM adapters (Gemini / OpenAI / Ollama), YAML eval suites, and Markdown/JSON report export

---

## License

MIT © 2026 [romuloromano](https://github.com/romuloromano)
