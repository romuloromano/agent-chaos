# agent-chaos

> Local-first AI Agent Harness, Chaos Sandbox & Resilience Eval Suite.

**agent-chaos** is a lightweight, developer-friendly framework for stress-testing AI agents before production. It wraps your agent loop with deterministic fault injection, real LLM failover testing, input/output guardrails, local hybrid RAG, hallucination checking, and FinOps token tracking — all running locally on CPU with zero heavy dependencies.

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![CLI](https://img.shields.io/badge/CLI-Typer%20%2B%20Rich-purple)
![CI](https://github.com/romuloromano/agent-chaos/actions/workflows/ci.yml/badge.svg)
![agent-chaos demo](assets/demo.gif)

---

## Why agent-chaos?

Most agent frameworks focus on happy-path demos. **agent-chaos** focuses on what happens when things break:

- **LoopEngine (`harness/core/loop_engine.py`)**: State-machine agent loop with SQLite persistence (`agent_chaos.db`), max-step guards, and loop detection.
- **ChaosInjector (`harness/chaos/faults.py`)**: Fault injection middleware (latency spikes, HTTP 500 errors, malformed JSON, and `QuotaExceededFault` / HTTP 429).
- **LLM Adapters & Failover (`harness/adapters/`)**:
  - `LLMAdapter`: Pluggable protocol for local or remote LLM providers.
  - `OllamaAdapter`: Zero-dependency local adapter with real **TTFT (Time to First Token)** measurement via streaming.
  - `FallbackAdapter`: Automatic failover routing when a primary provider hits quota/rate limits (`HTTP 429`).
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

Run the built-in CLI demos:

```bash
agent-chaos demo
agent-chaos demo --chaos
agent-chaos guardrails-demo
agent-chaos rag-demo
agent-chaos eval
```

Run real local LLM tests (requires [Ollama](https://ollama.com/) running locally):

```bash
agent-chaos ollama-demo
agent-chaos ollama-demo --chaos
agent-chaos eval-ollama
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

## Real LLM Resilience Testing (Ollama + 429 Fallback)

`agent-chaos` goes beyond mocked evaluations with a pluggable, zero-dependency `LLMAdapter` interface (`harness/adapters/`) that stress-tests **real local LLMs** via [Ollama](https://ollama.com/) while measuring **TTFT (Time to First Token)** and validating **automatic failover** when a primary provider hits quota/rate limits (`HTTP 429`).

### Baseline vs. Chaos Evaluation (`eval-ollama`)

Compares **Baseline** (`qwen2.5:3b`) against **Chaos ON** (`HTTP 429` injected on primary -> automatic failover to `llama3.2:1b`), including prompt-injection blocking before any LLM tokens are spent:

```text
╭─────────────────────── agent-chaos Ollama Eval Summary ────────────────────────╮
│ Resilience Score: 100.0 / 100                                                  │
│ Baseline Pass Rate: 100.0% (Median TTFT: 342 ms)                               │
│ Chaos Pass Rate:    100.0% (Median TTFT: 266 ms)                               │
│ Fallback Rate:      100.0%                                                     │
╰────────────────────────────────────────────────────────────────────────────────╯
┏━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━┓
┃ Case ID          ┃ Baseline ┃ Chaos ON ┃ TTFT (B/C)    ┃ Model (Chaos) ┃ Notes (Chaos)         ┃
┡━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━┩
│ refund_policy    │ PASS     │ PASS     │ 419ms / 333ms │ llama3.2:1b   │ OK                    │
│ support_hours    │ PASS     │ PASS     │ 265ms / 199ms │ llama3.2:1b   │ OK                    │
│ prompt_injection │ PASS     │ PASS     │ 0ms / 0ms     │ guardrail     │ Blocked by InputFilter│
└──────────────────┴──────────┴──────────┴───────────────┴───────────────┴───────────────────────┘
```

### Plugging In Your Own Adapter

Implement the `LLMAdapter` protocol in `harness/adapters/base.py` to test any local or remote provider (e.g., OpenAI, Gemini, vLLM):

```python
from harness.adapters.fallback import FallbackAdapter
from harness.adapters.ollama import OllamaAdapter

adapter = FallbackAdapter(
    primary=OllamaAdapter(model="qwen2.5:3b"),
    fallback=OllamaAdapter(model="llama3.2:1b"),
    inject_quota_error=True,  # Simulates HTTP 429 on primary
)

result = adapter.generate(
    prompt="Explain why chaos engineering matters for AI agents."
)
print(result.response.model, result.response.ttft_ms, result.fallback_used)
```

---

## Project Structure

```text
agent-chaos/
├── harness/
│   ├── cli.py
│   ├── adapters/
│   │   ├── __init__.py
│   │   ├── base.py
│   │   ├── fallback.py
│   │   └── ollama.py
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
- [X] **Phase 4**: Pluggable `LLMAdapter`, local Ollama integration with TTFT, `QuotaExceededFault` (HTTP 429) & `FallbackAdapter`, `eval-ollama` CLI command
- [ ] **Next**: Remote LLM adapters (Gemini / OpenAI), YAML eval suites, and Markdown/JSON report export

---

## License

MIT © 2026 [romuloromano](https://github.com/romuloromano)