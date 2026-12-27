# ✈️ TripMate Agents: learn agent-harness engineering by reading one small app

A deliberately simple multi-agent travel assistant built on **LangGraph**. The business logic is
trivial (a JSON file of fake flights and hotels). Everything *around* the model is the point:

| Harness layer | File | What to learn |
|---|---|---|
| Model **router** | `src/tripmate/harness/router.py` + `config/models.yaml` | Task profile → model, fallback chains, circuit breaker, adaptive upgrade |
| Model **gateway** | `src/tripmate/harness/gateway.py` | Retries, backoff, fallback, token budget, cache, cost, JSON self-correction |
| Providers | `src/tripmate/harness/providers/` | One OpenAI-compatible client for any LLM; scripted offline model; record/replay |
| **Agent loop** | `src/tripmate/harness/agent_loop.py` | think → tool → observe; three stop conditions; typed final output |
| **Tools** | `src/tripmate/harness/tools.py` | Pydantic schemas, side-effect tiers, idempotency, errors-as-data |
| **Guards** | `src/tripmate/harness/guards.py` | Prompt injection (user + tool output), allow-list, budget policy, loop detection |
| **Context** | `src/tripmate/harness/context.py` | Prompt assembly, truncation, compaction |
| Memory | `src/tripmate/harness/memory.py` | Long-term preferences vs short-term graph state |
| **Tracing** | `src/tripmate/harness/tracing.py` | One trace per thread, spans, key redaction |
| Orchestration | `src/tripmate/graph.py` | LangGraph state, reducers, `Send` fan-out, `interrupt` approval, checkpoints |
| **Evals** | `evals/` | Golden sets, pass@k vs pass^k, trajectory checks, safety suite, judge calibration, regression gate |

The project is **spec-driven**: read `.specify/memory/constitution.md` → `specs/001-tripmate-harness/spec.md`
→ `plan.md` → `eval-spec.md` → `tasks.md` before the code. Every module cites the requirement IDs it implements.

```
Browser ─► FastAPI ─► LangGraph:  intake ─► planner ─Send×3─► flights | hotels | itinerary ─► merge
                                     └─► prepare_booking ─► approval_gate (interrupt) ─► confirm
Every LLM call ─► Model Router ─► Model Gateway ─► Groq | OpenRouter | Gemini | Ollama | Anthropic | scripted fake
Every tool call ─► Guards ─► Tool Executor (schema · tier · idempotency) ─► fake inventory
```

## 5-minute quickstart (no API key needed)

```bash
git clone https://github.com/kuldipkumar/tripmate-agents && cd tripmate-agents
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
make demo      # terminal walkthrough: plan -> book -> approve
make dev       # web UI at http://localhost:8000 (chat + live harness trace)
make test      # 21 tests, offline
make eval      # eval suites + regression gate, offline
```
With no keys, every route falls back to the **scripted model**: a deterministic fake LLM that lets
you run, test and evaluate the harness for free. (On Windows without `make`, run the command in the
Makefile directly, e.g. `set PYTHONPATH=src && python -m tripmate.cli`.)

## Use real models (free tiers)

1. `cp .env.example .env` and fill in **only** the keys you have. `.env` is git-ignored.
2. `make models-check` shows which models the router will now pick for each task profile.
3. `make dev` again: the trace panel shows `route ... -> tool-capable (groq/...)`.

| Provider | Get a key | Notes |
|---|---|---|
| **Groq** | https://console.groq.com/keys | Fast; good tool calling. Main model for agents |
| **OpenRouter** | https://openrouter.ai/keys | `:free` models and the `openrouter/free` router; low daily caps without credit |
| **Google Gemini** | https://aistudio.google.com/apikey | Free Flash tier; used for long context and the judge. Free-tier prompts may be used for training (fine here: fake data) |
| **Ollama** | https://ollama.com | Local and unlimited: `ollama pull qwen3:8b`, then set `TRIPMATE_USE_OLLAMA=1` |
| Anthropic | https://console.anthropic.com | Paid; `pip install -e ".[anthropic]"` |

Free-tier limits and model IDs change often. Edit `config/models.yaml` (the only file with model names).
Any OpenAI-compatible endpoint (vLLM, LM Studio, Together, Fireworks…) works by adding a provider there.

## Secrets: this repo is public

* Keys are read only from environment variables (`src/tripmate/settings.py`), never from code or config.
* `.env` is git-ignored; `.env.example` contains names only.
* `pre-commit install` runs **gitleaks** before every commit; CI runs gitleaks on the full history.
* The tracer redacts key-shaped strings and configured key values from every span.
* Turn on GitHub secret scanning and push protection: Settings → Code security.

## Things to try (and what each teaches)

1. **Watch routing**: send the Goa trip, then read the `route` spans. Add a Groq key and watch them change.
2. **Break a provider**: set a wrong `GROQ_API_KEY`. You'll see `model.error` → retries → `model.fallback`.
3. **Prompt injection**: one fake hotel description is poisoned. Find the `guard.injection` span; then click *injection test*.
4. **Human in the loop**: say "book it", stop the server, restart it, then click Approve. The SQLite checkpoint resumes the graph.
5. **Evals with a real model**: `make eval-live` runs every case 3 times. Compare pass@k with pass^k: the gap is flakiness.
6. **Judge blind spots**: `make eval` shows the judge disagrees with humans on `J-06`. Improve `RUBRIC` in `evals/judge.py`.
7. **Swap the framework**: the agent loop is framework-free; only `graph.py` knows LangGraph (see the ADR in `docs/`).

## Repo map
```
.specify/memory/constitution.md   rules every change must follow
specs/001-tripmate-harness/       spec, plan, eval-spec, tasks, contracts
config/models.yaml                routing table (no secrets)
data/inventory.json               fake flights, hotels, attractions
src/tripmate/harness/             THE PART TO LEARN
src/tripmate/agents/              concierge + specialist definitions
src/tripmate/graph.py             LangGraph wiring
src/tripmate/web/                 FastAPI + single-page UI
evals/                            golden sets, checkers, safety, judge, runner, baseline
tests/                            unit + graph + web tests
docs/learning-log.md              what each part teaches, plus Python concepts index
```

MIT licensed. Built as a learning reference, so it is not production code.
