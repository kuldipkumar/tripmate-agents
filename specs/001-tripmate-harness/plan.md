# Implementation plan 001: how we build it

Traces to `spec.md`. Must comply with `.specify/memory/constitution.md`.

## 1. Architecture

```
 Browser (single HTML page)
   │  POST /chat, GET /stream (SSE), POST /approve
   ▼
 FastAPI app ─────────────────────────────────────────────────────────────┐
   │                                                                       │
   ▼                                                                       │
 LangGraph StateGraph (checkpointed per thread_id: SQLite)                 │
   ┌──────────┐   brief    ┌────────────┐                                  │
   │ Concierge│──────────► │ Flights    │──┐                               │
   │ (super-  │──────────► │ Hotels     │  │ typed results                 │
   │  visor)  │──────────► │ Itinerary  │  │                               │
   │          │◄───────────│ Booking ───┼──┘─► interrupt() ─► human approve │
   └────┬─────┘            └─────┬──────┘                                  │
        │ every LLM call         │ every tool call                         │
        ▼                        ▼                                         │
 ┌──────────────── HARNESS ──────────────────────────────────────────┐    │
 │ Model Router ─► Model Gateway ─► providers (OpenAI-compat /       │    │
 │   (profile→model)   (budget, retry,      Anthropic / scripted fake)│    │
 │                      cache, cost)                                  │    │
 │ Tool Executor (schema, tier, idempotency) · Guards (input/output/  │    │
 │ policy/loop) · Context Manager (assemble, compact, truncate)       │    │
 │ Memory (graph state + preferences store) · Tracer (JSONL + SSE)    │    │
 └────────────────────────────────────────────────────────────────────┘    │
 Eval harness (offline): golden sets → runner → checkers/judge → gate ◄────┘
```

### Two different "routers": don't mix them up
| | **Agent routing** | **Model routing** |
|---|---|---|
| Question | *Which agent* handles this step? | *Which model* serves this LLM call? |
| Where | Concierge node + LangGraph conditional edges | `harness/router.py`, called by the gateway |
| Decided by | The LLM (plan) + graph edges | Config rules + optional difficulty classifier |
| Example | "need flights" → Flights agent | `tool_use` → `groq/gpt-oss-120b`, fallback `openrouter/…:free` |

## 2. Model router design (FR-010..014)

**Routing table** (`config/models.yaml`, the only place model names appear):
```yaml
providers:
  groq:        {kind: openai_compat, base_url: https://api.groq.com/openai/v1, api_key_env: GROQ_API_KEY}
  openrouter:  {kind: openai_compat, base_url: https://openrouter.ai/api/v1,   api_key_env: OPENROUTER_API_KEY}
  gemini:      {kind: openai_compat, base_url: https://generativelanguage.googleapis.com/v1beta/openai/, api_key_env: GEMINI_API_KEY}
  ollama:      {kind: openai_compat, base_url: http://localhost:11434/v1, api_key_env: null}
  anthropic:   {kind: anthropic, api_key_env: ANTHROPIC_API_KEY}
  fake:        {kind: scripted}

models:            # alias → provider + id + capabilities + cost tier
  fast-small:   {provider: groq,       id: llama-3.1-8b-instant, tools: true, tier: cheap}
  tool-capable: {provider: groq,       id: openai/gpt-oss-120b,  tools: true, tier: mid}
  free-router:  {provider: openrouter, id: openrouter/free,      tools: true, tier: cheap}
  long-context: {provider: gemini,     id: <flash model>,        tools: true, tier: cheap}
  local:        {provider: ollama,     id: qwen3:8b,             tools: true, tier: free}

routes:            # task profile → ordered fallback chain
  classify:  [fast-small, free-router, local]
  extract:   [fast-small, free-router, local]
  plan:      [tool-capable, long-context, free-router]
  tool_use:  [tool-capable, free-router, local]
  summarise: [fast-small, long-context]
  judge:     [long-context, tool-capable]     # judge ≠ the model being judged where possible
adaptive:
  enabled: false
  classifier_route: classify
  upgrade: {plan: tool-capable}               # hard requests are forced to the strong model
```
*Model IDs are examples. Free catalogues rotate, so the IDs are verified at build time.*

**Algorithm** (pure function, unit-testable):
1. Get the chain for the task profile.
2. Drop models missing a required capability, or whose provider key is absent from the environment.
3. Drop providers marked unhealthy (circuit breaker: 3 failures → skip for 60 s).
4. If adaptive mode is on and the request is classified "hard", apply the upgrade rule.
5. Return `RouteDecision(model, reason, fallbacks)`. The gateway walks the fallbacks on error.

## 3. Tech stack (and why)
| Concern | Choice | Why |
|---|---|---|
| Orchestration | **LangGraph 1.x** (`StateGraph`, `interrupt`, `Command`, SQLite checkpointer) | Explicit state machine; human-in-the-loop and checkpointing built in |
| LLM interface | `langchain-openai` `ChatOpenAI(base_url=…)` + `langchain-anthropic` | One client covers every OpenAI-compatible provider |
| Schemas | pydantic v2 | Tool inputs and outputs, briefs, config validation |
| Web | FastAPI + SSE + one `index.html` with vanilla JS | No frontend build; shows the API layer clearly |
| Evals | Our own runner + pytest; optional LangSmith | Learn the mechanics, not a vendor UI |
| Quality gates | pytest, ruff, mypy (lenient), **gitleaks**, pre-commit | Secret safety for a public repo |
| Packaging | `uv` + `pyproject.toml` + `Makefile` | Fast, reproducible |

## 4. Repo layout
```
tripmate-agents/
├── .specify/memory/constitution.md
├── specs/001-tripmate-harness/{spec,plan,eval-spec,tasks}.md, contracts/
├── config/models.yaml            # routing table (no secrets)
├── data/inventory.json           # fake flights, hotels, attractions
├── src/tripmate/
│   ├── harness/                  # the part to learn
│   │   ├── router.py             # model router (FR-010..014)
│   │   ├── gateway.py            # model gateway (FR-020..022)
│   │   ├── providers/            # openai_compat.py, anthropic.py, scripted.py
│   │   ├── tools.py              # tool executor: schema, tier, idempotency (FR-030..033)
│   │   ├── guards.py             # input/output/policy/loop guards (FR-050..053)
│   │   ├── context.py            # prompt assembly, compaction, truncation (FR-040..042)
│   │   ├── memory.py             # preferences store (FR-043)
│   │   └── tracing.py            # spans → JSONL + SSE (FR-060..062)
│   ├── agents/                   # concierge.py, flights.py, hotels.py, itinerary.py, booking.py
│   ├── graph.py                  # LangGraph wiring (nodes, edges, interrupt)
│   ├── domain/                   # inventory access + pydantic models (thin business logic)
│   └── web/                      # app.py (FastAPI), static/index.html
├── evals/                        # golden/*.jsonl, checkers.py, judge.py, runner.py, baseline.json
├── tests/                        # unit tests per harness module
├── .env.example  .gitignore  .pre-commit-config.yaml  Makefile  pyproject.toml  README.md  LICENSE
└── .github/workflows/ci.yml      # lint, test, offline evals, gitleaks
```

## 5. LangGraph state (sketch)
```python
class TripState(TypedDict):                       # TypedDict: a dict with declared keys/types
    messages: Annotated[list, add_messages]       # Annotated reducer: append instead of overwrite
    request: TripRequest | None                   # extracted by the Concierge
    plan: list[str]
    results: dict[str, AgentResult]               # keyed by specialist name
    pending_approval: BookingProposal | None
    budget: Budget                                # tokens, cost, turns used
    trace_id: str
```
Flow: `concierge → (conditional edge by plan) → flights | hotels | itinerary → concierge → booking →
interrupt → confirm → END`.

## 6. Secret handling (NFR-02)
- `.env` in `.gitignore` from the very first commit. `.env.example` lists variable names only.
- `pre-commit` runs gitleaks. CI runs gitleaks on the full history. GitHub secret scanning and push
  protection are enabled on the repo.
- The gateway reads keys from the environment only, and redacts them from traces and errors.

## 7. Risks
| Risk | Mitigation |
|---|---|
| Free models rotate or disappear | Aliases + fallback chains; `make models-check` verifies IDs |
| Free daily caps (e.g. 50/day) | Response cache, offline evals, scripted model for dev |
| Weak tool-calling on small models | Router sends `tool_use` only to tool-capable models; schema retry loop |
| Free tiers may train on prompts | Fake data only; documented in the README |
