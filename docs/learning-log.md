# Learning log

A suggested reading order, the one idea each file teaches, and where each Python concept first appears.

## Reading order
| # | File | The one idea |
|---|---|---|
| 1 | `specs/.../spec.md` | Requirements first; every behaviour has an FR id |
| 2 | `harness/router.py` | **Agent routing ≠ model routing.** The router is a pure function over config |
| 3 | `harness/gateway.py` | Put every cross-cutting LLM concern (retry, budget, cost, trace) in ONE place |
| 4 | `harness/providers/scripted.py` | A fake model makes the harness testable and free |
| 5 | `harness/tools.py` | Tools are typed; errors are data the model can fix; tiers gate side effects |
| 6 | `harness/agent_loop.py` | An agent is a loop with explicit stop conditions |
| 7 | `harness/guards.py` | Controls are code, not prompts |
| 8 | `harness/context.py` | The context window is a budget you manage |
| 9 | `graph.py` | LangGraph: state, reducers, `Send`, `interrupt`, checkpoints |
| 10 | `evals/runner.py` | pass^k, trajectory checks, safety gate, regression baseline |

## Architecture decision: why our own agent loop *inside* LangGraph nodes?
LangGraph orchestrates **between** agents (fan-out, approval, persistence). The loop **inside** each
agent is our code, so every harness mechanism is visible and the framework is swappable: replacing
LangGraph means rewriting `graph.py` only. The trade-off: we skip LangGraph's prebuilt ReAct agent and
some of its conveniences.

## Python concepts index (where each is first explained)
| Concept | File |
|---|---|
| pydantic models, `Field(default_factory=...)`, `Literal` | `domain/models.py` |
| `pathlib`, `lru_cache`, list comprehensions, `lambda` | `domain/inventory.py` |
| `@dataclass(frozen=True)`, env vars, `.env` loading | `settings.py` |
| `Protocol` (structural typing) | `harness/providers/base.py` |
| `match` statement, regex | `harness/providers/scripted.py` |
| keyword-only args (`*`), `TypeVar`, exponential backoff | `harness/gateway.py` |
| context managers (`@contextmanager`), `**kwargs`, `threading.Lock` | `harness/tracing.py` |
| closures | `harness/tools.py`, `graph.py` |
| `TypedDict`, `Annotated` reducers | `graph.py` |
| `async def`, async generators, SSE | `web/app.py` |
| pytest fixtures, `monkeypatch` | `tests/conftest.py`, `tests/test_router.py` |
| `argparse`, f-string format specs | `evals/runner.py` |

## Ideas for your next commits
- Add a `cancel_booking` tier-1 tool and its golden cases (spec first!).
- Turn on `adaptive.enabled` and add a difficulty classifier prompt for real models.
- Export traces to Langfuse or LangSmith and compare them with the JSONL.
- Add token-by-token streaming (FR-081 stretch goal).
