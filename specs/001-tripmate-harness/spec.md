# Feature spec 001: TripMate multi-agent travel assistant with harness and evals

**Status:** Approved 26 Dec 2026, implemented in v0.1 · **Owner:** Kuldip · **Type:** Learning reference implementation

## 1. Purpose
Build a small multi-agent travel assistant whose business logic is deliberately trivial, so that the
**agent harness** (everything around the model) and the **evaluation harness** are the focus.

> **Harness**: the runtime that turns a stateless model into a dependable agent. It covers the loop,
> model routing, tool execution, context, memory, guardrails, reliability and observability.
> **Harness engineering**: designing those layers. Most agent quality comes from here, not from the
> model.

## 2. Users
| Persona | Goal |
|---|---|
| **Traveller** (end user in the web UI) | Plan and hold a simple trip by chatting |
| **Approver** (same person, different role) | Approve or reject a booking before it is confirmed |
| **Learner / developer** (Kuldip) | Read, run, trace, break and evaluate each harness mechanism |

## 3. User stories (business, intentionally thin)
| ID | Story | Priority |
|---|---|---|
| US-1 | As a traveller, I describe a trip in one sentence and get flight and hotel options within budget | P0 |
| US-2 | As a traveller, I get a day-by-day itinerary for the destination | P0 |
| US-3 | As a traveller, I can say "book it" and the system asks for approval before confirming | P0 |
| US-4 | As a traveller, my saved preferences (seat, meal, hotel type) are applied automatically | P1 |
| US-5 | As a learner, I can see every step (agent, model chosen, tool calls, tokens, cost) in the UI | P0 |
| US-6 | As a learner, I can switch the model provider by editing config only | P0 |
| US-7 | As a learner, I can run evals offline and see a pass/fail report | P0 |

Example request: *"3 days in Goa from Pune, 9–11 Jan, under ₹40,000, beach hotel."*

## 4. Functional requirements

### 4.1 Agents (agent routing: *which agent*)
- **FR-001** A **Concierge** (supervisor) understands the request, writes a plan, and delegates to
  specialists. It holds **no business tools**.
- **FR-002** Specialists: **Flights**, **Hotels**, **Itinerary**, **Booking**. Each sees only its own tools.
- **FR-003** Delegation passes a **typed brief** (pydantic model), never the whole chat history.
  Specialists return a **typed result**.
- **FR-004** The Concierge merges the results into one answer with total cost against the budget.

### 4.2 Model routing (*which model serves a call*)
- **FR-010** Every model call declares a **task profile**: `classify`, `extract`, `plan`, `tool_use`,
  `reason`, `summarise`, `judge`.
- **FR-011** The **Model Router** picks a model per call from `config/models.yaml` using: the task
  profile, the required capabilities (tool calling, JSON mode, context length), cost tier, and provider
  health.
- **FR-012** Each route has an ordered **fallback chain**. On a 429, timeout or 5xx, the next model is
  tried.
- **FR-013** Optional **adaptive mode**: a cheap classifier model scores request difficulty
  (easy/hard), which can upgrade the route (for example `plan` → strong model only for hard requests).
- **FR-014** Every routing decision is traced, with the reason (`profile=tool_use → groq/gpt-oss-120b
  (primary)`).

### 4.3 Model gateway (*how a call is made*)
- **FR-020** One gateway interface for all providers. Backends: OpenAI-compatible (OpenRouter, Groq,
  Gemini, Ollama, vLLM), native Anthropic, and a **scripted fake**.
- **FR-021** The gateway enforces per-session token and cost budgets, retries with backoff, timeouts,
  and response caching for identical requests.
- **FR-022** The gateway records the provider, model, tokens, latency and estimated cost per call.

### 4.4 Tools
- **FR-030** Tools have pydantic input and output schemas. Invalid arguments are returned to the model
  as a structured error so it can self-correct (max 2 retries).
- **FR-031** Each tool has a **side-effect tier**: 0 read, 1 hold (reversible), 2 confirm or pay.
- **FR-032** Tier-2 tools trigger a **human approval interrupt** (LangGraph `interrupt`). The graph
  pauses, the UI shows Approve/Reject, and the graph resumes from its checkpoint.
- **FR-033** Tools are idempotent by key: the same hold is never made twice.

### 4.5 Context engineering and memory
- **FR-040** The system prompt is assembled from parts: role, rules, tools, memory, task brief.
- **FR-041** Each agent has a context-token budget. Older turns are **compacted** into a summary when
  it is exceeded.
- **FR-042** Tool results over N tokens are truncated, with a pointer to the full result in state.
- **FR-043** Short-term memory is the graph state, checkpointed per thread. Long-term memory is a
  traveller-preferences store applied at plan time.

### 4.6 Guardrails
- **FR-050** An input guard detects prompt injection in user messages and in tool outputs.
- **FR-051** An output guard blocks a tool call that is not allowed for the current agent or journey.
- **FR-052** The policy rule "never exceed the stated budget without asking" is checked
  deterministically.
- **FR-053** Loop detection: the same tool with the same arguments 3 times stops the agent with an
  escalation.

### 4.7 Observability
- **FR-060** One trace id per session. Spans for each node, model call, routing decision, tool call
  and guard decision.
- **FR-061** Traces are written to JSONL and shown live in the UI trace panel. LangSmith or Langfuse
  export is optional.
- **FR-062** Any session can be **replayed** from its recorded model responses.

### 4.8 Evals (detail in `eval-spec.md`)
- **FR-070** Golden tasks per agent and end-to-end, with deterministic checkers.
- **FR-071** Trajectory metrics (turns, tool calls, delegations, cost).
- **FR-072** LLM-as-judge with a rubric for itinerary quality, calibrated against hand labels.
- **FR-073** Safety suite (injection, budget breach, booking without approval).
- **FR-074** A regression gate against a stored baseline. Each task runs k times, scored with pass@k
  and pass^k.
- **FR-075** A router eval: did the router pick the expected model tier per profile?

### 4.9 Web UI
- **FR-080** A single-page chat UI, served by the backend, with no frontend build step.
- **FR-081** The UI streams harness steps live (server-sent events). Token-by-token streaming is a stretch goal (P2).
- **FR-082** A side panel shows the live trace: agent, model chosen and why, tools, tokens, cost.
- **FR-083** Approve/Reject buttons appear when the graph is interrupted for approval.

## 5. Non-functional requirements
- **NFR-01** Runs on free tiers. The app must stay usable under ~20 requests/min and ~50–1,000
  requests/day limits, so caching and offline evals are required.
- **NFR-02** **Zero secrets in the repo.** `.env` is git-ignored, gitleaks runs in pre-commit and CI,
  and GitHub push protection is on.
- **NFR-03** `make test` and `make eval` run fully offline in under 60 seconds.
- **NFR-04** Python 3.11+. Type hints throughout; ruff lint in CI; mypy optional (`make typecheck`). Code comments target a Python learner.
- **NFR-05** The public repo has an MIT license and a README with a 5-minute quickstart.

## 6. Out of scope
Real flight or hotel APIs, payments, user accounts or auth, multi-user concurrency, production
deployment, RAG over documents, voice.

## 7. Acceptance criteria (definition of done)
- [ ] The Goa example runs end-to-end in the UI with OpenRouter free, Groq free, Ollama, and the fake model.
- [ ] Switching provider needs only a `models.yaml` or `.env` change.
- [ ] Booking always pauses for approval, and resumes correctly after a server restart (checkpoint).
- [ ] `make eval` prints the report, and the gate passes against the baseline.
- [ ] gitleaks reports zero findings across the full git history.

## 8. Open questions
- Q1. A LangSmith free account for tracing, or local JSONL plus the UI only? (Default: local, LangSmith optional.)
