# Tasks 001: build order

Each task cites FR IDs, ships with its tests, and ends with a commit plus a "what to learn" note in
`docs/learning-log.md`. `[P]` = can be done in parallel.

## Phase 0: skeleton and safety (before any model code)
- [ ] T01 Repo scaffold: `pyproject.toml` (uv), `Makefile`, `ruff`, `mypy`, MIT `LICENSE` · NFR-04/05
- [ ] T02 Secrets baseline: `.gitignore` (.env), `.env.example`, pre-commit + gitleaks, CI workflow · NFR-02
- [ ] T03 Fake inventory `data/inventory.json` + `domain/` pydantic models · US-1/2

## Phase 1: harness core
- [ ] T10 Scripted fake provider (deterministic, replayable) · FR-020
- [ ] T11 OpenAI-compatible and Anthropic providers via LangChain chat models · FR-020
- [ ] T12 Model router + `models.yaml` + circuit breaker; router unit tests · FR-010..014
- [ ] T13 Model gateway: budget, retry/backoff, timeout, cache, cost · FR-021..022
- [ ] T14 Tracer: spans → JSONL; redaction of keys · FR-060..061

## Phase 2: tools and guardrails
- [ ] T20 Tool executor: schema validation, structured errors, tiers, idempotency · FR-030..033
- [ ] T21 [P] Guards: injection, output allow-list, budget policy, loop detection · FR-050..053

## Phase 3: agents and graph (LangGraph)
- [ ] T30 Flights agent as a LangGraph subgraph (ReAct loop with our tools and gateway) · FR-002
- [ ] T31 [P] Hotels, Itinerary agents · FR-002
- [ ] T32 Concierge supervisor: extraction, plan, typed briefs, merge · FR-001/003/004
- [ ] T33 Booking agent + `interrupt()` approval + SQLite checkpointer resume · FR-032, US-3
- [ ] T34 Context manager: prompt assembly, compaction, truncation · FR-040..042
- [ ] T35 Preferences memory · FR-043, US-4

## Phase 4: web UI
- [ ] T40 FastAPI: `/chat`, `/stream` (SSE), `/approve`, `/trace/{id}` · FR-080..083
- [ ] T41 `index.html`: chat + live trace panel + approval buttons · FR-082/083, US-5

## Phase 5: evals
- [ ] T50 Golden sets + deterministic checkers · FR-070
- [ ] T51 Runner: k trials, pass@k / pass^k, trajectory metrics, report · FR-071/074
- [ ] T52 Record/replay fixtures · FR-062, NFR-03
- [ ] T53 Safety suite · FR-073
- [ ] T54 Router eval · FR-075
- [ ] T55 LLM judge + calibration set · FR-072
- [ ] T56 Regression gate + baseline in CI · FR-074

## Phase 6: docs
- [ ] T60 README quickstart (free keys, run, evaluate), architecture diagram, learning log
