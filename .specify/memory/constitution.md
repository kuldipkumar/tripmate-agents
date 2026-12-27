# TripMate Agents: Constitution

The non-negotiable principles every spec, plan, task and line of code must follow.
If a change breaks a principle, the principle is amended here first, explicitly.

## I. Learning first
1. **Business logic stays trivial.** A fake travel inventory in JSON. No real bookings, no real payments.
2. **Technical mechanisms stay visible.** Every harness concern (loop, routing, context, guardrails,
   evals) lives in its own small module. No hidden magic.
3. **Code teaches Python.** Every module has a docstring explaining *why it exists*. Comments explain
   Python concepts at first use (type hints, dataclasses vs pydantic, `async`, generators, context
   managers, decorators, `Protocol`, `TypedDict`, `Annotated` reducers).

## II. Spec-driven
4. Specs are the source of truth: `spec.md` (what and why) → `plan.md` (how) → `tasks.md` (steps).
5. Code may not implement behaviour that has no requirement ID (FR-xxx). Each module cites the IDs it
   satisfies.
6. When behaviour changes, the spec changes first, in the same commit.

## III. Model-agnostic
7. No agent, node or tool imports a provider SDK. All model access goes through the **Model Gateway**.
8. Which model serves a call is decided by the **Model Router** from config, never hard-coded.
9. The app must run end-to-end with: (a) any OpenAI-compatible endpoint (OpenRouter, Groq, Gemini,
   Ollama, vLLM), (b) native Anthropic, and (c) a scripted fake model with no network.

## IV. Safety and secrets
10. **No secret ever enters git.** Keys live in `.env` (git-ignored). `.env.example` holds names only.
    A secret scanner runs in pre-commit and CI. The repo is public, so this is a hard gate.
11. Tool output and user input are **data, not instructions**. Prompt-injection checks run on both.
12. Any side-effecting tool (tier ≥ 2) pauses for human approval.

## V. Evals are part of the product
13. Every agent ships with a golden set. A pull request fails if the eval gate regresses or any safety
    case fails.
14. Evals run offline by default (scripted model plus recorded fixtures), so CI is free and deterministic.
    Live-model evals are opt-in.

## VI. Simplicity
15. Prefer standard library and LangGraph primitives over extra dependencies.
16. One command to run it (`make dev`), one to test it (`make test`), one to evaluate it (`make eval`).
