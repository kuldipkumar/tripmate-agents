"""Settings: read config files and environment variables in ONE place.

Why: secrets must only ever come from the environment (constitution rule 10). Centralising
this makes it easy to audit: grep for `os.environ` and you find only this file.

Python concepts used here
-------------------------
* `os.environ.get("X")`: read an environment variable; returns None if it is not set.
* A tiny hand-written `.env` loader, to avoid a dependency. `str.partition("=")` splits
  "KEY=value" into ("KEY", "=", "value").
* `@dataclass(frozen=True)`: an auto-generated class for plain data; `frozen` makes it
  immutable (you cannot do `settings.x = 1` afterwards).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]          # repo root (src/tripmate/settings.py -> ../../)
RUNTIME_DIR = ROOT / "runtime"                       # git-ignored: sqlite, traces, preferences


def load_dotenv(path: Path = ROOT / ".env") -> None:
    """Load KEY=value lines from .env into os.environ (without overriding real env vars)."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


@dataclass(frozen=True)
class Settings:
    models: dict            # parsed config/models.yaml
    force_model: str | None  # TRIPMATE_FORCE_MODEL: pin every call to one alias (tests/evals)
    session_token_budget: int
    max_agent_turns: int
    context_token_budget: int


@lru_cache(maxsize=1)  # cached: settings are read once per process
def get_settings() -> Settings:
    load_dotenv()
    RUNTIME_DIR.mkdir(exist_ok=True)
    models = yaml.safe_load((ROOT / "config" / "models.yaml").read_text(encoding="utf-8"))
    return Settings(
        models=models,
        force_model=os.environ.get("TRIPMATE_FORCE_MODEL") or None,
        session_token_budget=int(os.environ.get("TRIPMATE_SESSION_TOKENS", "200000")),
        max_agent_turns=int(os.environ.get("TRIPMATE_MAX_TURNS", "6")),
        context_token_budget=int(os.environ.get("TRIPMATE_CONTEXT_TOKENS", "6000")),
    )


def env_has(var: str | None) -> bool:
    """True if an env var is set and non-empty. `None` means 'no key needed'."""
    return var is None or bool(os.environ.get(var))


def secret_values() -> list[str]:
    """Every configured API key value, so the tracer can redact them (NFR-02)."""
    out = []
    for p in get_settings().models["providers"].values():
        var = p.get("api_key_env")
        if var and os.environ.get(var):
            out.append(os.environ[var])
    return out
