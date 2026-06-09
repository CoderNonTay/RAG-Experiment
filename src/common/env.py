from __future__ import annotations

import os
from pathlib import Path

from .utils import project_root


def _parse_env_line(line: str) -> tuple[str, str] | None:
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return None
    if stripped.startswith("export "):
        stripped = stripped[len("export ") :].strip()
    if "=" not in stripped:
        return None

    key, value = stripped.split("=", 1)
    key = key.strip()
    value = value.strip()
    if not key:
        return None

    if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
        value = value[1:-1]
    return key, value


def load_env_file(path: str | Path) -> bool:
    target = Path(path)
    if not target.exists():
        return False

    loaded = False
    for line in target.read_text(encoding="utf-8").splitlines():
        parsed = _parse_env_line(line)
        if not parsed:
            continue
        key, value = parsed
        os.environ[key] = value
        loaded = True
    return loaded


def load_project_env() -> bool:
    root = project_root()
    loaded = False
    loaded = load_env_file(root / ".env") or loaded
    loaded = load_env_file(root / ".env.local") or loaded
    return loaded


def get_env(name: str, default: str = "") -> str:
    load_project_env()
    return os.environ.get(name, default).strip()


def is_truthy(value: str | None) -> bool:
    if value is None:
        return False
    return value.strip().lower() in {"1", "true", "yes", "on"}
