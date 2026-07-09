from __future__ import annotations

import json
import os
import pickle
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def project_root() -> Path:
    return PROJECT_ROOT


def ensure_dir(path: str | Path) -> Path:
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def save_json(path: str | Path, data: Any) -> Path:
    import time
    target = Path(path)
    ensure_dir(target.parent)
    temp_path = target.with_suffix(target.suffix + ".tmp")
    with temp_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    
    max_retries = 5
    for attempt in range(max_retries):
        try:
            os.replace(temp_path, target)
            break
        except PermissionError as e:
            if attempt == max_retries - 1:
                raise e
            time.sleep(0.2 * (attempt + 1))
    return target




def append_jsonl(path: str | Path, data: Any) -> Path:
    target = Path(path)
    ensure_dir(target.parent)
    with target.open("a", encoding="utf-8") as f:
        f.write(json.dumps(data, ensure_ascii=False) + "\n")
    return target


def load_json(path: str | Path, default: Any | None = None) -> Any:
    target = Path(path)
    if not target.exists():
        return default
    with target.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_pickle(path: str | Path, data: Any) -> Path:
    target = Path(path)
    ensure_dir(target.parent)
    with target.open("wb") as f:
        pickle.dump(data, f)
    return target


def load_pickle(path: str | Path, default: Any | None = None) -> Any:
    target = Path(path)
    if not target.exists():
        return default
    with target.open("rb") as f:
        return pickle.load(f)


def shorten_text(text: str, max_length: int = 140) -> str:
    cleaned = " ".join((text or "").split())
    if len(cleaned) <= max_length:
        return cleaned
    return cleaned[: max_length - 3].rstrip() + "..."
