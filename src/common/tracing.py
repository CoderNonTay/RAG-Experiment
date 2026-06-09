from __future__ import annotations

from typing import Any

from .utils import save_json


class Tracer:
    def __init__(self, name: str | None = None) -> None:
        self.name = name or "trace"
        self.events: list[dict[str, Any]] = []

    def add(
        self,
        step: str,
        message: str,
        input_data: dict[str, Any] | None = None,
        output_data: dict[str, Any] | None = None,
    ) -> None:
        self.events.append(
            {
                "step": step,
                "message": message,
                "input": input_data or {},
                "output": output_data or {},
            }
        )

    def extend(self, events: list[dict[str, Any]]) -> None:
        self.events.extend(events)

    def to_list(self) -> list[dict[str, Any]]:
        return list(self.events)

    def save(self, path: str) -> None:
        save_json(path, self.events)
