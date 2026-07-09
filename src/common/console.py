"""Ép console in được tiếng Việt trên Windows, an toàn trong mọi môi trường chạy.

Vấn đề: console Windows (cp1252) không encode được ký tự tiếng Việt trong các
print() trace ("[Trace LightRAG] Đang...") → UnicodeEncodeError làm chết cả
retrieval/generation. `sys.stdout.reconfigure(encoding="utf-8")` chỉ hoạt động
khi stdout là TextIOWrapper chuẩn; khi chạy qua VS Code debugger (debugpy/pydevd)
hay wrapper khác, stdout bị thay bằng object KHÔNG có reconfigure → guard
`hasattr` cũ âm thầm bỏ qua và lỗi vẫn xảy ra.

Giải pháp 2 tầng của force_utf8_console():
1. Thử reconfigure(encoding="utf-8", errors="replace") — đường chuẩn.
2. Thất bại → bọc stream bằng _SafeStream: bắt UnicodeEncodeError khi write và
   re-encode với errors="replace" (ký tự không in được thành '?', KHÔNG crash).
"""

from __future__ import annotations

import sys
from typing import Any


class _SafeStream:
    """Proxy bọc stream gốc: write không bao giờ ném UnicodeEncodeError."""

    def __init__(self, raw: Any) -> None:
        self._raw = raw

    def write(self, text: str) -> int:
        try:
            return self._raw.write(text)
        except UnicodeEncodeError:
            encoding = getattr(self._raw, "encoding", None) or "ascii"
            safe = text.encode(encoding, errors="replace").decode(encoding, errors="replace")
            return self._raw.write(safe)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._raw, name)


def force_utf8_console() -> None:
    """Gọi 1 lần ở đầu entry point (server.py / app.py / scripts)."""
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name, None)
        if stream is None:
            continue
        if isinstance(stream, _SafeStream):
            continue
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            setattr(sys, name, _SafeStream(stream))
