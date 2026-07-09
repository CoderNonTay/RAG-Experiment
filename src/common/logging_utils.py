from __future__ import annotations

"""Tiện ích logging dùng chung cho toàn project.

Mục tiêu: thay dần các lệnh print cảnh báo/lỗi rải rác bằng logger có cấp độ
(level), trong khi vẫn giữ các thông báo tiến trình/ETA cho CLI dưới dạng print
(vì chúng cần hiển thị trực tiếp cho người dùng theo thời gian thực).

Cách dùng:
    from ..common.logging_utils import get_logger
    log = get_logger(__name__)
    log.warning("Không nạp được community embeddings: %s", err)

Cấu hình mức log qua biến môi trường RAG_LOG_LEVEL (mặc định INFO).
"""

import logging
import os

_CONFIGURED = False


def _configure_root() -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return
    level_name = os.getenv("RAG_LOG_LEVEL", "INFO").strip().upper()
    level = getattr(logging, level_name, logging.INFO)
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
    root = logging.getLogger("rag")
    if not root.handlers:
        root.addHandler(handler)
    root.setLevel(level)
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Trả về logger con dưới namespace 'rag' (tự cấu hình lần đầu)."""
    _configure_root()
    short = name.split(".")[-1] if name else "rag"
    return logging.getLogger(f"rag.{short}")
