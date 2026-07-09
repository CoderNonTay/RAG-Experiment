"""Tiện ích quản lý Vertex AI: tự động refresh access token và cập nhật .env."""

from __future__ import annotations

import os
import re
import subprocess
import threading
from pathlib import Path
from typing import Any

from .utils import project_root

# Lock toàn cục để tránh nhiều thread refresh token cùng lúc
_refresh_lock = threading.Lock()

# Theo dõi thời điểm refresh gần nhất (epoch seconds)
_last_refresh_time: float = 0.0

# Token hết hạn sau ~3600s, refresh sớm hơn 10 phút để an toàn
TOKEN_LIFETIME_SECONDS = 3000


def refresh_vertex_token(env_path: Path | None = None, force: bool = False) -> str:
    """Refresh Vertex AI access token bằng gcloud CLI và cập nhật vào .env.

    Args:
        env_path: Đường dẫn đến file .env. Mặc định là project_root()/.env
        force: Bắt buộc refresh kể cả khi token chưa hết hạn.

    Returns:
        Token mới (string).

    Raises:
        RuntimeError: Nếu gcloud không khả dụng hoặc lệnh thất bại.
    """
    import time

    global _last_refresh_time

    with _refresh_lock:
        # Kiểm tra xem token có cần refresh không (tránh refresh liên tục)
        now = time.time()
        if not force and (now - _last_refresh_time) < 60:
            # Đã refresh trong vòng 60 giây, không cần refresh lại
            return os.environ.get("VERTEX_API_KEY", "")

        import platform
        cmd = "gcloud.cmd" if platform.system() == "Windows" else "gcloud"
        try:
            result = subprocess.run(
                [cmd, "auth", "print-access-token"],
                capture_output=True,
                text=True,
                timeout=30,
            )
        except FileNotFoundError:
            raise RuntimeError(
                f"Không tìm thấy gcloud CLI ('{cmd}'). Cài đặt Google Cloud SDK: "
                "https://cloud.google.com/sdk/docs/install"
            )
        except subprocess.TimeoutExpired:
            raise RuntimeError("gcloud auth print-access-token bị timeout sau 30 giây")

        if result.returncode != 0:
            raise RuntimeError(
                f"Không thể lấy Vertex AI token: {result.stderr.strip()}"
            )

        token = result.stdout.strip()
        if not token:
            raise RuntimeError("gcloud trả về access token rỗng")

        # Cập nhật file .env
        if env_path is None:
            env_path = project_root() / ".env"

        _update_env_value(env_path, "VERTEX_API_KEY", token)

        # Cập nhật biến môi trường trong bộ nhớ
        os.environ["VERTEX_API_KEY"] = token
        _last_refresh_time = now

        return token


def is_token_likely_expired() -> bool:
    """Kiểm tra xem token có khả năng đã hết hạn hay chưa.

    Dựa vào thời gian refresh gần nhất so với TOKEN_LIFETIME_SECONDS.
    """
    import time

    if _last_refresh_time == 0.0:
        return True
    return (time.time() - _last_refresh_time) > TOKEN_LIFETIME_SECONDS


def is_vertex_auth_error(error_message: str) -> bool:
    """Kiểm tra xem lỗi có phải do xác thực Vertex AI không.

    Args:
        error_message: Chuỗi lỗi cần kiểm tra.

    Returns:
        True nếu lỗi liên quan đến xác thực (401, 403, token expired, etc.)
    """
    indicators = (
        "401",
        "403",
        "Unauthorized",
        "UNAUTHENTICATED",
        "token expired",
        "Token expired",
        "invalid_grant",
        "Request had invalid authentication credentials",
        "PERMISSION_DENIED",
    )
    return any(indicator in error_message for indicator in indicators)


def _update_env_value(env_path: Path, key: str, value: str) -> None:
    """Cập nhật hoặc thêm một cặp key=value trong file .env.

    Giữ nguyên cấu trúc và comment của file .env gốc.
    """
    if not env_path.exists():
        env_path.write_text(f"{key}={value}\n", encoding="utf-8")
        return

    content = env_path.read_text(encoding="utf-8")
    lines = content.splitlines(keepends=True)
    pattern = re.compile(rf"^{re.escape(key)}\s*=")
    found = False

    for i, line in enumerate(lines):
        if pattern.match(line):
            # Giữ nguyên line ending
            ending = "\n" if line.endswith("\n") else ""
            lines[i] = f"{key}={value}{ending}"
            found = True
            break

    if not found:
        # Thêm vào cuối file
        if lines and not lines[-1].endswith("\n"):
            lines[-1] += "\n"
        lines.append(f"{key}={value}\n")

    env_path.write_text("".join(lines), encoding="utf-8")
