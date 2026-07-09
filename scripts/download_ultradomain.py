from __future__ import annotations

"""Tải bộ dữ liệu UltraDomain (LightRAG) về thư mục `dataset/`.

- Chỉ dùng thư viện chuẩn của Python (urllib), không cần cài thêm gói.
- Tự liệt kê các file .jsonl từ Hugging Face API nên không vỡ khi repo đổi danh sách file.
- Hỗ trợ resume: file đã tải đủ kích thước sẽ được bỏ qua.
- Ghi `dataset/ultradomain/manifest.json` gồm tên file, kích thước, sha256, số dòng.

Cách dùng:
    python scripts/download_ultradomain.py                # tải tất cả domain
    python scripts/download_ultradomain.py agriculture cs # chỉ tải vài domain
    python scripts/download_ultradomain.py --list         # chỉ in danh sách file
"""

import hashlib
import json
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = "TommyChien/UltraDomain"
API_URL = f"https://huggingface.co/api/datasets/{REPO}"
RESOLVE_URL = f"https://huggingface.co/datasets/{REPO}/resolve/main"

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "dataset" / "ultradomain"

USER_AGENT = "mini-rag-lab/ultradomain-downloader"


def _open(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    return urllib.request.urlopen(req, timeout=60)


def list_jsonl_files() -> list[str]:
    """Lấy danh sách file .jsonl trong repo qua HF API."""
    try:
        with _open(API_URL) as resp:
            meta = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:  # pragma: no cover - phụ thuộc mạng
        print(f"  [Lỗi] Không gọi được HF API: {exc}")
        print("  Kiểm tra kết nối mạng rồi chạy lại.")
        sys.exit(1)

    files = [
        s["rfilename"]
        for s in meta.get("siblings", [])
        if s.get("rfilename", "").endswith(".jsonl")
    ]
    return sorted(files)


def remote_size(url: str) -> int | None:
    """Lấy Content-Length để biết có cần tải lại không (resume)."""
    try:
        req = urllib.request.Request(
            url, method="HEAD", headers={"User-Agent": USER_AGENT}
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            length = resp.headers.get("Content-Length")
            return int(length) if length is not None else None
    except (urllib.error.URLError, ValueError):
        return None


def finalize(tmp: Path, dest: Path, attempts: int = 8) -> None:
    """Đổi tên .part -> file đích, retry khi bị OneDrive/AV giữ file (WinError 32)."""
    for i in range(attempts):
        try:
            tmp.replace(dest)
            return
        except PermissionError:
            if i == attempts - 1:
                break
            wait = 2 ** i  # 1,2,4,8... giây
            print(f" [bị khóa, thử lại sau {wait}s]", end="", flush=True)
            time.sleep(wait)
    # Fallback: copy nội dung rồi xóa .part (tránh kẹt rename hẳn).
    try:
        shutil.copyfile(tmp, dest)
        tmp.unlink(missing_ok=True)
    except PermissionError as exc:
        raise PermissionError(
            f"Không ghi được {dest.name}: file đang bị tiến trình khác giữ "
            f"(thường là OneDrive/antivirus). Tạm dừng sync hoặc chuyển project "
            f"ra ngoài Desktop/OneDrive rồi chạy lại. Chi tiết: {exc}"
        ) from exc


def download(filename: str, dest: Path) -> None:
    url = f"{RESOLVE_URL}/{filename}"
    expected = remote_size(url)

    if dest.exists() and expected is not None and dest.stat().st_size == expected:
        print(f"  [Bỏ qua] {filename} đã tải đủ ({expected:,} bytes).")
        return

    print(f"  [Tải]   {filename} ...", end="", flush=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with _open(url) as resp, tmp.open("wb") as fh:
        downloaded = 0
        while True:
            chunk = resp.read(1 << 20)  # 1 MB
            if not chunk:
                break
            fh.write(chunk)
            downloaded += len(chunk)
    finalize(tmp, dest)
    print(f" xong ({downloaded:,} bytes).")


def summarize(path: Path) -> dict:
    hasher = hashlib.sha256()
    lines = 0
    with path.open("rb") as fh:
        for raw in fh:
            hasher.update(raw)
            if raw.strip():
                lines += 1
    return {
        "file": path.name,
        "size_bytes": path.stat().st_size,
        "sha256": hasher.hexdigest(),
        "records": lines,
    }


def main(argv: list[str]) -> None:
    if "--list" in argv:
        for name in list_jsonl_files():
            print(name)
        return

    wanted = [a for a in argv if not a.startswith("-")]

    print(f"=== TẢI ULTRADOMAIN -> {OUT_DIR} ===")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    all_files = list_jsonl_files()
    if not all_files:
        print("  [Lỗi] Không tìm thấy file .jsonl nào trong repo.")
        sys.exit(1)

    if wanted:
        # cho phép gõ 'agriculture' thay vì 'agriculture.jsonl'
        wanted_set = {w if w.endswith(".jsonl") else f"{w}.jsonl" for w in wanted}
        targets = [f for f in all_files if f in wanted_set]
        missing = wanted_set - set(targets)
        if missing:
            print(f"  [Cảnh báo] Không có domain: {', '.join(sorted(missing))}")
            print(f"  Domain hiện có: {', '.join(f[:-6] for f in all_files)}")
        if not targets:
            sys.exit(1)
    else:
        targets = all_files

    print(f"  Sẽ tải {len(targets)} file: {', '.join(f[:-6] for f in targets)}")

    manifest = []
    for name in targets:
        dest = OUT_DIR / name
        download(name, dest)
        manifest.append(summarize(dest))

    manifest_path = OUT_DIR / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {"repo": REPO, "files": manifest},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    total = sum(m["records"] for m in manifest)
    print(f"  [Manifest] {manifest_path} ({total:,} records tổng cộng).")
    print("=== HOÀN TẤT ===")


if __name__ == "__main__":
    main(sys.argv[1:])
