"""
convert_ultradomain_to_md.py — Chuyển UltraDomain .jsonl → Markdown corpus + eval.

UltraDomain mỗi dòng có dạng: {"context": "...tài liệu dài...", "input": "câu hỏi", "answers": "đáp án"}
Tài liệu (`context`) bị NHÚNG LẶP trong nhiều dòng QA, nên cần tách bạch:
  - Gom `context`, dedup exact (theo sha256) -> corpus tài liệu duy nhất, mỗi doc 1 file .md trong raw/.
  - Tách `input`/`answers` -> bộ eval JSON riêng.

Đây chỉ là bước CONVERT (tái cấu trúc + dedup exact). Làm sạch noise/near-dup và
chunking là các bước SAU, dùng pipeline sẵn có: clean_markdown.py -> chunk_md.py.

Sử dụng:
    python scripts/convert_ultradomain_to_md.py                 # mặc định domain=history
    python scripts/convert_ultradomain_to_md.py --domain cs
    python scripts/convert_ultradomain_to_md.py --input dataset/ultradomain/history.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Các tên field có thể gặp trong UltraDomain / biến thể.
CONTEXT_KEYS = ("context", "contexts", "document", "documents", "text", "passage")
QUESTION_KEYS = ("input", "question", "query", "prompt")
ANSWER_KEYS = ("answers", "answer", "output", "ground_truth", "label")


def log(msg: str) -> None:
    print(f"[UltraDomain→MD] {msg}", flush=True)


def first_present(record: dict, keys: tuple[str, ...]):
    for k in keys:
        if k in record and record[k] not in (None, "", []):
            return record[k]
    return None


def normalize_context(value) -> str:
    """context có thể là str hoặc list[str] -> ghép thành 1 chuỗi."""
    if isinstance(value, list):
        return "\n\n".join(str(v).strip() for v in value if str(v).strip())
    return str(value).strip()


def iter_records(path: Path):
    """Đọc jsonl theo dòng (streaming) để không nuốt hết RAM với file lớn."""
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                log(f"  [Cảnh báo] Bỏ qua dòng {line_no} không phải JSON hợp lệ.")


def safe_clear_dir(directory: Path) -> int:
    if not directory.exists():
        directory.mkdir(parents=True, exist_ok=True)
        return 0
    count = 0
    for f in directory.iterdir():
        if f.is_file():
            f.unlink()
            count += 1
    return count


def write_doc(out_dir: Path, doc_id: str, domain: str, content_hash: str, text: str) -> None:
    # Heading + dòng metadata để trace; phần thân là nội dung gốc.
    body = (
        f"# {doc_id}\n\n"
        f"<!-- domain={domain} content_hash={content_hash} -->\n\n"
        f"{text}\n"
    )
    (out_dir / f"{doc_id}.md").write_text(body, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="UltraDomain .jsonl → Markdown corpus + eval.")
    parser.add_argument("--domain", default="history", help="Tên domain (mặc định: history).")
    parser.add_argument("--input", default=None, help="Đường dẫn .jsonl (ghi đè --domain).")
    parser.add_argument("--raw-dir", default="raw", help="Thư mục output corpus .md (mặc định: raw/).")
    parser.add_argument(
        "--eval-out",
        default=None,
        help="File eval JSON (mặc định: config/eval_ultradomain_<domain>.json).",
    )
    parser.add_argument("--max-docs", type=int, default=0, help="Giới hạn số doc (0 = không giới hạn).")
    parser.add_argument("--no-clear", action="store_true", help="Không xóa file .md cũ trong raw/.")
    args = parser.parse_args()

    domain = args.domain
    in_path = Path(args.input) if args.input else ROOT / "dataset" / "ultradomain" / f"{domain}.jsonl"
    if not in_path.is_absolute():
        in_path = ROOT / in_path
    if not in_path.exists():
        log(f"❌ Không tìm thấy file: {in_path}")
        log("   Chạy download trước: python scripts/download_ultradomain.py " + domain)
        sys.exit(1)

    raw_dir = ROOT / args.raw_dir
    eval_path = (
        Path(args.eval_out)
        if args.eval_out
        else ROOT / "config" / f"eval_ultradomain_{domain}.json"
    )
    if not eval_path.is_absolute():
        eval_path = ROOT / eval_path

    log("=" * 60)
    log(f"  UltraDomain → Markdown | domain={domain}")
    log(f"  Input : {in_path.relative_to(ROOT)} ({in_path.stat().st_size / 1e6:.1f} MB)")
    log(f"  Corpus: {raw_dir.relative_to(ROOT)}/")
    log(f"  Eval  : {eval_path.relative_to(ROOT)}")
    log("=" * 60)

    if not args.no_clear:
        removed = safe_clear_dir(raw_dir)
        if removed:
            log(f"  Đã xóa {removed} file cũ trong {args.raw_dir}/")
    else:
        raw_dir.mkdir(parents=True, exist_ok=True)

    seen_hashes: dict[str, str] = {}  # content_hash -> doc_id
    eval_rows: list[dict] = []
    n_records = 0
    n_docs = 0
    n_missing_ctx = 0

    for rec in iter_records(in_path):
        if not isinstance(rec, dict):
            continue
        n_records += 1

        ctx_raw = first_present(rec, CONTEXT_KEYS)
        if ctx_raw is None:
            n_missing_ctx += 1
            ctx_text = ""
        else:
            ctx_text = normalize_context(ctx_raw)

        doc_id = None
        if ctx_text:
            content_hash = hashlib.sha256(ctx_text.encode("utf-8")).hexdigest()
            doc_id = seen_hashes.get(content_hash)
            if doc_id is None and not (args.max_docs and n_docs >= args.max_docs):
                n_docs += 1
                doc_id = f"{domain}_{n_docs:05d}"
                seen_hashes[content_hash] = doc_id
                write_doc(raw_dir, doc_id, domain, content_hash[:16], ctx_text)

        question = first_present(rec, QUESTION_KEYS)
        answer = first_present(rec, ANSWER_KEYS)
        if question:
            if isinstance(answer, list):
                answer = " | ".join(str(a) for a in answer)
            eval_rows.append(
                {
                    "question": str(question).strip(),
                    "ground_truth": "" if answer is None else str(answer).strip(),
                    "source_doc_id": doc_id,
                    "domain": domain,
                }
            )

    eval_path.parent.mkdir(parents=True, exist_ok=True)
    eval_path.write_text(
        json.dumps(eval_rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    log("")
    log(f"  Đọc {n_records:,} record.")
    log(f"  Corpus: {n_docs:,} tài liệu unique (.md) → {raw_dir.relative_to(ROOT)}/")
    log(f"  Eval  : {len(eval_rows):,} câu hỏi → {eval_path.relative_to(ROOT)}")
    if n_missing_ctx:
        log(f"  [Lưu ý] {n_missing_ctx:,} record không có field context (kiểm tra lại tên field).")
    if not n_docs:
        log("  [Lỗi] Không tách được tài liệu nào. Mở thử 1 dòng .jsonl xem tên field thực tế.")
    log("")
    log("  Chạy tiếp pipeline làm sạch & chunk:")
    log("    python scripts/clean_markdown.py")
    log("    python scripts/chunk_md.py")
    log("=" * 60)


if __name__ == "__main__":
    main()
