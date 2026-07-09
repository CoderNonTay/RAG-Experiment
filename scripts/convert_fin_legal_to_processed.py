from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

CONTEXT_KEYS = ("context", "contexts", "document", "documents", "text", "passage")
QUESTION_KEYS = ("input", "question", "query", "prompt")
ANSWER_KEYS = ("answers", "answer", "output", "ground_truth")


def log(message: str) -> None:
    print(f"[UltraDomain fin+legal] {message}", flush=True)


def first_present(record: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        value = record.get(key)
        if value not in (None, "", []):
            return value
    return None


def normalize_context(value: Any) -> str:
    if isinstance(value, list):
        return "\n\n".join(str(item).strip() for item in value if str(item).strip())
    return str(value).strip()


def clean_title(value: Any, fallback: str) -> str:
    title = str(value or "").strip() or fallback
    title = re.sub(r"\s+", " ", title)
    return title[:160]


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as file:
        for line_no, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                log(f"Bỏ qua dòng JSON lỗi: {path.name}:{line_no}")


def clear_markdown_files(output_dir: Path) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for path in output_dir.glob("*.md"):
        path.unlink()
        count += 1
    return count


def format_answers(value: Any) -> str:
    if isinstance(value, list):
        return " | ".join(str(item).strip() for item in value if str(item).strip())
    return "" if value is None else str(value).strip()


def write_document(output_dir: Path, doc_id: str, domain: str, content_hash: str, title: str, text: str) -> None:
    body = (
        f"# {title}\n\n"
        f"<!-- domain={domain} doc_id={doc_id} content_hash={content_hash[:16]} -->\n\n"
        f"{text}\n"
    )
    (output_dir / f"{doc_id}.md").write_text(body, encoding="utf-8")


def convert_domain(domain: str, input_path: Path, output_dir: Path, seen_hashes: dict[str, str]) -> tuple[int, int, list[dict[str, Any]]]:
    records = 0
    docs = 0
    eval_rows: list[dict[str, Any]] = []

    for record in iter_jsonl(input_path):
        if not isinstance(record, dict):
            continue
        records += 1
        context = normalize_context(first_present(record, CONTEXT_KEYS) or "")
        if not context:
            continue

        content_hash = hashlib.sha256(context.encode("utf-8")).hexdigest()
        doc_id = seen_hashes.get(content_hash)
        if doc_id is None:
            docs += 1
            doc_id = f"{domain}_{docs:05d}"
            while (output_dir / f"{doc_id}.md").exists():
                docs += 1
                doc_id = f"{domain}_{docs:05d}"
            seen_hashes[content_hash] = doc_id
            meta = record.get("meta") if isinstance(record.get("meta"), dict) else {}
            title = clean_title(meta.get("title") if meta else "", doc_id)
            write_document(output_dir, doc_id, domain, content_hash, title, context)

        question = first_present(record, QUESTION_KEYS)
        if question:
            eval_rows.append(
                {
                    "question": str(question).strip(),
                    "ground_truth": format_answers(first_present(record, ANSWER_KEYS)),
                    "source_doc_id": doc_id,
                    "domain": domain,
                }
            )

    return records, docs, eval_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Chuyển full UltraDomain fin+legal sang processed/.")
    parser.add_argument("--domains", nargs="+", default=["fin", "legal"], help="Các domain cần chuyển.")
    parser.add_argument("--output", default="processed", help="Thư mục markdown đầu ra.")
    parser.add_argument("--eval-out", default="config/eval_ultradomain_fin_legal.json", help="File eval JSON đầu ra.")
    parser.add_argument("--no-clear", action="store_true", help="Không xóa markdown cũ trong output.")
    args = parser.parse_args()

    output_dir = ROOT / args.output
    eval_path = ROOT / args.eval_out
    if not args.no_clear:
        removed = clear_markdown_files(output_dir)
        log(f"Đã xóa {removed} markdown cũ trong {output_dir.relative_to(ROOT)}/")
    else:
        output_dir.mkdir(parents=True, exist_ok=True)

    seen_hashes: dict[str, str] = {}
    all_eval_rows: list[dict[str, Any]] = []
    total_records = 0
    total_docs = 0

    for domain in args.domains:
        input_path = ROOT / "dataset" / "ultradomain" / f"{domain}.jsonl"
        if not input_path.exists():
            raise FileNotFoundError(f"Không tìm thấy dataset: {input_path}")
        records, docs, eval_rows = convert_domain(domain, input_path, output_dir, seen_hashes)
        total_records += records
        total_docs += docs
        all_eval_rows.extend(eval_rows)
        log(f"{domain}: {records:,} record -> {docs:,} full document unique")

    eval_path.parent.mkdir(parents=True, exist_ok=True)
    eval_path.write_text(json.dumps(all_eval_rows, ensure_ascii=False, indent=2), encoding="utf-8")

    log(f"Tổng record: {total_records:,}")
    log(f"Tổng document markdown: {total_docs:,} -> {output_dir.relative_to(ROOT)}/")
    log(f"Tổng câu hỏi eval: {len(all_eval_rows):,} -> {eval_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
