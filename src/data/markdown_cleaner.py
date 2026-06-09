from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ..common.utils import ensure_dir


HEADING_RE = re.compile(r"^(#{1,6})\s*(.*)$")
DOT_SPACING_RE = re.compile(r"\s+\.\s*")
MULTISPACE_RE = re.compile(r"\s+")
EXTRA_BULLET_RE = re.compile(r"^([.•·])\s*(.*)$")


def _normalize_inline_text(text: str) -> tuple[str, list[str]]:
    reasons: list[str] = []
    cleaned = text

    after_dot_fix = DOT_SPACING_RE.sub(". ", cleaned)
    if after_dot_fix != cleaned:
        reasons.append("fixed spaces around periods")
    cleaned = after_dot_fix

    after_space_fix = MULTISPACE_RE.sub(" ", cleaned)
    if after_space_fix != cleaned:
        reasons.append("collapsed multiple spaces")
    cleaned = after_space_fix.strip()

    return cleaned, reasons


def clean_markdown_line(line: str) -> tuple[str, list[str]]:
    raw = line.rstrip("\r\n")
    stripped = raw.strip()
    if not stripped:
        return "", []

    reasons: list[str] = []
    if raw != stripped:
        reasons.append("stripped surrounding whitespace")

    heading_match = HEADING_RE.match(stripped)
    if heading_match:
        hashes, rest = heading_match.groups()
        rest_clean, inline_reasons = _normalize_inline_text(rest)
        reasons.extend(inline_reasons)
        cleaned = hashes if not rest_clean else f"{hashes} {rest_clean}"
        return cleaned, reasons if cleaned != raw else []

    bullet_match = EXTRA_BULLET_RE.match(stripped)
    if bullet_match:
        bullet_char, content = bullet_match.groups()
        content_clean, inline_reasons = _normalize_inline_text(content)
        reasons.append(f"normalized bullet prefix '{bullet_char}' to '-'")
        reasons.extend(inline_reasons)
        cleaned = "-" if not content_clean else f"- {content_clean}"
        return cleaned, reasons if cleaned != raw else []

    if stripped.startswith("- "):
        content_clean, inline_reasons = _normalize_inline_text(stripped[2:])
        reasons.extend(inline_reasons)
        cleaned = "-" if not content_clean else f"- {content_clean}"
        return cleaned, reasons if cleaned != raw else []

    cleaned, inline_reasons = _normalize_inline_text(stripped)
    reasons.extend(inline_reasons)
    return cleaned, reasons if cleaned != raw else []


def clean_markdown_text(text: str) -> tuple[str, list[dict[str, Any]]]:
    lines = text.splitlines()
    cleaned_lines: list[str] = []
    log_entries: list[dict[str, Any]] = []

    for line_no, line in enumerate(lines, start=1):
        cleaned_line, reasons = clean_markdown_line(line)
        cleaned_lines.append(cleaned_line)
        if reasons and cleaned_line != line:
            log_entries.append(
                {
                    "line_no": line_no,
                    "before": line,
                    "after": cleaned_line,
                    "reason": "; ".join(reasons),
                }
            )

    cleaned_text = "\n".join(cleaned_lines)
    if text.endswith("\n") and cleaned_text:
        cleaned_text += "\n"

    return cleaned_text, log_entries


def clean_markdown_file(source_path: str | Path, target_path: str | Path) -> dict[str, Any]:
    source = Path(source_path)
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    raw_text = source.read_text(encoding="utf-8", errors="ignore")
    cleaned_text, log_entries = clean_markdown_text(raw_text)
    target.write_text(cleaned_text, encoding="utf-8")

    return {
        "source_path": source,
        "target_path": target,
        "cleaned_count": len(log_entries),
        "log_entries": log_entries,
    }


def write_jsonl(path: str | Path, records: list[dict[str, Any]]) -> Path:
    target = Path(path)
    ensure_dir(target.parent)
    with target.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return target


def clean_markdown_directory(
    source_dir: str | Path,
    target_dir: str | Path,
    log_path: str | Path | None = None,
) -> dict[str, Any]:
    source_root = Path(source_dir)
    target_root = ensure_dir(target_dir)
    target_log_path = Path(log_path) if log_path else target_root / "cleaning_log.jsonl"

    all_logs: list[dict[str, Any]] = []
    file_summaries: list[dict[str, Any]] = []

    for source_file in sorted(source_root.glob("*.md")):
        result = clean_markdown_file(source_file, target_root / source_file.name)
        file_logs = result["log_entries"]
        for entry in file_logs:
            all_logs.append(
                {
                    "file_name": source_file.name,
                    **entry,
                }
            )
        file_summaries.append(
            {
                "file_name": source_file.name,
                "cleaned_count": result["cleaned_count"],
                "output_path": str(result["target_path"]),
            }
        )

    write_jsonl(target_log_path, all_logs)

    return {
        "source_dir": source_root,
        "target_dir": target_root,
        "log_path": target_log_path,
        "file_summaries": file_summaries,
        "cleaned_line_count": len(all_logs),
    }
