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

# --- Tiền xử lý văn bản pháp luật Việt Nam (Nghị định/Luật) ---
# Văn bản pháp luật VN dùng marker in đậm (**Chương**, **Mục**, **Điều**) thay vì
# heading markdown (#), nên chunker section-aware không nhận diện được ranh giới điều
# luật. Bước này chuyển marker → heading và loại bỏ bảng boilerplate (quốc hiệu, chữ ký).
_ROMAN = r"[IVXLCDM]+"
LEGAL_CHUONG_RE = re.compile(r"^\*\*\s*(?:Chương|CHƯƠNG)\s+(" + _ROMAN + r"|\d+)\s*\*\*$", re.IGNORECASE)
LEGAL_MUC_RE = re.compile(r"^\*\*\s*(?:Mục|MỤC)\s+(\d+)\s*\*\*$", re.IGNORECASE)
LEGAL_DIEU_RE = re.compile(r"^\*\*\s*(?:Điều|ĐIỀU)\s+(\d+)\s*\.?\s*(.*?)\s*\*\*\s*$", re.IGNORECASE)
LEGAL_DIEU_DETECT_RE = re.compile(r"(?:\*\*\s*)?(?:Điều|ĐIỀU)\s+\d+\s*\.", re.IGNORECASE)
LEGAL_TABLE_ROW_RE = re.compile(r"^\s*\|")
LEGAL_BOLD_LINE_RE = re.compile(r"^\*\*(.+?)\*\*$")
LEGAL_EMPHASIS_RE = re.compile(r"^[*_]+|[*_]+$")

# Plain-line markers (văn bản convert từ docx/pdf qua markitdown thường MẤT in đậm):
# "Điều 5. Tiêu đề", "Chương I ...", "Mục 2 ..." nằm trần ở đầu dòng. Nhận diện để
# chuyển thành heading như bản bold, nếu không chunker không bám được ranh giới điều.
LEGAL_DIEU_PLAIN_RE = re.compile(r"^(?:Điều|ĐIỀU)\s+(\d+)\s*\.\s*(.*?)\s*$")
LEGAL_CHUONG_PLAIN_RE = re.compile(r"^(?:Chương|CHƯƠNG)\s+(" + _ROMAN + r"|\d+)\b\s*(.*?)\s*$")
LEGAL_MUC_PLAIN_RE = re.compile(r"^(?:Mục|MỤC)\s+(\d+)\b\s*(.*?)\s*$")

# Ảnh nhúng base64 từ markitdown (![alt](data:image/...;base64,AAAA...)) — rác khổng lồ,
# xóa sạch (cả phần alt là đường dẫn máy người convert). DOTALL vì payload base64 có thể
# xuống dòng; non-greedy tới dấu ) đầu tiên đóng ngoặc ảnh.
BASE64_IMG_RE = re.compile(r"!\[[^\]]*\]\(data:image/[^)]*\)")
# Boilerplate quốc hiệu / header thông tư VN — lặp ở mọi văn bản, không mang nội dung.
BOILERPLATE_RES = [
    re.compile(r"CỘNG\s+HÒA\s+XÃ\s+HỘI\s+CHỦ\s+NGHĨA\s+VIỆT\s+NAM", re.IGNORECASE),
    re.compile(r"Độc\s+lập\s*[-–]\s*Tự\s+do\s*[-–]\s*Hạnh\s+phúc", re.IGNORECASE),
    re.compile(r"^_{3,}$"),
]


def _strip_emphasis(text: str) -> str:
    return LEGAL_EMPHASIS_RE.sub("", text.strip()).strip()


def _is_legal_marker(stripped: str) -> bool:
    return bool(
        LEGAL_CHUONG_RE.match(stripped)
        or LEGAL_MUC_RE.match(stripped)
        or LEGAL_DIEU_RE.match(stripped)
    )


def _next_nonblank_index(lines: list[str], start: int) -> int:
    j = start
    while j < len(lines) and not lines[j].strip():
        j += 1
    return j


def preprocess_legal_markdown(text: str) -> str:
    """Chuẩn hóa văn bản pháp luật VN: marker in đậm → heading, loại bảng boilerplate.

    Chương → ## (cùng với dòng tiêu đề in hoa kế tiếp nếu có).
    Mục   → ### (tương tự).
    Điều  → #### (tiêu đề điều luật nằm cùng dòng).
    Bỏ qua nếu không phát hiện marker '**Điều N' (không phải văn bản pháp luật).
    """
    if not LEGAL_DIEU_DETECT_RE.search(text):
        return text

    lines = text.splitlines()
    out: list[str] = []
    i, n = 0, len(lines)

    def consume_title(after: int) -> tuple[str, int]:
        # Gộp nhiều dòng tiêu đề in đậm liên tiếp (Chương/Mục thường có dòng tiêu đề
        # in hoa trải 1-2 dòng) vào heading, tránh để chúng thành chunk mồ côi.
        titles: list[str] = []
        j = after
        while True:
            j = _next_nonblank_index(lines, j)
            if j >= n:
                break
            candidate = lines[j].strip()
            bold = LEGAL_BOLD_LINE_RE.match(candidate)
            if bold and not _is_legal_marker(candidate):
                titles.append(_strip_emphasis(candidate))
                j += 1
                continue
            break
        return " ".join(titles).strip(), j

    while i < n:
        stripped = lines[i].strip()

        if LEGAL_TABLE_ROW_RE.match(stripped):
            i += 1
            continue

        m = LEGAL_CHUONG_RE.match(stripped)
        if m:
            title, i = consume_title(i + 1)
            heading = f"## Chương {m.group(1)}" + (f". {title}" if title else "")
            out.extend(["", heading, ""])
            continue

        m = LEGAL_MUC_RE.match(stripped)
        if m:
            title, i = consume_title(i + 1)
            heading = f"### Mục {m.group(1)}" + (f". {title}" if title else "")
            out.extend(["", heading, ""])
            continue

        m = LEGAL_DIEU_RE.match(stripped)
        if m:
            title = m.group(2).strip()
            heading = f"#### Điều {m.group(1)}." + (f" {title}" if title else "")
            out.extend(["", heading, ""])
            i += 1
            continue

        # Plain markers (mất in đậm sau convert docx/pdf). Chỉ áp khi KHÔNG phải bold-marker
        # ở trên — Điều plain phải có dấu chấm để tránh nuốt nhầm "Điều 5 của Luật...".
        m = LEGAL_DIEU_PLAIN_RE.match(stripped)
        if m:
            title = m.group(2).strip()
            heading = f"#### Điều {m.group(1)}." + (f" {title}" if title else "")
            out.extend(["", heading, ""])
            i += 1
            continue

        m = LEGAL_CHUONG_PLAIN_RE.match(stripped)
        if m and m.group(2).strip():
            heading = f"## Chương {m.group(1)}. {m.group(2).strip()}"
            out.extend(["", heading, ""])
            i += 1
            continue

        m = LEGAL_MUC_PLAIN_RE.match(stripped)
        if m and m.group(2).strip():
            heading = f"### Mục {m.group(1)}. {m.group(2).strip()}"
            out.extend(["", heading, ""])
            i += 1
            continue

        out.append(lines[i])
        i += 1

    return "\n".join(out)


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


def _strip_global_noise(text: str) -> str:
    """Xóa nhiễu chung cho MỌI file (kể cả phụ lục không có điều luật):
    ảnh base64 nhúng + dòng boilerplate quốc hiệu/gạch ngang. Chạy trước
    preprocess_legal_markdown để không bị guard điều-luật bỏ qua.
    """
    text = BASE64_IMG_RE.sub("", text)
    kept: list[str] = []
    for line in text.splitlines():
        s = line.strip()
        if any(rx.search(s) for rx in BOILERPLATE_RES):
            continue
        kept.append(line)
    return "\n".join(kept)


def clean_markdown_text(text: str) -> tuple[str, list[dict[str, Any]]]:
    # Bước 0: xóa nhiễu chung (base64, boilerplate) cho mọi loại file.
    text = _strip_global_noise(text)
    # Tiền xử lý văn bản pháp luật VN trước khi làm sạch theo dòng: chuyển marker
    # in đậm (Chương/Mục/Điều) thành heading markdown để chunker bám đúng ranh giới
    # điều luật, đồng thời loại bảng boilerplate (quốc hiệu, chữ ký). No-op nếu không
    # phải văn bản pháp luật.
    text = preprocess_legal_markdown(text)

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
