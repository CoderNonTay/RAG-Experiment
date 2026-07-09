from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import mean
from typing import Any, Iterable

from ..common.storage_paths import ensure_storage_layout, store_path, trace_path
from ..common.utils import ensure_dir, save_json


HEADING_RE = re.compile(r"^(#{1,6})\s*(.*?)\s*$")
CITATION_RE = re.compile(r"\[\s*\d+(?:\s*,\s*\d+)*\s*\]")
DOT_SPACING_RE = re.compile(r"\s+\.\s*")
MULTISPACE_RE = re.compile(r"\s+")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
STOP_HEADING_PREFIXES = (
    "references",
    "bibliography",
    "acknowledgements",
    "acknowledgments",
    "appendix",
)

MIN_WORDS = 100
MAX_WORDS = 300
TAIL_MERGE_MIN_WORDS = 50
# Overlap giữa các chunk liền kề TRONG cùng một section (RAPTOR/GraphRAG paper dùng
# sliding window để không cắt mất ngữ cảnh biên). Vì chunker build per-section và mỗi
# Điều luật là 1 section, overlap chỉ xảy ra trong cùng điều — không lẫn sang điều khác.
OVERLAP_WORDS = 30


@dataclass
class ParsedParagraph:
    paragraph_id: str
    doc_id: str
    doc_title: str
    source_file: str
    section_title: str
    section_index: int
    paragraph_index: int
    text: str
    word_count: int
    is_bullet: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ParsedSection:
    section_index: int
    section_title: str
    heading_level: int
    paragraph_ids: list[str] = field(default_factory=list)
    paragraph_count: int = 0
    chunk_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ParsedDocument:
    doc_id: str
    doc_title: str
    source_file: str
    sections: list[ParsedSection] = field(default_factory=list)
    paragraphs: list[ParsedParagraph] = field(default_factory=list)

    def to_document_record(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "doc_title": self.doc_title,
            "source_file": self.source_file,
            "section_count": len(self.sections),
            "paragraph_count": len(self.paragraphs),
            "chunk_count": 0,
            "sections": [section.to_dict() for section in self.sections],
        }


@dataclass
class Segment:
    segment_id: str
    paragraph_id: str
    text: str
    word_count: int
    source_paragraph_word_count: int
    is_long_split: bool = False


@dataclass
class ChunkBuildResult:
    chunk_id: str
    doc_id: str
    doc_title: str
    source_file: str
    section_title: str
    section_index: int
    chunk_index: int
    paragraph_ids: list[str]
    text: str
    word_count: int
    chunking_method: str
    reason: str
    has_overlap_prefix: bool = False

    def to_chunk_record(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "doc_title": self.doc_title,
            "source_file": self.source_file,
            "section_title": self.section_title,
            "section_index": self.section_index,
            "chunk_index": self.chunk_index,
            "paragraph_ids": self.paragraph_ids,
            "text": self.text,
            "word_count": self.word_count,
            "chunking_method": self.chunking_method,
            "has_overlap_prefix": self.has_overlap_prefix,
        }

    def to_trace_record(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "section_title": self.section_title,
            "paragraph_ids": self.paragraph_ids,
            "word_count": self.word_count,
            "reason": self.reason,
        }


def count_words(text: str) -> int:
    return len((text or "").split())


def normalize_inline_text(text: str) -> str:
    cleaned = text.replace("\u00a0", " ")
    cleaned = CITATION_RE.sub("", cleaned)
    cleaned = DOT_SPACING_RE.sub(". ", cleaned)
    cleaned = MULTISPACE_RE.sub(" ", cleaned)
    return cleaned.strip()


def normalize_heading_text(text: str) -> str:
    return normalize_inline_text(text)


def is_stop_heading(text: str) -> bool:
    lowered = text.lower().strip()
    lowered = re.sub(r"^[\s\divxlcdm\-\.:()]+", "", lowered)
    return any(lowered.startswith(prefix) for prefix in STOP_HEADING_PREFIXES)


def is_bullet_line(line: str) -> bool:
    stripped = line.lstrip()
    return stripped.startswith("- ") or stripped.startswith("* ") or stripped.startswith("+ ")


def split_long_paragraph(text: str, max_words: int = MAX_WORDS) -> list[str]:
    words = text.split()
    if len(words) <= max_words:
        return [text.strip()]

    sentences = [part.strip() for part in SENTENCE_SPLIT_RE.split(text.strip()) if part.strip()]
    if not sentences:
        sentences = [text.strip()]

    pieces: list[str] = []
    current: list[str] = []
    current_count = 0

    def flush_current() -> None:
        nonlocal current, current_count
        if current:
            pieces.append(" ".join(current).strip())
            current = []
            current_count = 0

    for sentence in sentences:
        sentence_words = sentence.split()
        if len(sentence_words) > max_words:
            flush_current()
            for start in range(0, len(sentence_words), max_words):
                segment = " ".join(sentence_words[start : start + max_words]).strip()
                if segment:
                    pieces.append(segment)
            continue

        if current_count + len(sentence_words) <= max_words:
            current.append(sentence)
            current_count += len(sentence_words)
        else:
            flush_current()
            current.append(sentence)
            current_count = len(sentence_words)

    flush_current()
    return [piece for piece in pieces if piece.strip()]


def split_text_by_words(text: str, word_count: int) -> tuple[str, str]:
    words = text.split()
    head = " ".join(words[:word_count]).strip()
    tail = " ".join(words[word_count:]).strip()
    return head, tail


def _flush_paragraph_buffer(
    *,
    doc_id: str,
    doc_title: str,
    source_file: str,
    section_title: str,
    section_index: int,
    paragraph_buffer: list[str],
    paragraph_is_bullet: bool,
    paragraph_counter: int,
) -> tuple[ParsedParagraph | None, int]:
    if not paragraph_buffer:
        return None, paragraph_counter

    # Detect if the buffer contains a markdown table or LaTeX math block
    is_table = any(line.strip().startswith("|") for line in paragraph_buffer)
    is_math = any(line.strip().startswith("$$") for line in paragraph_buffer)

    if is_table or is_math:
        cleaned_text = "\n".join(paragraph_buffer).strip()
    else:
        raw_text = " ".join(paragraph_buffer)
        cleaned_text = normalize_inline_text(raw_text)

    if not cleaned_text:
        return None, paragraph_counter

    # We skip the minimal word count check for math blocks/tables since they can contain symbols
    if not (is_table or is_math) and count_words(cleaned_text) < 8:
        return None, paragraph_counter

    paragraph_counter += 1
    paragraph_id = f"{doc_id}_p{paragraph_counter:03d}"
    paragraph = ParsedParagraph(
        paragraph_id=paragraph_id,
        doc_id=doc_id,
        doc_title=doc_title,
        source_file=source_file,
        section_title=section_title,
        section_index=section_index,
        paragraph_index=paragraph_counter,
        text=cleaned_text,
        word_count=count_words(cleaned_text),
        is_bullet=paragraph_is_bullet,
    )
    return paragraph, paragraph_counter


def parse_markdown_text(
    text: str,
    *,
    source_name: str,
    doc_id: str | None = None,
) -> ParsedDocument:
    lines = text.splitlines()

    doc_id = doc_id or Path(source_name).stem
    doc_title = doc_id
    source_file = source_name

    sections: list[ParsedSection] = []
    section_lookup: dict[int, ParsedSection] = {}
    section_stack: list[tuple[int, str]] = []
    current_section_index = 0
    current_section_title = "Front Matter"
    current_section_level = 0
    paragraph_buffer: list[str] = []
    paragraph_is_bullet = False
    paragraph_counter = 0
    stop_parsing = False

    def ensure_section(section_index: int, title: str, level: int) -> ParsedSection:
        section = section_lookup.get(section_index)
        if section is None:
            section = ParsedSection(
                section_index=section_index,
                section_title=title,
                heading_level=level,
            )
            section_lookup[section_index] = section
            sections.append(section)
        return section

    def add_paragraph(
        paragraph: ParsedParagraph | None,
    ) -> None:
        if paragraph is None:
            return
        sections_entry = ensure_section(
            paragraph.section_index,
            paragraph.section_title,
            0 if paragraph.section_index == 0 else current_section_level,
        )
        sections_entry.paragraph_ids.append(paragraph.paragraph_id)
        sections_entry.paragraph_count += 1
        paragraph_records.append(paragraph)

    paragraph_records: list[ParsedParagraph] = []

    for line in lines:
        stripped = line.strip()

        heading_match = HEADING_RE.match(stripped)
        if heading_match:
            paragraph, paragraph_counter = _flush_paragraph_buffer(
                doc_id=doc_id,
                doc_title=doc_title,
                source_file=source_file,
                section_title=current_section_title,
                section_index=current_section_index,
                paragraph_buffer=paragraph_buffer,
                paragraph_is_bullet=paragraph_is_bullet,
                paragraph_counter=paragraph_counter,
            )
            add_paragraph(paragraph)
            paragraph_buffer = []
            paragraph_is_bullet = False

            hashes, heading_text = heading_match.groups()
            heading_level = len(hashes)
            heading_text = normalize_heading_text(heading_text)
            if not heading_text:
                continue

            if heading_level == 1:
                doc_title = heading_text
                continue

            if is_stop_heading(heading_text):
                stop_parsing = True
                break

            while section_stack and section_stack[-1][0] >= heading_level:
                section_stack.pop()
            section_stack.append((heading_level, heading_text))

            current_section_index += 1
            current_section_level = heading_level
            current_section_title = " > ".join(title for _, title in section_stack)
            ensure_section(current_section_index, current_section_title, heading_level)
            continue

        if not stripped:
            paragraph, paragraph_counter = _flush_paragraph_buffer(
                doc_id=doc_id,
                doc_title=doc_title,
                source_file=source_file,
                section_title=current_section_title,
                section_index=current_section_index,
                paragraph_buffer=paragraph_buffer,
                paragraph_is_bullet=paragraph_is_bullet,
                paragraph_counter=paragraph_counter,
            )
            add_paragraph(paragraph)
            paragraph_buffer = []
            paragraph_is_bullet = False
            continue

        if is_bullet_line(stripped) and paragraph_buffer:
            paragraph, paragraph_counter = _flush_paragraph_buffer(
                doc_id=doc_id,
                doc_title=doc_title,
                source_file=source_file,
                section_title=current_section_title,
                section_index=current_section_index,
                paragraph_buffer=paragraph_buffer,
                paragraph_is_bullet=paragraph_is_bullet,
                paragraph_counter=paragraph_counter,
            )
            add_paragraph(paragraph)
            paragraph_buffer = []
            paragraph_is_bullet = False

        if not paragraph_buffer:
            paragraph_is_bullet = is_bullet_line(stripped)
        paragraph_buffer.append(stripped)

    if not stop_parsing:
        paragraph, paragraph_counter = _flush_paragraph_buffer(
            doc_id=doc_id,
            doc_title=doc_title,
            source_file=source_file,
            section_title=current_section_title,
            section_index=current_section_index,
            paragraph_buffer=paragraph_buffer,
            paragraph_is_bullet=paragraph_is_bullet,
            paragraph_counter=paragraph_counter,
        )
        add_paragraph(paragraph)

    # Remove empty sections while keeping the document order intact.
    sections = [section for section in sections if section.paragraph_count > 0]
    if not sections and paragraph_records:
        sections = [ParsedSection(section_index=0, section_title="Front Matter", heading_level=0)]
        sections[0].paragraph_ids = [paragraph.paragraph_id for paragraph in paragraph_records]
        sections[0].paragraph_count = len(paragraph_records)

    # Renumber sections so that front matter stays 0 and real sections are contiguous.
    section_index_map: dict[int, int] = {}
    next_section_index = 0
    for section in sections:
        old_index = section.section_index
        if old_index == 0:
            new_index = 0
        else:
            next_section_index += 1
            new_index = next_section_index
        section_index_map[old_index] = new_index
        section.section_index = new_index
    for paragraph in paragraph_records:
        paragraph.section_index = section_index_map.get(paragraph.section_index, paragraph.section_index)

    document_title = doc_title if doc_title != doc_id else doc_id
    return ParsedDocument(
        doc_id=doc_id,
        doc_title=document_title,
        source_file=source_file,
        sections=sections,
        paragraphs=paragraph_records,
    )


def parse_markdown_document(path: str | Path) -> ParsedDocument:
    source_path = Path(path)
    raw_text = source_path.read_text(encoding="utf-8", errors="ignore")
    return parse_markdown_text(raw_text, source_name=source_path.name, doc_id=source_path.stem)


def _paragraph_to_segments(paragraph: ParsedParagraph, max_words: int = MAX_WORDS) -> list[Segment]:
    # Detect if the paragraph is a table or LaTeX math block
    is_table = any(line.strip().startswith("|") for line in paragraph.text.splitlines())
    is_math = "$$" in paragraph.text

    if is_table or is_math or paragraph.word_count <= max_words:
        return [
            Segment(
                segment_id=f"{paragraph.paragraph_id}_s1",
                paragraph_id=paragraph.paragraph_id,
                text=paragraph.text,
                word_count=paragraph.word_count,
                source_paragraph_word_count=paragraph.word_count,
                is_long_split=False,
            )
        ]

    pieces = split_long_paragraph(paragraph.text, max_words=max_words)
    return [
        Segment(
            segment_id=f"{paragraph.paragraph_id}_s{index}",
            paragraph_id=paragraph.paragraph_id,
            text=piece,
            word_count=count_words(piece),
            source_paragraph_word_count=paragraph.word_count,
            is_long_split=True,
        )
        for index, piece in enumerate(pieces, start=1)
    ]


def _make_chunk_method(segments: list[Segment], tail_merged: bool = False) -> str:
    parts = ["section_aware"]
    if any(segment.is_long_split for segment in segments):
        parts.append("long_paragraph_split")
    if tail_merged:
        parts.append("tail_merge")
    return "+".join(parts)


def chunk_section(
    *,
    document: ParsedDocument,
    section: ParsedSection,
    paragraphs: list[ParsedParagraph],
    chunk_start_index: int,
    is_last_section: bool = False,
    min_words: int = MIN_WORDS,
    max_words: int = MAX_WORDS,
    tail_merge_min_words: int = TAIL_MERGE_MIN_WORDS,
) -> tuple[list[ChunkBuildResult], int]:
    section_paragraphs = [paragraph for paragraph in paragraphs if paragraph.section_index == section.section_index]
    if not section_paragraphs:
        return [], chunk_start_index

    segments: list[Segment] = []
    for paragraph in section_paragraphs:
        segments.extend(_paragraph_to_segments(paragraph, max_words=max_words))

    provisional_chunks: list[dict[str, Any]] = []
    current_segments: list[Segment] = []
    current_word_count = 0
    current_paragraph_ids: list[str] = []
    current_paragraph_id_set: set[str] = set()

    def finalize(reason: str) -> None:
        nonlocal current_segments, current_word_count, current_paragraph_ids, current_paragraph_id_set
        if not current_segments:
            return
        text = " ".join(segment.text for segment in current_segments).strip()
        if not text:
            current_segments = []
            current_word_count = 0
            current_paragraph_ids = []
            current_paragraph_id_set = set()
            return
        provisional_chunks.append(
            {
                "text": text,
                "word_count": current_word_count,
                "paragraph_ids": list(current_paragraph_ids),
                "segments": list(current_segments),
                "reason": reason,
            }
        )
        current_segments = []
        current_word_count = 0
        current_paragraph_ids = []
        current_paragraph_id_set = set()

    index = 0
    while index < len(segments):
        segment = segments[index]
        if current_segments and current_word_count + segment.word_count > max_words:
            if current_word_count < min_words:
                needed = min_words - current_word_count
                if 0 < needed < segment.word_count:
                    head_text, tail_text = split_text_by_words(segment.text, needed)
                    if head_text:
                        head_segment = Segment(
                            segment_id=f"{segment.segment_id}_head",
                            paragraph_id=segment.paragraph_id,
                            text=head_text,
                            word_count=count_words(head_text),
                            source_paragraph_word_count=segment.source_paragraph_word_count,
                            is_long_split=segment.is_long_split,
                        )
                        current_segments.append(head_segment)
                        current_word_count += head_segment.word_count
                        if head_segment.paragraph_id not in current_paragraph_id_set:
                            current_paragraph_ids.append(head_segment.paragraph_id)
                            current_paragraph_id_set.add(head_segment.paragraph_id)
                        if tail_text:
                            segments[index] = Segment(
                                segment_id=f"{segment.segment_id}_tail",
                                paragraph_id=segment.paragraph_id,
                                text=tail_text,
                                word_count=count_words(tail_text),
                                source_paragraph_word_count=segment.source_paragraph_word_count,
                                is_long_split=segment.is_long_split,
                            )
                        finalize("max_words_reached")
                        continue
            finalize("max_words_reached")
            continue

        current_segments.append(segment)
        current_word_count += segment.word_count
        if segment.paragraph_id not in current_paragraph_id_set:
            current_paragraph_ids.append(segment.paragraph_id)
            current_paragraph_id_set.add(segment.paragraph_id)
        index += 1

    finalize("end_of_section" if is_last_section else "section_boundary")

    if len(provisional_chunks) >= 2 and provisional_chunks[-1]["word_count"] < tail_merge_min_words:
        tail_chunk = provisional_chunks[-1]
        previous_chunk = provisional_chunks[-2]
        combined_word_count = previous_chunk["word_count"] + tail_chunk["word_count"]
        if combined_word_count <= max_words:
            previous_chunk["text"] = f"{previous_chunk['text']} {tail_chunk['text']}".strip()
            previous_chunk["word_count"] = combined_word_count
            for paragraph_id in tail_chunk["paragraph_ids"]:
                if paragraph_id not in previous_chunk["paragraph_ids"]:
                    previous_chunk["paragraph_ids"].append(paragraph_id)
            tail_reason = "end_of_section_tail_merge" if is_last_section else "section_boundary_tail_merge"
            previous_chunk["reason"] = tail_reason
            previous_chunk["segments"].extend(tail_chunk["segments"])
            previous_chunk["tail_merged"] = True
            provisional_chunks.pop()

    # Overlap: prepend OVERLAP_WORDS từ cuối chunk trước vào đầu chunk kế (sliding window
    # nội-section). Lưu text gốc để word_count/paragraph_ids vẫn phản ánh nội dung chính;
    # overlap chỉ là phần ngữ cảnh thêm ở đầu, đánh dấu bằng cờ has_overlap_prefix.
    if OVERLAP_WORDS > 0 and len(provisional_chunks) >= 2:
        original_texts = [c["text"] for c in provisional_chunks]
        for pos in range(1, len(provisional_chunks)):
            prev_text = original_texts[pos - 1]
            prev_words = prev_text.split()
            if len(prev_words) <= OVERLAP_WORDS:
                overlap_text = prev_text
            else:
                overlap_text = " ".join(prev_words[-OVERLAP_WORDS:])
            if overlap_text:
                provisional_chunks[pos]["text"] = f"{overlap_text} {provisional_chunks[pos]['text']}".strip()
                provisional_chunks[pos]["has_overlap_prefix"] = True

    chunk_results: list[ChunkBuildResult] = []
    for chunk_data in provisional_chunks:
        chunk_start_index += 1
        chunk_id = f"{document.doc_id}_c{chunk_start_index:03d}"
        chunk_results.append(
            ChunkBuildResult(
                chunk_id=chunk_id,
                doc_id=document.doc_id,
                doc_title=document.doc_title,
                source_file=document.source_file,
                section_title=section.section_title,
                section_index=section.section_index,
                chunk_index=chunk_start_index,
                paragraph_ids=chunk_data["paragraph_ids"],
                text=chunk_data["text"],
                word_count=chunk_data["word_count"],
                chunking_method=_make_chunk_method(
                    chunk_data["segments"],
                    tail_merged=bool(chunk_data.get("tail_merged")),
                ),
                reason=chunk_data["reason"],
                has_overlap_prefix=bool(chunk_data.get("has_overlap_prefix")),
            )
        )

    section.chunk_count = len(chunk_results)
    return chunk_results, chunk_start_index


def build_markdown_stores(input_dir: str | Path, output_dir: str | Path, adaptive: bool = True) -> dict[str, Any]:
    input_root = Path(input_dir)
    layout = ensure_storage_layout(output_dir)
    output_root = layout["root"]

    markdown_files = sorted(input_root.glob("*.md"))
    if not markdown_files:
        raise FileNotFoundError(f"No markdown files found in {input_root}")

    # --- Phase 1: Parse all documents ---
    print(f"Parsing {len(markdown_files)} markdown files ...")
    parsed_documents: list = []
    for markdown_file in markdown_files:
        parsed_documents.append(parse_markdown_document(markdown_file))

    # --- Phase 2: Choose chunking strategy (once for the entire corpus) ---
    chosen_strategy: str | None = None
    if adaptive:
        from .adaptive_chunking import evaluate_best_strategy, apply_chunking_strategy
        chosen_strategy = evaluate_best_strategy(parsed_documents)

    # --- Phase 3: Chunk each document with the chosen strategy ---
    documents: list[dict[str, Any]] = []
    paragraph_store: list[dict[str, Any]] = []
    chunk_store: list[dict[str, Any]] = []
    trace_records: list[dict[str, Any]] = []

    for doc_idx, document in enumerate(parsed_documents, start=1):
        if adaptive and chosen_strategy is not None:
            print(f"  [{doc_idx}/{len(parsed_documents)}] Chunking {document.source_file} with '{chosen_strategy}' ...")
            section_chunks = apply_chunking_strategy(document, strategy=chosen_strategy)
            doc_chunk_count = len(section_chunks)
        else:
            section_chunks = []
            doc_chunk_count = 0
            for section_index, section in enumerate(document.sections):
                section_paragraphs = [paragraph for paragraph in document.paragraphs if paragraph.section_index == section.section_index]
                s_chunks, doc_chunk_count = chunk_section(
                    document=document,
                    section=section,
                    paragraphs=section_paragraphs,
                    chunk_start_index=doc_chunk_count,
                    is_last_section=section_index == len(document.sections) - 1,
                )
                section_chunks.extend(s_chunks)

        chunk_store.extend(chunk.to_chunk_record() for chunk in section_chunks)
        trace_records.extend(chunk.to_trace_record() for chunk in section_chunks)

        document_record = document.to_document_record()
        document_record["chunk_count"] = doc_chunk_count
        documents.append(document_record)
        paragraph_store.extend(paragraph.to_dict() for paragraph in document.paragraphs)

    document_store_path = store_path("documents", output_root)
    paragraph_store_path = store_path("paragraphs", output_root)
    chunk_store_path = store_path("chunks", output_root)
    chunk_trace_path = trace_path("chunking_trace.jsonl", output_root)

    save_json(document_store_path, documents)
    save_json(paragraph_store_path, paragraph_store)
    save_json(chunk_store_path, chunk_store)
    write_jsonl(chunk_trace_path, trace_records)

    summary = summarize_chunk_stores(documents, paragraph_store, chunk_store)
    summary.update(
        {
            "input_dir": str(input_root),
            "output_dir": str(output_root),
            "document_store_path": str(document_store_path),
            "paragraph_store_path": str(paragraph_store_path),
            "chunk_store_path": str(chunk_store_path),
            "trace_path": str(chunk_trace_path),
        }
    )
    return summary


def write_jsonl(path: str | Path, records: Iterable[dict[str, Any]]) -> Path:
    target = Path(path)
    ensure_dir(target.parent)
    with target.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return target


def summarize_chunk_stores(
    documents: list[dict[str, Any]],
    paragraph_store: list[dict[str, Any]],
    chunk_store: list[dict[str, Any]],
) -> dict[str, Any]:
    word_counts = [chunk["word_count"] for chunk in chunk_store]
    doc_chunk_counts = Counter(chunk["doc_id"] for chunk in chunk_store)
    total_sections = sum(len(document.get("sections", [])) for document in documents)

    summary = {
        "document_count": len(documents),
        "section_count": total_sections,
        "paragraph_count": len(paragraph_store),
        "chunk_count": len(chunk_store),
        "avg_words_per_chunk": round(mean(word_counts), 2) if word_counts else 0,
        "min_words_per_chunk": min(word_counts) if word_counts else 0,
        "max_words_per_chunk": max(word_counts) if word_counts else 0,
        "top_docs_by_chunk_count": doc_chunk_counts.most_common(5),
    }
    return summary


def resolve_markdown_input_dir(preferred_input: str | Path, root_dir: Path | None = None) -> Path:
    root = root_dir or Path(__file__).resolve().parents[2]
    preferred_path = Path(preferred_input)
    if not preferred_path.is_absolute():
        preferred_path = root / preferred_path

    if preferred_path.exists() and list(preferred_path.glob("*.md")):
        return preferred_path

    fallback = root / "processed"
    if fallback.exists() and list(fallback.glob("*.md")):
        return fallback

    if preferred_path.exists():
        return preferred_path
    return preferred_path


def run_markdown_chunking(input_dir: str | Path, output_dir: str | Path, adaptive: bool = True) -> dict[str, Any]:
    resolved_input = resolve_markdown_input_dir(input_dir)
    return build_markdown_stores(resolved_input, output_dir, adaptive=adaptive)
