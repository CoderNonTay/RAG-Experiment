from __future__ import annotations

import json
import re
import gc
from pathlib import Path
from typing import Any
import numpy as np

from .markdown_chunker import (
    ParsedDocument,
    ParsedSection,
    ParsedParagraph,
    ChunkBuildResult,
    chunk_section,
    count_words,
)
from ..common.llm_service import openai_client, openai_chat_model
from ..embedding.embedding_model import encode_texts

# Constants matching paper boundaries
MIN_TOKENS = 100
MAX_TOKENS = 1100
MAX_MERGED_TOKENS = 1150

# Văn bản pháp luật VN: marker đầu Khoản ("1. ", "2. ") để chunk bám ranh giới khoản.
KHOAN_MARKER_RE = re.compile(r"^\s*\d+\.\s")


_TIKTOKEN_ENCODER: Any | None = None

def count_tokens(text: str) -> int:
    """Helper to count tokens using tiktoken with a global cache & robust fallback."""
    global _TIKTOKEN_ENCODER
    if _TIKTOKEN_ENCODER is None:
        try:
            import tiktoken
            _TIKTOKEN_ENCODER = tiktoken.get_encoding("cl100k_base")
        except Exception:
            _TIKTOKEN_ENCODER = False

    if _TIKTOKEN_ENCODER:
        return len(_TIKTOKEN_ENCODER.encode(text))
    else:
        # Fallback proxy: 1 word is roughly 1.3 tokens
        return int(len(text.split()) * 1.3)


# --- 1. Candidate Chunkers ---

def chunk_recursive_1100(document: ParsedDocument) -> list[ChunkBuildResult]:
    """Targeting 1,100 tokens (approx 750 words)."""
    chunks: list[ChunkBuildResult] = []
    doc_chunk_count = 0
    for section_index, section in enumerate(document.sections):
        section_paragraphs = [p for p in document.paragraphs if p.section_index == section.section_index]
        section_chunks, doc_chunk_count = chunk_section(
            document=document,
            section=section,
            paragraphs=section_paragraphs,
            chunk_start_index=doc_chunk_count,
            is_last_section=section_index == len(document.sections) - 1,
            min_words=150,
            max_words=750,
            tail_merge_min_words=80,
        )
        chunks.extend(section_chunks)
    for c in chunks:
        c.chunking_method = "recursive_1100"
    return chunks


def chunk_legal_khoan(document: ParsedDocument, max_words: int = 380) -> list[ChunkBuildResult]:
    """Chunk theo ranh giới Khoản cho văn bản pháp luật VN.

    Mỗi section = một Điều. Trong Điều, gom mỗi Khoản (paragraph mở đầu bằng
    'N. ') cùng toàn bộ Điểm con (a, b, c...) thành một đơn vị không tách rời —
    vì mức phạt nằm ở đầu Khoản còn hành vi nằm ở các Điểm, phải đi cùng nhau.
    Khoản quá dài thì tách tại ranh giới Điểm; nhiều Khoản nhỏ cùng một Điều
    được gói chung tới max_words.
    """
    chunks: list[ChunkBuildResult] = []
    doc_chunk_count = 0

    for section in document.sections:
        section_paragraphs = [p for p in document.paragraphs if p.section_index == section.section_index]
        if not section_paragraphs:
            continue

        # Gom thành các nhóm Khoản: mỗi nhóm bắt đầu ở paragraph có marker 'N. '.
        groups: list[list[ParsedParagraph]] = []
        current: list[ParsedParagraph] = []
        for p in section_paragraphs:
            if KHOAN_MARKER_RE.match(p.text.strip()) and current:
                groups.append(current)
                current = [p]
            else:
                current.append(p)
        if current:
            groups.append(current)

        buffer: list[ParsedParagraph] = []

        def flush(paras: list[ParsedParagraph]) -> None:
            nonlocal doc_chunk_count
            text = " ".join(p.text for p in paras).strip()
            if not text:
                return
            doc_chunk_count += 1
            chunks.append(ChunkBuildResult(
                chunk_id=f"{document.doc_id}_c{doc_chunk_count:03d}",
                doc_id=document.doc_id,
                doc_title=document.doc_title,
                source_file=document.source_file,
                section_title=section.section_title,
                section_index=section.section_index,
                chunk_index=doc_chunk_count,
                paragraph_ids=[p.paragraph_id for p in paras],
                text=text,
                word_count=count_words(text),
                chunking_method="legal_khoan",
                reason="khoan_group",
            ))

        for group in groups:
            group_words = sum(p.word_count for p in group)
            if group_words > max_words:
                if buffer:
                    flush(buffer)
                    buffer = []
                # Tách Khoản lớn tại ranh giới Điểm, giữ <= max_words mỗi mảnh.
                sub: list[ParsedParagraph] = []
                sub_words = 0
                for p in group:
                    if sub and sub_words + p.word_count > max_words:
                        flush(sub)
                        sub = [p]
                        sub_words = p.word_count
                    else:
                        sub.append(p)
                        sub_words += p.word_count
                if sub:
                    flush(sub)
                continue
            if buffer and sum(p.word_count for p in buffer) + group_words > max_words:
                flush(buffer)
                buffer = []
            buffer.extend(group)
        if buffer:
            flush(buffer)

    return chunks


def chunk_recursive_600(document: ParsedDocument) -> list[ChunkBuildResult]:
    """Targeting 600 tokens (approx 400 words)."""
    chunks: list[ChunkBuildResult] = []
    doc_chunk_count = 0
    for section_index, section in enumerate(document.sections):
        section_paragraphs = [p for p in document.paragraphs if p.section_index == section.section_index]
        section_chunks, doc_chunk_count = chunk_section(
            document=document,
            section=section,
            paragraphs=section_paragraphs,
            chunk_start_index=doc_chunk_count,
            is_last_section=section_index == len(document.sections) - 1,
            min_words=70,
            max_words=400,
            tail_merge_min_words=40,
        )
        chunks.extend(section_chunks)
    for c in chunks:
        c.chunking_method = "recursive_600"
    return chunks


def _get_llm_regex_pattern(sample_text: str) -> str:
    """Prompt LLM to obtain a custom regex delimiter."""
    client = openai_client()
    if not client:
        return r"\n\n+"

    prompt = (
        "<Task>\n"
        "Your task is to split a long document into self-contained and logically complete "
        "chunks to be used in a Retrieval Augmented Generation (RAG) system. Given a "
        "document text, choose the best **unique** regular-expression to be used as a *delimiter* "
        "to split it into small chunks using the Python `re` engine and the `re.split` function.\n"
        "</Task>\n"
        "<Output requirements>\n"
        "You **must** return only the answer in this format:\n"
        "<regex>regex pattern here</regex>\n"
        "</Output requirements>\n"
        "<Splitting guidelines>\n"
        "- The regex pattern **must** be valid.\n"
        "- Do not split paragraphs or titles from the text that follows them.\n"
        "- Avoid splitting tables or list structures.\n"
        "</Splitting guidelines>\n"
        f"Now, please apply this method to the following text sample:\n\n{sample_text[:8000]}"
    )
    try:
        response = client.responses.create(
            model=openai_chat_model(),
            input=prompt,
            max_output_tokens=100,
            temperature=0.0
        )
        content = getattr(response, "output_text", "") or ""
        match = re.search(r"<regex>(.*?)</regex>", content, re.DOTALL)
        if match:
            pattern = match.group(1).strip()
            # Simple check if regex compiles
            re.compile(pattern)
            return pattern
    except Exception:
        pass
    return r"\n\n+"


def chunk_llm_regex(document: ParsedDocument) -> list[ChunkBuildResult]:
    """Splits each section's text using an LLM-designed regex."""
    sample_text = "\n\n".join(p.text for p in document.paragraphs[:30])
    pattern = _get_llm_regex_pattern(sample_text)

    try:
        regex_split = re.compile(pattern)
    except Exception:
        regex_split = re.compile(r"\n\n+")

    chunks: list[ChunkBuildResult] = []
    doc_chunk_count = 0

    for section_index, section in enumerate(document.sections):
        section_paragraphs = [p for p in document.paragraphs if p.section_index == section.section_index]
        if not section_paragraphs:
            continue

        # Group paragraphs to reconstruct section text
        section_text = "\n\n".join(p.text for p in section_paragraphs)
        parts = [p.strip() for p in regex_split.split(section_text) if p.strip()]

        # Fallback if regex split failed to yield chunks
        if not parts:
            parts = [section_text]

        for chunk_idx, part in enumerate(parts, start=1):
            doc_chunk_count += 1
            chunk_id = f"{document.doc_id}_c{doc_chunk_count:03d}"
            # Match paragraph IDs that overlap with the text
            paragraph_ids = []
            for p in section_paragraphs:
                if p.text in part or part in p.text:
                    paragraph_ids.append(p.paragraph_id)

            chunks.append(
                ChunkBuildResult(
                    chunk_id=chunk_id,
                    doc_id=document.doc_id,
                    doc_title=document.doc_title,
                    source_file=document.source_file,
                    section_title=section.section_title,
                    section_index=section.section_index,
                    chunk_index=doc_chunk_count,
                    paragraph_ids=paragraph_ids or [p.paragraph_id for p in section_paragraphs],
                    text=part,
                    word_count=count_words(part),
                    chunking_method="llm_regex",
                    reason="llm_regex_split",
                )
            )

    return chunks


def chunk_page_processed(document: ParsedDocument) -> list[ChunkBuildResult]:
    """Fallback page-level simulator grouping every 8 paragraphs."""
    chunks: list[ChunkBuildResult] = []
    doc_chunk_count = 0

    for section_index, section in enumerate(document.sections):
        section_paragraphs = [p for p in document.paragraphs if p.section_index == section.section_index]
        if not section_paragraphs:
            continue

        # Group paragraphs by 8
        chunk_size = 8
        for i in range(0, len(section_paragraphs), chunk_size):
            group = section_paragraphs[i : i + chunk_size]
            part_text = "\n\n".join(p.text for p in group)
            doc_chunk_count += 1
            chunk_id = f"{document.doc_id}_c{doc_chunk_count:03d}"
            chunks.append(
                ChunkBuildResult(
                    chunk_id=chunk_id,
                    doc_id=document.doc_id,
                    doc_title=document.doc_title,
                    source_file=document.source_file,
                    section_title=section.section_title,
                    section_index=section.section_index,
                    chunk_index=doc_chunk_count,
                    paragraph_ids=[p.paragraph_id for p in group],
                    text=part_text,
                    word_count=count_words(part_text),
                    chunking_method="page_processed",
                    reason="paragraph_grouping",
                )
            )
    return chunks


# --- 2. Post-Processing / Regularization ---

def _split_markdown_table_safely(table_text: str, max_tokens: int = MAX_TOKENS) -> list[str]:
    """Splits a markdown table into sub-tables of dynamic rows ensuring each sub-table <= max_tokens."""
    lines = table_text.splitlines()
    if len(lines) <= 2:
        return [table_text]

    # Detect header rows (usually first 2 lines in MD table)
    header = lines[:2]
    rows = lines[2:]

    sub_tables = []
    current_rows = []
    current_tokens = count_tokens("\n".join(header))

    for row in rows:
        row_tokens = count_tokens(row + "\n")
        # If a single row is too large, split it specially
        if row_tokens + count_tokens("\n".join(header)) > max_tokens:
            if current_rows:
                sub_tables.append("\n".join(header + current_rows))
                current_rows = []
                current_tokens = count_tokens("\n".join(header))
            # Split this huge row by words
            row_parts = _split_large_sentence(row, max_tokens - count_tokens("\n".join(header)))
            for part in row_parts:
                sub_tables.append("\n".join(header + [part]))
            continue

        if current_tokens + row_tokens > max_tokens:
            if current_rows:
                sub_tables.append("\n".join(header + current_rows))
            current_rows = [row]
            current_tokens = count_tokens("\n".join(header)) + row_tokens
        else:
            current_rows.append(row)
            current_tokens += row_tokens

    if current_rows:
        sub_tables.append("\n".join(header + current_rows))

    return sub_tables


def _split_large_sentence(sent: str, max_tokens: int = MAX_TOKENS) -> list[str]:
    """Helper to split a single sentence by words if it exceeds the maximum token count."""
    words = sent.split()
    sub_sents = []
    current_words = []
    current_tokens = 0
    for word in words:
        word_tokens = count_tokens(word + " ")
        if current_tokens + word_tokens > max_tokens:
            if current_words:
                sub_sents.append(" ".join(current_words))
            current_words = [word]
            current_tokens = word_tokens
        else:
            current_words.append(word)
            current_tokens += word_tokens
    if current_words:
        sub_sents.append(" ".join(current_words))
    return sub_sents


def post_process_chunks(chunks: list[ChunkBuildResult], document: ParsedDocument) -> list[ChunkBuildResult]:
    """Applies Oversized-chunk splitting and Tiny-chunk merging."""
    # Step 1: Oversized splitting
    split_chunks: list[ChunkBuildResult] = []
    for chunk in chunks:
        tokens = count_tokens(chunk.text)
        if tokens <= MAX_TOKENS:
            split_chunks.append(chunk)
            continue

        # Handle Markdown Tables
        if "|" in chunk.text and "\n|-" in chunk.text:
            sub_tables = _split_markdown_table_safely(chunk.text, MAX_TOKENS)
            for idx, sub_table in enumerate(sub_tables):
                split_chunks.append(
                    ChunkBuildResult(
                        chunk_id=f"{chunk.chunk_id}_t{idx}",
                        doc_id=chunk.doc_id,
                        doc_title=chunk.doc_title,
                        source_file=chunk.source_file,
                        section_title=chunk.section_title,
                        section_index=chunk.section_index,
                        chunk_index=chunk.chunk_index,
                        paragraph_ids=chunk.paragraph_ids,
                        text=sub_table,
                        word_count=count_words(sub_table),
                        chunking_method=f"{chunk.chunking_method}+table_split",
                        reason="table_oversized_split",
                    )
                )
            continue

        # Handle long paragraphs/texts: split by sentences
        raw_sentences = re.split(r"(?<=[.!?])\s+", chunk.text)
        sentences = []
        for r_sent in raw_sentences:
            if count_tokens(r_sent) > MAX_TOKENS:
                sentences.extend(_split_large_sentence(r_sent, MAX_TOKENS))
            else:
                sentences.append(r_sent)

        current_block = []
        current_tokens = 0
        idx = 0
        for sent in sentences:
            sent_tokens = count_tokens(sent)
            if current_tokens + sent_tokens > MAX_TOKENS:
                if current_block:
                    text_block = " ".join(current_block)
                    split_chunks.append(
                        ChunkBuildResult(
                            chunk_id=f"{chunk.chunk_id}_s{idx}",
                            doc_id=chunk.doc_id,
                            doc_title=chunk.doc_title,
                            source_file=chunk.source_file,
                            section_title=chunk.section_title,
                            section_index=chunk.section_index,
                            chunk_index=chunk.chunk_index,
                            paragraph_ids=chunk.paragraph_ids,
                            text=text_block,
                            word_count=count_words(text_block),
                            chunking_method=f"{chunk.chunking_method}+text_split",
                            reason="text_oversized_split",
                        )
                    )
                    idx += 1
                current_block = [sent]
                current_tokens = sent_tokens
            else:
                current_block.append(sent)
                current_tokens += sent_tokens

        if current_block:
            text_block = " ".join(current_block)
            split_chunks.append(
                ChunkBuildResult(
                    chunk_id=f"{chunk.chunk_id}_s{idx}",
                    doc_id=chunk.doc_id,
                    doc_title=chunk.doc_title,
                    source_file=chunk.source_file,
                    section_title=chunk.section_title,
                    section_index=chunk.section_index,
                    chunk_index=chunk.chunk_index,
                    paragraph_ids=chunk.paragraph_ids,
                    text=text_block,
                    word_count=count_words(text_block),
                    chunking_method=f"{chunk.chunking_method}+text_split",
                    reason="text_oversized_split",
                )
            )

    # Step 2: Tiny-chunk merging
    merged_chunks: list[ChunkBuildResult] = []
    i = 0
    while i < len(split_chunks):
        chunk = split_chunks[i]
        tokens = count_tokens(chunk.text)

        # Merge forward if chunk is too small
        if tokens < MIN_TOKENS and i + 1 < len(split_chunks):
            next_chunk = split_chunks[i + 1]
            next_tokens = count_tokens(next_chunk.text)
            if tokens + next_tokens <= MAX_MERGED_TOKENS:
                # Merge chunk i into i+1
                next_chunk.text = f"{chunk.text}\n\n{next_chunk.text}"
                next_chunk.word_count = count_words(next_chunk.text)
                next_chunk.paragraph_ids = list(set(chunk.paragraph_ids + next_chunk.paragraph_ids))
                next_chunk.chunking_method = f"{next_chunk.chunking_method}+tiny_merge"
                i += 1
                continue

        # Merge backward if it's the last chunk and still too small
        if tokens < MIN_TOKENS and i == len(split_chunks) - 1 and merged_chunks:
            prev_chunk = merged_chunks[-1]
            prev_tokens = count_tokens(prev_chunk.text)
            if tokens + prev_tokens <= MAX_MERGED_TOKENS:
                prev_chunk.text = f"{prev_chunk.text}\n\n{chunk.text}"
                prev_chunk.word_count = count_words(prev_chunk.text)
                prev_chunk.paragraph_ids = list(set(prev_chunk.paragraph_ids + chunk.paragraph_ids))
                prev_chunk.chunking_method = f"{prev_chunk.chunking_method}+tiny_merge"
                i += 1
                continue

        merged_chunks.append(chunk)
        i += 1

    # Renumber chunk indices
    for idx, c in enumerate(merged_chunks, start=1):
        c.chunk_index = idx
        c.chunk_id = f"{c.doc_id}_c{idx:03d}"

    return merged_chunks


# --- 3. Intrinsic Metrics ---

def compute_sc(chunks: list[ChunkBuildResult]) -> float:
    """Size Compliance (SC): proportion of chunks within [100, 1100] tokens."""
    if not chunks:
        return 0.0
    compliant = sum(1 for c in chunks if MIN_TOKENS <= count_tokens(c.text) <= MAX_TOKENS)
    return compliant / len(chunks)


def compute_bi(chunks: list[ChunkBuildResult], document: ParsedDocument) -> float:
    """Block Integrity (BI): checks if paragraphs remain unbroken across chunk boundaries."""
    if not chunks or not document.paragraphs:
        return 1.0

    # Map paragraph ID to the index of chunks containing it
    paragraph_chunk_mapping: dict[str, set[int]] = {}
    for idx, chunk in enumerate(chunks):
        for p_id in chunk.paragraph_ids:
            paragraph_chunk_mapping.setdefault(p_id, set()).add(idx)

    unbroken_blocks = 0
    for p in document.paragraphs:
        chunk_indices = paragraph_chunk_mapping.get(p.paragraph_id, set())
        # A block is broken if it is split among more than 1 chunk
        if len(chunk_indices) <= 1:
            unbroken_blocks += 1

    return unbroken_blocks / len(document.paragraphs)


def compute_icc(chunks: list[ChunkBuildResult]) -> float:
    """Intrachunk Cohesion (ICC): mean cosine similarity between sentence and chunk embeddings."""
    if not chunks:
        return 0.0

    # Gather texts to embed
    chunk_texts = [c.text for c in chunks]
    sentence_texts = []
    chunk_sentence_indices = []

    for idx, c in enumerate(chunks):
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", c.text) if s.strip()]
        for sent in sentences:
            sentence_texts.append(sent)
            chunk_sentence_indices.append(idx)

    if not sentence_texts:
        return 1.0

    try:
        # Encode chunks and sentences using our nomic embedding model
        chunk_embeddings = encode_texts(chunk_texts)
        sentence_embeddings = encode_texts(sentence_texts)

        chunk_vectors = np.array(chunk_embeddings, dtype=np.float32)
        # Normalize
        chunk_norms = np.linalg.norm(chunk_vectors, axis=1, keepdims=True)
        chunk_vectors = chunk_vectors / np.where(chunk_norms == 0, 1e-9, chunk_norms)

        sentence_vectors = np.array(sentence_embeddings, dtype=np.float32)
        sentence_norms = np.linalg.norm(sentence_vectors, axis=1, keepdims=True)
        sentence_vectors = sentence_vectors / np.where(sentence_norms == 0, 1e-9, sentence_norms)

        similarities = []
        for s_idx, c_idx in enumerate(chunk_sentence_indices):
            similarity = np.dot(sentence_vectors[s_idx], chunk_vectors[c_idx])
            similarities.append(max(0.0, float(similarity)))

        return float(np.mean(similarities))
    except Exception:
        return 0.5  # Fallback


def compute_dcc(chunks: list[ChunkBuildResult]) -> float:
    """Document Contextual Coherence (DCC): cosine similarity with local context window."""
    if len(chunks) <= 1:
        return 1.0

    try:
        chunk_texts = [c.text for c in chunks]
        chunk_embeddings = encode_texts(chunk_texts)

        chunk_vectors = np.array(chunk_embeddings, dtype=np.float32)
        chunk_norms = np.linalg.norm(chunk_vectors, axis=1, keepdims=True)
        chunk_vectors = chunk_vectors / np.where(chunk_norms == 0, 1e-9, chunk_norms)

        similarities = []
        # Local sliding window of size 3 (current, prev, next)
        for i in range(len(chunks)):
            neighbors = []
            if i > 0:
                neighbors.append(chunk_vectors[i - 1])
            neighbors.append(chunk_vectors[i])
            if i < len(chunks) - 1:
                neighbors.append(chunk_vectors[i + 1])

            window_vector = np.mean(neighbors, axis=0)
            window_norm = np.linalg.norm(window_vector)
            if window_norm > 0:
                window_vector = window_vector / window_norm

            similarity = np.dot(chunk_vectors[i], window_vector)
            similarities.append(max(0.0, float(similarity)))

        return float(np.mean(similarities))
    except Exception:
        return 0.5


def compute_rc(chunks: list[ChunkBuildResult]) -> float:
    """References Completeness (RC): heuristic entity-pronoun tracking."""
    # English and Vietnamese pronouns
    pronoun_regex = re.compile(
        r"\b(he|she|it|they|him|her|them|his|her|their|nó|họ|chúng|ông ấy|bà ấy|họ)\b",
        re.IGNORECASE
    )
    # Proper nouns/capitalized words
    entity_regex = re.compile(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b")

    total_pronouns = 0
    broken_references = 0

    for chunk_idx, chunk in enumerate(chunks):
        pronouns = pronoun_regex.findall(chunk.text)
        total_pronouns += len(pronouns)

        # For pronouns, search back to find if its closest antecedent exists in another chunk
        # Since we segment sequentially, if a pronoun is at the start of a chunk,
        # we check if there are capitalized entities in the preceding chunk, and none in current chunk
        entities_in_current = entity_regex.findall(chunk.text)
        if not entities_in_current and chunk_idx > 0:
            entities_in_prev = entity_regex.findall(chunks[chunk_idx - 1].text)
            if entities_in_prev:
                broken_references += len(pronouns)

    if total_pronouns == 0:
        return 1.0
    return max(0.0, 1.0 - (broken_references / total_pronouns))


# --- 4. Adaptive Selection Orchestrator ---

CANDIDATE_CHUNKERS = {
    "legal_khoan": chunk_legal_khoan,
    "recursive_1100": chunk_recursive_1100,
    "recursive_600": chunk_recursive_600,
    "llm_regex": chunk_llm_regex,
    "page_processed": chunk_page_processed,
}


def evaluate_best_strategy(
    documents: list[ParsedDocument],
    token_budget: int = 8000,
) -> str:
    """Evaluate all candidate chunkers on a sample from the corpus and return the best strategy name.

    Samples paragraphs across *all* provided documents until ~token_budget tokens
    are collected.  This means the evaluation runs **once** for the entire corpus
    instead of once per file.
    """
    # --- Build a synthetic evaluation document from the corpus sample ---
    # Chỉ lấy ~token_budget token đầu tiên từ TOÀN BỘ corpus (across all files)
    # để đánh giá chiến lược chunking, sau đó áp dụng chiến lược tốt nhất cho toàn bộ.
    eval_paragraphs: list = []
    token_acc = 0
    budget_reached = False
    for doc in documents:
        if budget_reached:
            break
        for p in doc.paragraphs:
            p_tokens = count_tokens(p.text)
            if token_acc + p_tokens > token_budget and eval_paragraphs:
                budget_reached = True
                break
            eval_paragraphs.append(p)
            token_acc += p_tokens
            if token_acc >= token_budget:
                budget_reached = True
                break

    if not eval_paragraphs:
        print("  [adaptive] No paragraphs to evaluate – defaulting to recursive_1100")
        return "recursive_1100"

    # Build a minimal ParsedDocument that covers only the sampled paragraphs
    eval_sections: list[ParsedSection] = []
    seen_sec_indices: set[int] = set()
    for p in eval_paragraphs:
        if p.section_index not in seen_sec_indices:
            seen_sec_indices.add(p.section_index)
            eval_sections.append(
                ParsedSection(
                    section_index=p.section_index,
                    section_title=p.section_title,
                    heading_level=0,
                )
            )

    eval_document = ParsedDocument(
        doc_id="__eval_corpus_sample__",
        doc_title="Corpus Evaluation Sample",
        source_file="<corpus>",
        sections=eval_sections,
        paragraphs=eval_paragraphs,
    )

    best_score = -1.0
    best_method = "recursive_1100"

    print(
        f"[Adaptive] Evaluating strategies on corpus sample "
        f"({len(eval_paragraphs)} paragraphs, ~{token_acc} tokens) ..."
    )
    for name, chunker_fn in CANDIDATE_CHUNKERS.items():
        try:
            sample_chunks = chunker_fn(eval_document)
            if not sample_chunks:
                continue

            sc = compute_sc(sample_chunks)
            bi = compute_bi(sample_chunks, eval_document)
            icc = compute_icc(sample_chunks)
            dcc = compute_dcc(sample_chunks)
            rc = compute_rc(sample_chunks)

            mean_score = (sc + bi + icc + dcc + rc) / 5.0
            print(
                f"  - {name}: SC={sc:.2f}, BI={bi:.2f}, ICC={icc:.2f}, "
                f"DCC={dcc:.2f}, RC={rc:.2f} -> Mean={mean_score:.4f}"
            )

            if mean_score > best_score:
                best_score = mean_score
                best_method = name
        except Exception as e:
            print(f"  - {name} failed: {e}")

    print(f"[Adaptive] Selected strategy: {best_method} (Mean Score: {best_score:.4f})")
    gc.collect()
    return best_method


def apply_chunking_strategy(
    document: ParsedDocument,
    strategy: str = "recursive_1100",
) -> list[ChunkBuildResult]:
    """Apply a named chunking strategy to a full document and return post-processed chunks."""
    chunker_fn = CANDIDATE_CHUNKERS.get(strategy)
    if chunker_fn is None:
        raise ValueError(f"Unknown chunking strategy: {strategy!r}")

    final_chunks = chunker_fn(document)
    regularized_chunks = post_process_chunks(final_chunks, document)
    gc.collect()
    return regularized_chunks


def select_best_chunking(document: ParsedDocument) -> list[ChunkBuildResult]:
    """Legacy wrapper: evaluates strategies on a single document and returns chunks.

    Prefer using evaluate_best_strategy() + apply_chunking_strategy() in batch
    pipelines to avoid redundant evaluation per file.
    """
    best = evaluate_best_strategy([document])
    return apply_chunking_strategy(document, strategy=best)

