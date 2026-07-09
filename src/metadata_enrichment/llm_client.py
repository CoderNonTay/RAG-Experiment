from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from ..common.env import load_project_env
from ..common.llm_service import openai_model, create_with_fallback
from ..common.tokenizer import normalize_text, tokenize
from ..common.utils import load_json, project_root, shorten_text
from .entity_extractor import entity_type, extract_entities, is_generic_entity
from .relation_utils import normalize_relation_predicate, parse_relation


DEFAULT_LLM_CONFIG: dict[str, Any] = {
    "backend": "mock",
    "model": "gpt-4o-mini",
    "max_chunks": 20,
    "retry_on_parse_error": True,
    "temperature": 0.0,
    "max_output_tokens": 700,
    "max_batch_output_tokens": 0,
    "batch_output_tokens_per_chunk": 700,
    "strict_batch_min_size": 0,
    "strict_batch_fail_fast": True,
    "batch_min_completion_ratio": 0.0,
    # Cơ chế fallback đa model: khi model chính lỗi, lần lượt thử các model trong
    # fallback_models (cùng backend). Mỗi model thử fallback_attempts_per_model lần,
    # cách nhau fallback_retry_wait_seconds giây; hết thì skip. Xem create_with_fallback.
    "fallback_models": [],
    "fallback_attempts_per_model": 2,
    "fallback_retry_wait_seconds": 30,
}


# Số chunk gộp vào 1 request cho mỗi backend (mặc định, có thể override qua config).
# Điểm nghẽu là MAX OUTPUT TOKENS chứ không phải context window.
# LƯU Ý: các giá trị này là mặc định an toàn; model thực tế có thể đổi mỗi lần chạy,
# nên ưu tiên set batch_sizes trong config/llm_config.json thay vì sửa ở đây.
DEFAULT_BATCH_SIZES: dict[str, int] = {
    "vilao": 15,
    "deepseek": 12,
    "gemini": 12,
    "openai": 10,
    "real_llm": 10,
    "vertex": 8,
    "openrouter": 8,
    "ollama": 1,
    "mock": 1,
}


def resolve_batch_size(backend: str, config: dict[str, Any] | None = None) -> int:
    """Lấy batch size cho backend: ưu tiên config['batch_sizes'][backend], rồi
    config['batch_size'], cuối cùng là mặc định theo backend."""
    backend_clean = (backend or "").strip().lower()
    cfg = config or {}
    sizes = cfg.get("batch_sizes")
    if isinstance(sizes, dict) and backend_clean in sizes:
        try:
            return max(1, int(sizes[backend_clean]))
        except (TypeError, ValueError):
            pass
    if cfg.get("batch_size") is not None:
        try:
            return max(1, int(cfg["batch_size"]))
        except (TypeError, ValueError):
            pass
    return DEFAULT_BATCH_SIZES.get(backend_clean, 1)


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_HEADING_PREFIX_RE = re.compile(r"^\s*(?:#+\s*)?(?:\d+(?:\.\d+)*\s*[-.:)]*\s*)?")
_COMPARISON_HINTS = (
    "compare",
    "comparison",
    "compared",
    "versus",
    "vs",
    "difference",
    "different",
)
_MECHANISM_HINTS = (
    "uses",
    "use",
    "using",
    "builds",
    "build",
    "constructs",
    "architecture",
    "framework",
    "pipeline",
    "mechanism",
)
_EVALUATION_HINTS = (
    "evaluation",
    "evaluate",
    "benchmark",
    "experiment",
    "results",
    "performance",
    "metric",
)
_DEFINITION_HINTS = (
    "introduction",
    "overview",
    "what is",
    "defines",
    "definition",
)
_WHY_HINTS = (
    "why",
    "challenge",
    "problem",
    "limitation",
    "issue",
)
_APPLICATION_HINTS = (
    "dataset",
    "application",
    "use case",
    "scenario",
)



def llm_config_path(path: str | Path | None = None) -> Path:
    if path is not None:
        return Path(path)
    return project_root() / "config" / "llm_config.json"


def load_llm_config(path: str | Path | None = None) -> dict[str, Any]:
    target = llm_config_path(path)
    raw = load_json(target, default=None)
    if not isinstance(raw, dict):
        return dict(DEFAULT_LLM_CONFIG)

    config = dict(DEFAULT_LLM_CONFIG)
    config.update(raw)
    config["backend"] = str(config.get("backend", "mock")).strip().lower() or "mock"
    config["model"] = str(config.get("model", "")).strip() or DEFAULT_LLM_CONFIG["model"]
    try:
        config["max_chunks"] = max(0, int(config.get("max_chunks", DEFAULT_LLM_CONFIG["max_chunks"])))
    except (TypeError, ValueError):
        config["max_chunks"] = DEFAULT_LLM_CONFIG["max_chunks"]
    try:
        config["max_output_tokens"] = max(64, int(config.get("max_output_tokens", DEFAULT_LLM_CONFIG["max_output_tokens"])))
    except (TypeError, ValueError):
        config["max_output_tokens"] = DEFAULT_LLM_CONFIG["max_output_tokens"]
    try:
        config["max_batch_output_tokens"] = max(0, int(config.get("max_batch_output_tokens", DEFAULT_LLM_CONFIG["max_batch_output_tokens"])))
    except (TypeError, ValueError):
        config["max_batch_output_tokens"] = DEFAULT_LLM_CONFIG["max_batch_output_tokens"]
    try:
        config["batch_output_tokens_per_chunk"] = max(64, int(config.get("batch_output_tokens_per_chunk", DEFAULT_LLM_CONFIG["batch_output_tokens_per_chunk"])))
    except (TypeError, ValueError):
        config["batch_output_tokens_per_chunk"] = DEFAULT_LLM_CONFIG["batch_output_tokens_per_chunk"]
    try:
        config["strict_batch_min_size"] = max(0, int(config.get("strict_batch_min_size", DEFAULT_LLM_CONFIG["strict_batch_min_size"])))
    except (TypeError, ValueError):
        config["strict_batch_min_size"] = DEFAULT_LLM_CONFIG["strict_batch_min_size"]
    config["strict_batch_fail_fast"] = bool(config.get("strict_batch_fail_fast", DEFAULT_LLM_CONFIG["strict_batch_fail_fast"]))
    try:
        ratio = float(config.get("batch_min_completion_ratio", DEFAULT_LLM_CONFIG["batch_min_completion_ratio"]))
        config["batch_min_completion_ratio"] = min(1.0, max(0.0, ratio))
    except (TypeError, ValueError):
        config["batch_min_completion_ratio"] = DEFAULT_LLM_CONFIG["batch_min_completion_ratio"]
    try:
        config["temperature"] = float(config.get("temperature", DEFAULT_LLM_CONFIG["temperature"]))
    except (TypeError, ValueError):
        config["temperature"] = DEFAULT_LLM_CONFIG["temperature"]
    config["retry_on_parse_error"] = bool(config.get("retry_on_parse_error", DEFAULT_LLM_CONFIG["retry_on_parse_error"]))

    # Fallback đa model: list tên model dự phòng (cùng backend), số lần thử mỗi model, thời gian chờ.
    raw_fallback = config.get("fallback_models", DEFAULT_LLM_CONFIG["fallback_models"])
    if isinstance(raw_fallback, list):
        config["fallback_models"] = [str(m).strip() for m in raw_fallback if str(m).strip()]
    else:
        config["fallback_models"] = []
    try:
        config["fallback_attempts_per_model"] = max(1, int(config.get("fallback_attempts_per_model", DEFAULT_LLM_CONFIG["fallback_attempts_per_model"])))
    except (TypeError, ValueError):
        config["fallback_attempts_per_model"] = DEFAULT_LLM_CONFIG["fallback_attempts_per_model"]
    try:
        config["fallback_retry_wait_seconds"] = max(0, int(config.get("fallback_retry_wait_seconds", DEFAULT_LLM_CONFIG["fallback_retry_wait_seconds"])))
    except (TypeError, ValueError):
        config["fallback_retry_wait_seconds"] = DEFAULT_LLM_CONFIG["fallback_retry_wait_seconds"]
    return config


def _split_sentences(text: str) -> list[str]:
    text = " ".join((text or "").split())
    if not text:
        return []
    return [sentence.strip() for sentence in _SENTENCE_SPLIT_RE.split(text) if sentence.strip()]


def _ordered_unique(values: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        cleaned = str(value).strip()
        if not cleaned:
            continue
        key = normalize_text(cleaned) or cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        ordered.append(cleaned)
    return ordered


def _clean_heading(title: str) -> str:
    cleaned = str(title or "").strip()
    if not cleaned:
        return ""
    parts = [part.strip() for part in cleaned.split(">") if part.strip()]
    cleaned = parts[-1] if parts else cleaned
    cleaned = _HEADING_PREFIX_RE.sub("", cleaned).strip(" -:.)")
    return " ".join(cleaned.split())


def _best_sentence(text: str, terms: list[str] | None = None) -> str:
    sentences = _split_sentences(text)
    if not sentences:
        return shorten_text(text, 220)

    if not terms:
        return shorten_text(sentences[0], 220)

    normalized_terms = [normalize_text(term) for term in terms if normalize_text(term)]
    best = sentences[0]
    best_score = -1
    best_length = len(best)
    for sentence in sentences:
        normalized_sentence = normalize_text(sentence)
        score = sum(1 for term in normalized_terms if term in normalized_sentence)
        length = len(sentence)
        if score > best_score or (score == best_score and length < best_length):
            best = sentence
            best_score = score
            best_length = length
    return shorten_text(best, 220)


def _extract_keywords(text: str, entities: list[dict[str, str]], limit: int = 8) -> list[str]:
    tokens = list(tokenize(text))
    counts = Counter(token for token in tokens if len(token) > 2 and not token.isdigit())
    keywords: list[str] = []
    for entity in entities:
        name = str(entity.get("name", "")).strip()
        if name:
            keywords.append(name)

    for token, _ in counts.most_common(limit * 2):
        if token not in {normalize_text(keyword) for keyword in keywords}:
            keywords.append(token)
        if len(keywords) >= limit:
            break
    return _ordered_unique(keywords)[:limit]


def _infer_question_types(text: str, section_title: str, entities: list[dict[str, str]]) -> list[str]:
    normalized = normalize_text(f"{section_title} {text}")
    question_types: list[str] = []

    if any(hint in normalized for hint in _DEFINITION_HINTS):
        question_types.append("definition")
    if any(hint in normalized for hint in _COMPARISON_HINTS):
        question_types.append("comparison")
    if any(hint in normalized for hint in _MECHANISM_HINTS):
        question_types.append("method_explanation")
    if any(hint in normalized for hint in _EVALUATION_HINTS):
        question_types.append("evaluation")
    if any(hint in normalized for hint in _WHY_HINTS):
        question_types.append("failure_analysis")
    if any(hint in normalized for hint in _APPLICATION_HINTS):
        question_types.append("data_processing")
    if "global" in normalized or "community" in normalized:
        question_types.append("global_query")
    if entities and len(entities) >= 2:
        question_types.append("comparison")

    return _ordered_unique(question_types) or ["other"]


def _infer_relation_verb(text: str) -> str:
    normalized = normalize_text(text)
    if any(hint in normalized for hint in _COMPARISON_HINTS):
        return "compares_with"
    if "improv" in normalized:
        return "improves"
    if "use" in normalized or "using" in normalized:
        return "uses"
    if "build" in normalized or "construct" in normalized:
        return "builds"
    if "evaluate" in normalized or "evaluation" in normalized:
        return "evaluates"
    return "mentions"


def _mock_entity_list(chunk: dict[str, Any]) -> list[dict[str, str]]:
    text = f"{chunk.get('doc_title', '')} {chunk.get('section_title', '')} {chunk.get('text', '')}"
    names = extract_entities(text)
    doc_title = str(chunk.get("doc_title") or "").strip()
    if doc_title and doc_title not in names:
        names.insert(0, doc_title)
    if not names:
        section_title = _clean_heading(str(chunk.get("section_title") or ""))
        if section_title:
            names.append(section_title)

    entities: list[dict[str, str]] = []
    seen: set[str] = set()
    for name in names:
        cleaned = str(name).strip()
        if not cleaned:
            continue
        key = normalize_text(cleaned) or cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        entities.append({"name": cleaned, "type": entity_type(cleaned)})
    return entities


def _mock_relations(chunk: dict[str, Any], metadata: dict[str, Any]) -> list[dict[str, str]]:
    text = str(chunk.get("text") or "")
    section_title = str(chunk.get("section_title") or "")
    entities = metadata.get("entities", []) or []
    if len(entities) < 2:
        return []

    relation_verb = _infer_relation_verb(f"{section_title} {text}")
    evidence = _best_sentence(text, [entity.get("name", "") for entity in entities])
    relations: list[dict[str, str]] = []
    source = str(entities[0].get("name", "")).strip()
    for entity in entities[1:6]:
        target = str(entity.get("name", "")).strip()
        if not source or not target or normalize_text(source) == normalize_text(target):
            continue
        relations.append(
            {
                "source": source,
                "relation": relation_verb,
                "target": target,
                "evidence": evidence,
            }
        )

    return relations


def _mock_summary(chunk: dict[str, Any]) -> str:
    text = str(chunk.get("text") or "").strip()
    return _best_sentence(text) if text else ""


def _build_mock_metadata(chunk: dict[str, Any]) -> dict[str, Any]:
    doc_title = str(chunk.get("doc_title") or chunk.get("title") or "").strip()
    section_title = _clean_heading(str(chunk.get("section_title") or ""))
    text = str(chunk.get("text") or "").strip()
    entities = _mock_entity_list(chunk)

    if section_title and section_title.lower() != "front matter":
        main_topic = section_title
    elif doc_title:
        main_topic = doc_title
    elif entities:
        main_topic = entities[0]["name"]
    else:
        main_topic = "Chunk overview"

    summary = _mock_summary(chunk)
    keywords = _extract_keywords(f"{doc_title} {section_title} {text}", entities)
    question_types_supported = _infer_question_types(text, section_title, entities)
    relations = _mock_relations(
        chunk,
        {
            "main_topic": main_topic,
            "entities": entities,
        },
    )

    return {
        "summary": summary,
        "main_topic": main_topic,
        "keywords": keywords,
        "entities": entities,
        "relations": relations,
        "question_types_supported": question_types_supported,
    }


def metadata_json_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "summary": {"type": "string"},
            "main_topic": {"type": "string"},
            "keywords": {
                "type": "array",
                "items": {"type": "string"},
            },
            "entities": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "name": {"type": "string"},
                        "type": {"type": "string"},
                    },
                    "required": ["name", "type"],
                },
            },
            "relations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "source": {"type": "string"},
                        "relation": {"type": "string"},
                        "target": {"type": "string"},
                        "evidence": {"type": "string"},
                    },
                    "required": ["source", "relation", "target", "evidence"],
                },
            },
            "question_types_supported": {
                "type": "array",
                "items": {"type": "string"},
            },
        },
        "required": ["summary", "main_topic", "keywords", "entities", "relations", "question_types_supported"],
    }


def build_metadata_instructions(chunk: dict[str, Any], retry_reason: str | None = None) -> str:
    retry_block = ""
    if retry_reason:
        retry_block = (
            "\nPrevious attempt failed validation. "
            "Return JSON only, with no code fences, no markdown, and no extra keys.\n"
        )

    schema_format = (
        "\nYour JSON response MUST contain all of the following keys:\n"
        "{\n"
        '  "summary": "concise summary string of the chunk text",\n'
        '  "main_topic": "the main topic string",\n'
        '  "keywords": ["keyword1", "keyword2"],\n'
        '  "entities": [\n'
        '    {"name": "entity name", "type": "a concise noun describing the entity type, e.g. person, organization, location, film, concept, event, method, dataset"}\n'
        '  ],\n'
        '  "relations": [\n'
        '    {"source": "source entity name", "relation": "a concise verb or short phrase describing the relation, e.g. directed, born_in, located_in, married_to, uses, contains, improves, member_of", "target": "target entity name", "evidence": "evidence text"}\n'
        '  ],\n'
        '  "question_types_supported": [\n'
        '    "a concise label, e.g. factual, biographical, comparison, definition, causal, temporal, spatial"\n'
        '  ]\n'
        "}\n"
    )

    return (
        "You extract metadata from a single document chunk.\n"
        "Rules:\n"
        "1. Use only the provided chunk text and its own headings. Do not invent outside facts.\n"
        "2. Do not rewrite or modify the original chunk text.\n"
        "3. Output valid JSON only, matching the supplied schema, with no markdown or extra keys.\n"
        "4. Extract relations only when they are explicitly supported by the chunk.\n"
        "5. Prefer relation source and target names that exactly match names in the entities array.\n"
        "6. Avoid vague endpoints such as 'this', 'the subject', or 'it' when a named entity exists.\n"
        "7. Use the most specific name available for entities (e.g. a proper noun rather than a generic description).\n"
        "8. Every relation must include a short evidence phrase grounded in the chunk.\n"
        "9. Extract 1-5 high-confidence relations when the chunk contains at least two meaningful related entities.\n"
        "10. If no clear relation exists, return an empty relations array.\n"
        "11. ENTITIES MUST BE SHORT, CANONICAL NOUN PHRASES (typically 1-5 words, hard limit 6 words). An entity is a reusable concept that could appear in many clauses — NOT a full clause copied from the text. For legal/regulatory text these INCLUDE: regulated subjects ('người điều khiển xe ô tô', 'người đi bộ', 'chủ phương tiện'), vehicles/objects ('xe ô tô', 'giấy phép lái xe', 'biển báo hiệu'), sanction types ('phạt tiền', 'trừ điểm', 'tước giấy phép lái xe'), named organizations ('Cảnh sát giao thông', 'Bộ Công an'), and named concepts ('nồng độ cồn', 'tốc độ tối đa', 'làn đường').\n"
        "12. DO NOT copy a whole violation clause as an entity. Instead, NORMALIZE it to its core concept.\n"
        "    GOOD: 'vượt đèn đỏ', 'dừng xe trong hầm', 'chở quá tải', 'sử dụng còi sai giờ'.\n"
        "    BAD (do NOT do this): 'không chấp hành hiệu lệnh, hướng dẫn của người điều khiển giao thông hoặc người kiểm soát giao thông', 'giấy phép lái xe không phù hợp với loại xe đang điều khiển'. These are clauses, not entities — shorten them to 'không chấp hành hiệu lệnh', 'giấy phép lái xe sai hạng'.\n"
        "13. Extract 3-8 entities per chunk and 1-5 relations. Legal clauses are relation-dense (subject → sanction, act → consequence, agency → responsibility); express the violation as a relation between short entities rather than as one long entity. Skip pure connectives and pronouns ('việc', 'điều này', 'như sau', 'trường hợp đó').\n"
        "- Keep summaries and values concise and grounded in the chunk.\n"
        "- Write entity names and relation values in the SAME LANGUAGE as the chunk (Vietnamese for Vietnamese text). Use lowercase_with_underscores ONLY for relation names and entity types (e.g. bị_xử_phạt, áp_dụng_cho, chịu_trách_nhiệm, người, tổ_chức, hành_vi, chế_tài).\n"
        f"{schema_format}"
        "\nWorked example (Vietnamese legal chunk → expected output). Follow this style exactly:\n"
        "CHUNK: \"1. Phạt tiền từ 400.000 đồng đến 600.000 đồng đối với người điều khiển xe ô tô không chấp hành hiệu lệnh của đèn tín hiệu giao thông.\"\n"
        "OUTPUT entities: "
        '[{"name": "người điều khiển xe ô tô", "type": "người"}, '
        '{"name": "không chấp hành đèn tín hiệu", "type": "hành_vi"}, '
        '{"name": "phạt tiền", "type": "chế_tài"}, '
        '{"name": "đèn tín hiệu giao thông", "type": "đối_tượng"}]\n'
        "OUTPUT relations: "
        '[{"source": "người điều khiển xe ô tô", "relation": "thực_hiện", "target": "không chấp hành đèn tín hiệu", "evidence": "người điều khiển xe ô tô không chấp hành hiệu lệnh của đèn tín hiệu"}, '
        '{"source": "không chấp hành đèn tín hiệu", "relation": "bị_xử_phạt", "target": "phạt tiền", "evidence": "Phạt tiền từ 400.000 đồng đến 600.000 đồng"}]\n'
        "Note how the long clause becomes SHORT entities ('không chấp hành đèn tín hiệu', not the whole sentence) joined by relations, and the fine amount is captured in the relation evidence, not as an entity name.\n"
        f"{retry_block}"
    )


def _chunk_payload(chunk: dict[str, Any]) -> dict[str, str]:
    return {
        "chunk_id": str(chunk.get("chunk_id") or "").strip(),
        "doc_id": str(chunk.get("doc_id") or "").strip(),
        "doc_title": str(chunk.get("doc_title") or chunk.get("title") or "").strip(),
        "section_title": str(chunk.get("section_title") or "").strip(),
        "source_file": str(chunk.get("source_file") or "").strip(),
        "text": str(chunk.get("text") or "").strip(),
    }


def batch_metadata_json_schema() -> dict[str, Any]:
    item_schema = metadata_json_schema()
    item_props = dict(item_schema["properties"])
    item_props["chunk_id"] = {"type": "string"}
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "results": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": item_props,
                    "required": ["chunk_id", *item_schema["required"]],
                },
            }
        },
        "required": ["results"],
    }


def build_batch_metadata_instructions(count: int, retry_reason: str | None = None) -> str:
    base = build_metadata_instructions({}, retry_reason=retry_reason)
    batch_header = (
        f"You extract metadata from a BATCH of {count} document chunks at once.\n"
        "The user message is a JSON array; each element is one chunk with its own 'chunk_id'.\n"
        "Return a single JSON object: {\"results\": [ ... ]} where 'results' is an array with EXACTLY one\n"
        "entry per input chunk. Each entry MUST include the matching 'chunk_id' plus all the metadata keys\n"
        "described below for that specific chunk. Do not merge chunks, do not skip any chunk, and keep the\n"
        "same order as the input. Apply all of the following per-chunk rules independently:\n\n"
    )
    # Bỏ câu mở đầu "single document chunk" của prompt gốc, thay bằng header batch.
    base_body = base.split("\n", 1)[1] if "\n" in base else base
    return batch_header + base_body


def build_metadata_user_input(chunk: dict[str, Any]) -> str:
    return json.dumps(_chunk_payload(chunk), ensure_ascii=False, indent=2)


def build_batch_metadata_user_input(chunks: list[dict[str, Any]]) -> str:
    return json.dumps([_chunk_payload(chunk) for chunk in chunks], ensure_ascii=False, indent=2)


def build_gleaning_instructions(count: int) -> str:
    """Prompt vòng gleaning (GraphRAG paper): bổ sung entity/relation BỊ SÓT ở pass 1.

    LM thường bỏ lỡ entity ở pass đầu. Vòng này đưa lại chunk + metadata đã trích, yêu cầu
    CHỈ thêm cái còn thiếu (không lặp cái đã có) → tăng recall entity → đồ thị dày hơn.
    """
    base = build_metadata_instructions({})
    base_body = base.split("\n", 1)[1] if "\n" in base else base
    header = (
        f"You are doing a GLEANING pass over {count} document chunks that were already processed once.\n"
        "The user message is a JSON array; each element has 'chunk_id', the chunk 'text', and "
        "'already_extracted' (entities/relations found in the first pass).\n"
        "Your job: find entities and relations that were MISSED in the first pass — many entities are "
        "typically still uncategorized. Re-read each chunk carefully.\n"
        "Return {\"results\": [...]} with one entry per chunk_id. For each chunk, return the COMPLETE merged\n"
        "metadata: keep every already_extracted entity/relation AND add the missed ones. Do not drop or rename\n"
        "anything from already_extracted. Keep the same order as input.\n\n"
    )
    return header + base_body


def build_gleaning_user_input(chunks: list[dict[str, Any]], prior: dict[str, dict[str, Any]]) -> str:
    items = []
    for chunk in chunks:
        cid = str(chunk.get("chunk_id") or "").strip()
        meta = prior.get(cid, {})
        items.append({
            "chunk_id": cid,
            "text": str(chunk.get("text") or "").strip(),
            "already_extracted": {
                "entities": meta.get("entities", []) or [],
                "relations": meta.get("relations", []) or [],
            },
        })
    return json.dumps(items, ensure_ascii=False, indent=2)


def strip_json_fences(raw_text: str) -> str:
    text = (raw_text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _repair_json(text: str) -> str:
    """Sửa các lỗi JSON phổ biến từ output LLM (trailing comma, unterminated string, v.v.)

    Các lỗi xử lý được:
    - Trailing comma trước } hoặc ] (ví dụ: ``[1, 2,]``)
    - Chuỗi chưa đóng ngoặc kép (model bị cắt giữa chừng)
    - Dấu ngoặc nhọn/vuông chưa đóng
    - Nội dung thừa sau JSON object chính
    """
    # Bước 1: Tìm ranh giới JSON object
    start = text.find("{")
    if start < 0:
        return text
    working = text[start:]

    # Bước 2: Loại bỏ trailing comma trước } hoặc ]
    working = re.sub(r",(\s*[}\]])", r"\1", working)

    # Thử parse sau khi sửa trailing comma
    try:
        json.loads(working)
        return working
    except json.JSONDecodeError:
        pass

    # Bước 3: Phân tích cấu trúc JSON để tìm lỗi
    in_string = False
    escape_next = False
    stack: list[str] = []  # Theo dõi các { và [ chưa đóng

    for char in working:
        if escape_next:
            escape_next = False
            continue

        if char == "\\" and in_string:
            escape_next = True
            continue

        if char == '"' and not escape_next:
            in_string = not in_string
            continue

        if in_string:
            continue

        if char in "{[":
            stack.append(char)
        elif char == "}" and stack and stack[-1] == "{":
            stack.pop()
        elif char == "]" and stack and stack[-1] == "[":
            stack.pop()

    repaired = working

    # Nếu đang ở trong chuỗi, đóng ngoặc kép
    if in_string:
        repaired += '"'

    # Loại bỏ trailing comma ở cuối (trước khi đóng ngoặc)
    repaired = re.sub(r",\s*$", "", repaired)

    # Đóng các cấu trúc còn mở (theo thứ tự ngược)
    for bracket in reversed(stack):
        if bracket == "{":
            repaired += "}"
        elif bracket == "[":
            repaired += "]"

    # Sửa trailing comma lần cuối sau khi thêm dấu đóng
    repaired = re.sub(r",(\s*[}\]])", r"\1", repaired)

    return repaired


def parse_metadata_json(raw_text: str) -> dict[str, Any]:
    text = strip_json_fences(raw_text)

    # Thử parse trực tiếp
    try:
        payload = json.loads(text)
        return validate_metadata_payload(payload)
    except json.JSONDecodeError:
        pass

    # Thử sửa JSON rồi parse lại
    repaired = _repair_json(text)
    try:
        payload = json.loads(repaired)
        return validate_metadata_payload(payload)
    except json.JSONDecodeError as exc:
        # Nếu vẫn không parse được, raise lỗi gốc với text đã sửa
        raise json.JSONDecodeError(
            f"Không thể parse JSON kể cả sau khi sửa: {exc.msg}",
            exc.doc,
            exc.pos,
        ) from exc


def parse_batch_metadata_json(raw_text: str) -> dict[str, dict[str, Any]]:
    """Parse output batch -> dict {chunk_id: validated_metadata}.

    Chấp nhận cả hai dạng output: {"results": [...]} hoặc một mảng [...] trần.
    Mỗi phần tử phải có 'chunk_id'; phần tử thiếu chunk_id hoặc lỗi schema bị bỏ qua
    (pipeline sẽ tự fallback per-chunk cho các chunk_id còn thiếu).
    """
    text = strip_json_fences(raw_text)

    payload: Any = None
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        try:
            payload = json.loads(_repair_json(text))
        except json.JSONDecodeError as exc:
            raise json.JSONDecodeError(
                f"Không thể parse JSON batch kể cả sau khi sửa: {exc.msg}",
                exc.doc,
                exc.pos,
            ) from exc

    if isinstance(payload, dict):
        items = payload.get("results")
        if items is None and "chunk_id" in payload:
            items = [payload]
    elif isinstance(payload, list):
        items = payload
    else:
        items = None

    if not isinstance(items, list):
        raise ValueError("Batch output không chứa mảng 'results'.")

    results: dict[str, dict[str, Any]] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        chunk_id = str(item.get("chunk_id") or "").strip()
        if not chunk_id:
            continue
        try:
            results[chunk_id] = validate_metadata_payload(item)
        except Exception:
            continue
    return results


def _normalize_string_list(values: Any) -> list[str]:
    if not isinstance(values, list):
        return []
    items = [str(value).strip() for value in values if str(value).strip()]
    return _ordered_unique(items)


def validate_metadata_payload(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("LLM output is not a JSON object.")

    summary = str(payload.get("summary") or "").strip()
    main_topic = str(payload.get("main_topic") or "").strip()
    keywords = _normalize_string_list(payload.get("keywords"))
    question_types_supported = _normalize_string_list(payload.get("question_types_supported"))

    entities: list[dict[str, str]] = []
    for item in payload.get("entities", []) or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        type_name = str(item.get("type") or "").strip()
        if not name:
            continue
        # Lọc entity generic / danh từ vai trò pháp lý (vd "company", "borrower").
        # Chỉ giữ named entity có ý nghĩa phân biệt để không làm ngập bucket retrieval.
        if is_generic_entity(name):
            continue
        normalized_type = normalize_text(type_name).replace(" ", "_")
        if not normalized_type:
            normalized_type = "other"
        entities.append({"name": name, "type": normalized_type})
    entities = _dedupe_entities(entities)

    relations: list[dict[str, str]] = []
    for item in payload.get("relations", []) or []:
        parsed = parse_relation(item)
        if parsed.classification not in {"valid_relation", "alternate_format_relation"}:
            continue
        source = parsed.source
        relation = normalize_relation_predicate(parsed.relation)
        target = parsed.target
        evidence = parsed.evidence
        # Lọc quan hệ có đầu/cuối là entity generic (giữ consistency với entity filter).
        if is_generic_entity(source) or is_generic_entity(target):
            continue
        relations.append(
            {
                "source": source,
                "relation": relation,
                "target": target,
                "evidence": shorten_text(evidence, 220),
            }
        )
    relations = _dedupe_relations(relations)

    if not main_topic:
        if entities:
            main_topic = entities[0]["name"]
        elif keywords:
            main_topic = keywords[0]

    return {
        "summary": summary,
        "main_topic": main_topic,
        "keywords": keywords,
        "entities": entities,
        "relations": relations,
        "question_types_supported": [
            normalize_text(value).replace(" ", "_") or "other"
            for value in question_types_supported
        ]
        or ["other"],
    }


def _dedupe_entities(entities: list[dict[str, str]]) -> list[dict[str, str]]:
    seen: set[tuple[str, str]] = set()
    deduped: list[dict[str, str]] = []
    for entity in entities:
        key = (normalize_text(entity["name"]), entity["type"].lower())
        if key in seen:
            continue
        seen.add(key)
        deduped.append(entity)
    return deduped


def _dedupe_relations(relations: list[dict[str, str]]) -> list[dict[str, str]]:
    seen: set[tuple[str, str, str]] = set()
    deduped: list[dict[str, str]] = []
    for relation in relations:
        key = (
            normalize_text(relation["source"]),
            normalize_text(relation["relation"]),
            normalize_text(relation["target"]),
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(relation)
    return deduped


@runtime_checkable
class LLMClient(Protocol):
    backend: str
    model: str
    batch_size: int

    def generate_metadata(self, chunk: dict[str, Any], retry_reason: str | None = None) -> str:
        ...

    def generate_metadata_batch(self, chunks: list[dict[str, Any]], retry_reason: str | None = None) -> str:
        ...


@dataclass(slots=True)
class MockLLMClient:
    model: str = "gpt-4o-mini"
    backend: str = "mock"
    batch_size: int = 1

    def generate_metadata(self, chunk: dict[str, Any], retry_reason: str | None = None) -> str:
        payload = _build_mock_metadata(chunk)
        return json.dumps(payload, ensure_ascii=False, indent=2)

    def generate_metadata_batch(self, chunks: list[dict[str, Any]], retry_reason: str | None = None) -> str:
        results = []
        for chunk in chunks:
            payload = _build_mock_metadata(chunk)
            payload["chunk_id"] = str(chunk.get("chunk_id") or "").strip()
            results.append(payload)
        return json.dumps({"results": results}, ensure_ascii=False, indent=2)


@dataclass(slots=True)
class OpenAILLMClient:
    client: Any
    model: str
    max_output_tokens: int = 700
    max_batch_output_tokens: int = 0
    batch_output_tokens_per_chunk: int = 700
    temperature: float = 0.0
    backend: str = "real_llm"
    batch_size: int = 1
    gleaning_rounds: int = 0
    fallback_models: tuple[str, ...] = ()

    @property
    def responses(self) -> Any:
        return self.client.responses

    def _model_chain(self) -> list[str]:
        """model chính + fallback_models (cùng backend), dedupe giữ thứ tự."""
        chain: list[str] = [self.model] if self.model else []
        chain.extend(str(m).strip() for m in self.fallback_models if str(m).strip())
        seen: set[str] = set()
        ordered: list[str] = []
        for name in chain:
            if name and name not in seen:
                seen.add(name)
                ordered.append(name)
        return ordered

    def generate_metadata(self, chunk: dict[str, Any], retry_reason: str | None = None) -> str:
        raw, _model_used, _err = create_with_fallback(
            self.client,
            models=self._model_chain(),
            label="Metadata",
            require_nonempty=True,
            instructions=build_metadata_instructions(chunk, retry_reason=retry_reason),
            input=build_metadata_user_input(chunk),
            max_output_tokens=self.max_output_tokens,
            temperature=self.temperature,
            text={
                "format": {
                    "type": "json_schema",
                    "name": "chunk_metadata",
                    "description": "Extract metadata from a single document chunk.",
                    "schema": metadata_json_schema(),
                    "strict": True,
                }
            },
        )
        return str(raw).strip()

    def generate_metadata_batch(self, chunks: list[dict[str, Any]], retry_reason: str | None = None) -> str:
        # Output budget tỉ lệ theo số chunk; mỗi chunk cần đủ chỗ cho JSON metadata.
        estimated_tokens = self.batch_output_tokens_per_chunk * len(chunks) + 512
        batch_tokens = max(self.max_output_tokens, estimated_tokens)
        if self.max_batch_output_tokens > 0:
            batch_tokens = min(batch_tokens, self.max_batch_output_tokens)
        chain = self._model_chain()
        raw, model_used, _err = create_with_fallback(
            self.client,
            models=chain,
            label="Metadata-batch",
            require_nonempty=True,
            instructions=build_batch_metadata_instructions(len(chunks), retry_reason=retry_reason),
            input=build_batch_metadata_user_input(chunks),
            max_output_tokens=batch_tokens,
            temperature=self.temperature,
            text={
                "format": {
                    "type": "json_schema",
                    "name": "chunk_metadata_batch",
                    "description": "Extract metadata for a batch of document chunks.",
                    "schema": batch_metadata_json_schema(),
                    "strict": True,
                }
            },
        )
        raw = str(raw).strip()

        # GraphRAG gleanings: gọi thêm vòng để bắt entity/relation bị sót ở pass 1.
        # Mỗi vòng đưa lại chunk + metadata đã có, yêu cầu merge thêm cái thiếu. Nếu một
        # vòng lỗi (parse/API), giữ kết quả vòng trước (gleaning là tăng cường, không bắt buộc).
        # Gleaning bám theo model đã thành công ở pass chính (nếu có) để nhất quán.
        gleaning_chain = [model_used, *[m for m in chain if m != model_used]] if model_used else chain
        for _ in range(max(0, self.gleaning_rounds)):
            try:
                prior = parse_batch_metadata_json(raw)
            except Exception:
                break
            if not prior:
                break
            g_raw, _gm, _ge = create_with_fallback(
                self.client,
                models=gleaning_chain,
                label="Metadata-gleaning",
                require_nonempty=True,
                instructions=build_gleaning_instructions(len(chunks)),
                input=build_gleaning_user_input(chunks, prior),
                max_output_tokens=batch_tokens,
                temperature=self.temperature,
                text={
                    "format": {
                        "type": "json_schema",
                        "name": "chunk_metadata_batch",
                        "description": "Gleaning pass: merge missed entities/relations.",
                        "schema": batch_metadata_json_schema(),
                        "strict": True,
                    }
                },
            )
            g_raw = str(g_raw or "").strip()
            if not g_raw:
                break
            try:
                parse_batch_metadata_json(g_raw)  # validate trước khi nhận
                raw = g_raw
            except Exception:
                break
        return raw


@dataclass(slots=True)
class OllamaLLMClient:
    model: str
    base_url: str = "http://localhost:11434"
    max_output_tokens: int = 700
    max_batch_output_tokens: int = 0
    batch_output_tokens_per_chunk: int = 700
    temperature: float = 0.0
    backend: str = "ollama"
    batch_size: int = 1

    def _chat(self, system: str, user: str, schema: dict[str, Any], num_predict: int) -> str:
        import urllib.request
        import urllib.error

        url = f"{self.base_url}/api/chat"
        headers = {"Content-Type": "application/json"}
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_predict": num_predict,
            },
            "format": schema,
        }

        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")

        try:
            with urllib.request.urlopen(req, timeout=180) as response:
                resp_data = json.loads(response.read().decode("utf-8"))
                return str(resp_data.get("message", {}).get("content", "")).strip()
        except urllib.error.HTTPError as e:
            if e.code == 400:
                payload["format"] = "json"
                data = json.dumps(payload).encode("utf-8")
                req = urllib.request.Request(url, data=data, headers=headers, method="POST")
                try:
                    with urllib.request.urlopen(req, timeout=180) as response:
                        resp_data = json.loads(response.read().decode("utf-8"))
                        return str(resp_data.get("message", {}).get("content", "")).strip()
                except Exception as inner_e:
                    raise RuntimeError(f"Ollama API request failed: {inner_e}") from inner_e
            raise RuntimeError(f"Ollama API request failed with status {e.code}: {e.read().decode('utf-8', errors='ignore')}") from e
        except Exception as e:
            raise RuntimeError(f"Ollama API request failed: {e}") from e

    def generate_metadata(self, chunk: dict[str, Any], retry_reason: str | None = None) -> str:
        return self._chat(
            system=build_metadata_instructions(chunk, retry_reason=retry_reason),
            user=build_metadata_user_input(chunk),
            schema=metadata_json_schema(),
            num_predict=self.max_output_tokens,
        )

    def generate_metadata_batch(self, chunks: list[dict[str, Any]], retry_reason: str | None = None) -> str:
        estimated_tokens = self.batch_output_tokens_per_chunk * len(chunks) + 512
        batch_tokens = max(self.max_output_tokens, estimated_tokens)
        if self.max_batch_output_tokens > 0:
            batch_tokens = min(batch_tokens, self.max_batch_output_tokens)
        return self._chat(
            system=build_batch_metadata_instructions(len(chunks), retry_reason=retry_reason),
            user=build_batch_metadata_user_input(chunks),
            schema=batch_metadata_json_schema(),
            num_predict=batch_tokens,
        )


def resolve_llm_runtime(config: dict[str, Any] | None = None) -> dict[str, Any]:
    load_project_env()
    config = dict(DEFAULT_LLM_CONFIG if config is None else {**DEFAULT_LLM_CONFIG, **config})
    requested_backend = str(config.get("backend", "mock")).strip().lower() or "mock"
    model = str(config.get("model") or "").strip() or openai_model()
    max_output_tokens = int(config.get("max_output_tokens", DEFAULT_LLM_CONFIG["max_output_tokens"]))
    temperature = float(config.get("temperature", DEFAULT_LLM_CONFIG["temperature"]))
    fallback_reason = ""

    if requested_backend in {"mock", "offline"}:
        client: LLMClient = MockLLMClient(model=model)
        return {
            "client": client,
            "requested_backend": requested_backend,
            "backend": "mock",
            "model": model,
            "fallback_reason": "",
            "max_output_tokens": max_output_tokens,
            "temperature": temperature,
        }

    if requested_backend == "ollama":
        from ..common.env import get_env
        ollama_base_url = get_env("OLLAMA_BASE_URL", get_env("OLLAMA_HOST", "http://localhost:11434"))
        if ollama_base_url.endswith("/"):
            ollama_base_url = ollama_base_url[:-1]
        
        client = OllamaLLMClient(
            model=model,
            base_url=ollama_base_url,
            max_output_tokens=max_output_tokens,
            max_batch_output_tokens=int(config.get("max_batch_output_tokens", 0)),
            batch_output_tokens_per_chunk=int(config.get("batch_output_tokens_per_chunk", DEFAULT_LLM_CONFIG["batch_output_tokens_per_chunk"])),
            temperature=temperature,
            batch_size=resolve_batch_size("ollama", config),
        )
        return {
            "client": client,
            "requested_backend": requested_backend,
            "backend": "ollama",
            "model": model,
            "fallback_reason": "",
            "max_output_tokens": max_output_tokens,
            "temperature": temperature,
        }

    if requested_backend in {"openai", "real_llm", "real", "vertex", "vertex_ai", "vertex-ai", "deepseek", "openrouter", "gemini", "vilao"}:
        from ..common.llm_service import openai_client

        if requested_backend in {"vertex", "vertex_ai", "vertex-ai"}:
            effective_b = "vertex"
        elif requested_backend == "deepseek":
            effective_b = "deepseek"
        elif requested_backend == "openrouter":
            effective_b = "openrouter"
        elif requested_backend == "gemini":
            effective_b = "gemini"
        elif requested_backend == "vilao":
            effective_b = "vilao"
        else:
            effective_b = "openai"

        api_client = openai_client(backend_override=effective_b)
        if api_client is None:
            fallback_reason = (
                "vertex_client_unavailable" if effective_b == "vertex"
                else "deepseek_client_unavailable" if effective_b == "deepseek"
                else "openrouter_client_unavailable" if effective_b == "openrouter"
                else "gemini_client_unavailable" if effective_b == "gemini"
                else "vilao_client_unavailable" if effective_b == "vilao"
                else "openai_client_unavailable"
            )
            client = MockLLMClient(model=model)
            return {
                "client": client,
                "requested_backend": requested_backend,
                "backend": "mock",
                "model": model,
                "fallback_reason": fallback_reason,
                "max_output_tokens": max_output_tokens,
                "temperature": temperature,
            }
        client = OpenAILLMClient(
            client=api_client,
            model=model,
            max_output_tokens=max_output_tokens,
            max_batch_output_tokens=int(config.get("max_batch_output_tokens", 0)),
            batch_output_tokens_per_chunk=int(config.get("batch_output_tokens_per_chunk", DEFAULT_LLM_CONFIG["batch_output_tokens_per_chunk"])),
            temperature=temperature,
            backend="vertex" if effective_b == "vertex" else "deepseek" if effective_b == "deepseek" else "openrouter" if effective_b == "openrouter" else "gemini" if effective_b == "gemini" else "vilao" if effective_b == "vilao" else "real_llm",
            batch_size=resolve_batch_size(effective_b, config),
            gleaning_rounds=int(config.get("gleaning_rounds", 0)),
            fallback_models=tuple(config.get("fallback_models", []) or []),
        )
        return {
            "client": client,
            "requested_backend": requested_backend,
            "backend": "vertex" if effective_b == "vertex" else "deepseek" if effective_b == "deepseek" else "openrouter" if effective_b == "openrouter" else "gemini" if effective_b == "gemini" else "vilao" if effective_b == "vilao" else "real_llm",
            "model": model,
            "fallback_reason": "",
            "max_output_tokens": max_output_tokens,
            "temperature": temperature,
        }

    fallback_reason = f"unsupported_backend:{requested_backend}"
    client = MockLLMClient(model=model)
    return {
        "client": client,
        "requested_backend": requested_backend,
        "backend": "mock",
        "model": model,
        "fallback_reason": fallback_reason,
        "max_output_tokens": max_output_tokens,
        "temperature": temperature,
    }
