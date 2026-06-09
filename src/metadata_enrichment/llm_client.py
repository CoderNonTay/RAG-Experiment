from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from ..common.env import load_project_env
from ..common.openai_service import openai_model
from ..common.tokenizer import normalize_text, tokenize
from ..common.utils import load_json, project_root, shorten_text
from .entity_extractor import entity_type, extract_entities
from .relation_utils import normalize_relation_predicate, parse_relation


DEFAULT_LLM_CONFIG: dict[str, Any] = {
    "backend": "mock",
    "model": "gpt-4o-mini",
    "max_chunks": 20,
    "retry_on_parse_error": True,
    "temperature": 0.0,
    "max_output_tokens": 700,
}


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
ALLOWED_ENTITY_TYPES = [
    "method",
    "concept",
    "metric",
    "dataset",
    "module",
    "process",
    "component",
    "problem",
    "other",
]
ALLOWED_RELATIONS = [
    "uses",
    "builds",
    "extracts",
    "retrieves",
    "generates",
    "evaluates",
    "measures",
    "improves",
    "addresses",
    "depends_on",
    "contains",
    "compares_with",
    "compresses",
    "routes_to",
    "fallback_to",
    "summarizes",
    "clusters",
    "other",
]
ALLOWED_QUESTION_TYPES = [
    "definition",
    "method_explanation",
    "comparison",
    "evaluation",
    "data_processing",
    "global_query",
    "failure_analysis",
    "other",
]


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
        config["temperature"] = float(config.get("temperature", DEFAULT_LLM_CONFIG["temperature"]))
    except (TypeError, ValueError):
        config["temperature"] = DEFAULT_LLM_CONFIG["temperature"]
    config["retry_on_parse_error"] = bool(config.get("retry_on_parse_error", DEFAULT_LLM_CONFIG["retry_on_parse_error"]))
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
                "relation": relation_verb if relation_verb in ALLOWED_RELATIONS else "other",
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
                        "type": {"type": "string", "enum": ALLOWED_ENTITY_TYPES},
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
                        "relation": {"type": "string", "enum": ALLOWED_RELATIONS},
                        "target": {"type": "string"},
                        "evidence": {"type": "string"},
                    },
                    "required": ["source", "relation", "target", "evidence"],
                },
            },
            "question_types_supported": {
                "type": "array",
                "items": {"type": "string", "enum": ALLOWED_QUESTION_TYPES},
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

    return (
        "You extract metadata from a single chunk of an academic RAG paper.\n"
        "Rules:\n"
        "1. Use only the provided chunk text and its own headings. Do not invent outside facts.\n"
        "2. Do not rewrite or modify the original chunk text.\n"
        "3. Output valid JSON only, matching the supplied schema, with no markdown or extra keys.\n"
        "4. Extract relations only when they are explicitly supported by the chunk.\n"
        "5. Prefer relation source and target names that exactly match names in the entities array.\n"
        "6. Avoid vague endpoints such as 'this paper', 'this study', 'the method', 'the system', or 'our framework' when a named entity exists.\n"
        "7. If a named method exists, use its name, for example LightRAG, GraphRAG, CRAG, Self-RAG, RAPTOR, or RAGAS.\n"
        "8. Every relation must include a short evidence phrase grounded in the chunk.\n"
        "9. Extract 1-5 high-confidence relations when the chunk contains at least two meaningful related entities.\n"
        "10. If no clear relation exists, return an empty relations array.\n"
        "- Keep summaries and values concise and grounded in the chunk.\n"
        "- Prefer retrieval-useful entities: methods, concepts, metrics, datasets, modules, processes, components, and problems.\n"
        "- Do not extract authors, collaborators, citation strings, bibliography entries, or publication years as entities.\n"
        f"{retry_block}"
    )


def build_metadata_user_input(chunk: dict[str, Any]) -> str:
    payload = {
        "chunk_id": str(chunk.get("chunk_id") or "").strip(),
        "doc_id": str(chunk.get("doc_id") or "").strip(),
        "doc_title": str(chunk.get("doc_title") or chunk.get("title") or "").strip(),
        "section_title": str(chunk.get("section_title") or "").strip(),
        "source_file": str(chunk.get("source_file") or "").strip(),
        "text": str(chunk.get("text") or "").strip(),
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def strip_json_fences(raw_text: str) -> str:
    text = (raw_text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def parse_metadata_json(raw_text: str) -> dict[str, Any]:
    text = strip_json_fences(raw_text)
    payload = json.loads(text)
    return validate_metadata_payload(payload)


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
        normalized_type = normalize_text(type_name).replace(" ", "_")
        if normalized_type not in ALLOWED_ENTITY_TYPES:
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
        if relation not in ALLOWED_RELATIONS:
            relation = "other"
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
            value if value in ALLOWED_QUESTION_TYPES else "other"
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

    def generate_metadata(self, chunk: dict[str, Any], retry_reason: str | None = None) -> str:
        ...


@dataclass(slots=True)
class MockLLMClient:
    model: str = "gpt-4o-mini"
    backend: str = "mock"

    def generate_metadata(self, chunk: dict[str, Any], retry_reason: str | None = None) -> str:
        payload = _build_mock_metadata(chunk)
        return json.dumps(payload, ensure_ascii=False, indent=2)


@dataclass(slots=True)
class OpenAILLMClient:
    client: Any
    model: str
    max_output_tokens: int = 700
    temperature: float = 0.0
    backend: str = "real_llm"

    def generate_metadata(self, chunk: dict[str, Any], retry_reason: str | None = None) -> str:
        response = self.client.responses.create(
            model=self.model,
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
        raw = getattr(response, "output_text", "") or ""
        return str(raw).strip()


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

    if requested_backend in {"openai", "real_llm", "real"}:
        from ..common.openai_service import openai_client

        api_client = openai_client()
        if api_client is None:
            fallback_reason = "openai_client_unavailable"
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
            temperature=temperature,
        )
        return {
            "client": client,
            "requested_backend": requested_backend,
            "backend": "real_llm",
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
