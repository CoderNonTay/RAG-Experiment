from __future__ import annotations

import re
from typing import Any

from .env import get_env, load_project_env
from .tokenizer import normalize_text, tokenize
from .utils import shorten_text


DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_RETRIEVAL_SCORE_THRESHOLD = 0.25
EVIDENCE_SNIPPET_LIMIT = 220
MAX_EVIDENCE_ITEMS = 3

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def openai_api_key() -> str:
    return get_env("OPENAI_API_KEY", "")


def openai_model() -> str:
    model = get_env("OPENAI_MODEL", DEFAULT_MODEL)
    return model or DEFAULT_MODEL


def openai_chat_model() -> str:
    return openai_model()


def openai_embedding_model() -> str:
    model = get_env("OPENAI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    return model or DEFAULT_EMBEDDING_MODEL


def retrieval_score_threshold() -> float:
    raw = get_env("RAG_RETRIEVAL_SCORE_THRESHOLD", str(DEFAULT_RETRIEVAL_SCORE_THRESHOLD))
    try:
        return max(0.0, float(raw))
    except ValueError:
        return DEFAULT_RETRIEVAL_SCORE_THRESHOLD


def openai_max_output_tokens() -> int:
    raw = get_env("OPENAI_MAX_OUTPUT_TOKENS", "400")
    try:
        value = int(raw)
    except ValueError:
        return 400
    return max(64, value)


def openai_ready() -> bool:
    load_project_env()
    return bool(openai_api_key())


def openai_client():
    load_project_env()
    key = openai_api_key()
    if not key:
        return None

    try:
        from openai import OpenAI
    except Exception:
        return None

    return OpenAI(api_key=key)


def _build_context_block(result: dict[str, Any]) -> str:
    chunks = result.get("retrieved_chunks", []) or []
    lines: list[str] = []
    for row in chunks:
        title = row.get("title") or row.get("doc_title") or row.get("doc_id", "")
        chunk_id = row.get("chunk_id", "")
        text = row.get("text", "")
        lines.append(f"[{chunk_id}] {title}\n{text}".strip())

    selected_topics = result.get("selected_topics") or []
    if selected_topics:
        lines.append("Topic summaries:")
        for topic in selected_topics:
            label = topic.get("label", "")
            summary = topic.get("summary", "")
            related_entities = ", ".join(_display_values(topic.get("related_entities", []) or []))
            lines.append(f"- {label}: {summary} (related: {related_entities})")

    context = "\n\n".join(line for line in lines if line)
    return context[:6000]


def retrieval_assessment(query: str, result: dict[str, Any]) -> dict[str, Any]:
    retrieved_chunks = result.get("retrieved_chunks", []) or []
    scores: list[float] = []
    top_chunk: dict[str, Any] | None = None

    for row in retrieved_chunks:
        try:
            score = float(row.get("score", 0.0) or 0.0)
        except (TypeError, ValueError):
            score = 0.0
        scores.append(score)
        if top_chunk is None or score > float(top_chunk.get("score", 0.0) or 0.0):
            top_chunk = row

    top_score = max(scores) if scores else 0.0
    threshold = retrieval_score_threshold()
    quality = result.get("retrieval_quality") or {}
    normalized_query = normalize_text(query)
    broad_query = quality.get("query_scope") == "global" or any(
        hint in normalized_query
        for hint in (
            "cac phuong phap",
            "nhieu phuong phap",
            "so sanh",
            "tong quan",
            "toan cuc",
            "compare",
            "comparison",
            "global",
            "methods",
            "overview",
        )
    )
    doc_ids = {
        str(row.get("doc_id") or row.get("doc_title") or row.get("title") or "")
        for row in retrieved_chunks
        if str(row.get("doc_id") or row.get("doc_title") or row.get("title") or "")
    }
    document_count = int(quality.get("document_count", len(doc_ids)) or 0)
    method_count = int(quality.get("method_count", 0) or 0)
    coverage_score = float(quality.get("coverage_score", 0.0) or 0.0)
    if not quality:
        target = 3 if broad_query else 1
        document_coverage = min(1.0, document_count / target)
        method_coverage = min(1.0, method_count / target) if broad_query else 1.0
        coverage_score = (document_coverage + method_coverage) / 2

    score_strength = min(1.0, top_score / max(threshold * 2, 0.5))
    evidence_strength = min(1.0, len(retrieved_chunks) / (3 if broad_query else 2))
    if broad_query:
        confidence_score = (
            0.4 * score_strength
            + 0.4 * coverage_score
            + 0.2 * evidence_strength
        )
    else:
        confidence_score = 0.65 * score_strength + 0.35 * evidence_strength

    if confidence_score >= 0.78:
        confidence_label = "high"
    elif confidence_score >= 0.55:
        confidence_label = "medium"
    else:
        confidence_label = "low"
    if top_score < threshold and confidence_label == "high":
        confidence_label = "medium"
    if broad_query and (document_count < 3 or method_count < 3):
        confidence_label = "low" if document_count < 2 or method_count < 2 else "medium"
    uncertain = confidence_label != "high"

    reasons: list[str] = []
    if top_score < threshold:
        reasons.append("top retrieval score is below threshold")
    if broad_query and document_count < 3:
        reasons.append(f"global query covers only {document_count} documents")
    if broad_query and method_count < 3:
        reasons.append(f"comparison covers only {method_count} methods")
    if not retrieved_chunks:
        reasons.append("no evidence chunks were retrieved")
    if not reasons:
        reasons.append("relevance and coverage requirements are satisfied")

    return {
        "top_score": round(top_score, 6),
        "threshold": round(threshold, 6),
        "uncertain": uncertain,
        "confidence_label": confidence_label,
        "confidence_score": round(confidence_score, 6),
        "query_scope": quality.get("query_scope", "global" if broad_query else "local"),
        "query_intent": quality.get("query_intent", "comparison" if broad_query else "local"),
        "coverage_score": round(coverage_score, 6),
        "document_count": document_count,
        "method_count": method_count,
        "covered_methods": quality.get("covered_methods", []),
        "reasons": reasons,
        "top_chunk_id": (top_chunk or {}).get("chunk_id", ""),
        "top_chunk_title": (
            (top_chunk or {}).get("title")
            or (top_chunk or {}).get("doc_title")
            or (top_chunk or {}).get("doc_id", "")
        ),
    }


def _best_evidence_snippet(query: str, text: str) -> str:
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return ""

    query_tokens = set(tokenize(query))
    sentences = [sentence.strip() for sentence in _SENTENCE_SPLIT_RE.split(cleaned) if sentence.strip()]
    if not sentences:
        return shorten_text(cleaned, EVIDENCE_SNIPPET_LIMIT)

    best_sentence = sentences[0]
    best_overlap = -1
    best_length = len(best_sentence)

    for sentence in sentences:
        sentence_tokens = set(tokenize(sentence))
        overlap = len(sentence_tokens & query_tokens)
        sentence_length = len(sentence)
        if overlap > best_overlap or (overlap == best_overlap and sentence_length < best_length):
            best_sentence = sentence
            best_overlap = overlap
            best_length = sentence_length

    if best_overlap <= 0:
        best_sentence = sentences[0]

    return shorten_text(best_sentence, EVIDENCE_SNIPPET_LIMIT)


def build_evidence_items(query: str, result: dict[str, Any], limit: int = MAX_EVIDENCE_ITEMS) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    seen_chunk_ids: set[str] = set()

    for row in result.get("retrieved_chunks", []) or []:
        chunk_id = str(row.get("chunk_id", "")).strip()
        if not chunk_id or chunk_id in seen_chunk_ids:
            continue

        snippet = _best_evidence_snippet(query, str(row.get("text", "")))
        if not snippet:
            continue

        try:
            score = round(float(row.get("score", 0.0) or 0.0), 6)
        except (TypeError, ValueError):
            score = 0.0

        candidates.append(
            {
                "chunk_id": chunk_id,
                "title": row.get("title") or row.get("doc_title") or row.get("doc_id", ""),
                "doc_id": row.get("doc_id") or row.get("doc_title") or row.get("title", ""),
                "matched_methods": list(row.get("matched_methods", []) or []),
                "snippet": snippet,
                "score": score,
            }
        )
        seen_chunk_ids.add(chunk_id)

    items: list[dict[str, Any]] = []
    seen_docs: set[str] = set()
    seen_methods: set[str] = set()
    remaining = list(candidates)
    while remaining and len(items) < limit:
        best_index = 0
        best_utility = float("-inf")
        for index, item in enumerate(remaining):
            doc_id = str(item.get("doc_id") or "")
            methods = {normalize_text(str(name)) for name in item.get("matched_methods", []) or []}
            utility = float(item.get("score", 0.0) or 0.0)
            if doc_id and doc_id not in seen_docs:
                utility += 0.08
            utility += min(0.12, len(methods - seen_methods) * 0.06)
            if utility > best_utility:
                best_index = index
                best_utility = utility
        chosen = remaining.pop(best_index)
        items.append(chosen)
        doc_id = str(chosen.get("doc_id") or "")
        if doc_id:
            seen_docs.add(doc_id)
        seen_methods.update(
            normalize_text(str(name))
            for name in chosen.get("matched_methods", []) or []
        )
    return items


def _format_evidence_block(evidence_items: list[dict[str, Any]]) -> str:
    if not evidence_items:
        return "- No strong evidence was retrieved."

    lines = []
    for item in evidence_items:
        title = item.get("title", "")
        chunk_id = item.get("chunk_id", "")
        snippet = item.get("snippet", "")
        lines.append(f"- [{chunk_id}] {title}: {snippet}")
    return "\n".join(lines)


def _display_values(values: Any) -> list[str]:
    if not isinstance(values, list):
        values = [values]
    display: list[str] = []
    seen: set[str] = set()
    for value in values:
        if isinstance(value, dict):
            text = (
                value.get("name")
                or value.get("label")
                or value.get("entity_id")
                or value.get("id")
                or ""
            )
        else:
            text = value
        cleaned = str(text or "").strip()
        key = cleaned.casefold()
        if cleaned and key not in seen:
            display.append(cleaned)
            seen.add(key)
    return display


def build_answer_prompt(
    query: str,
    result: dict[str, Any],
    assessment: dict[str, Any] | None = None,
    evidence_items: list[dict[str, Any]] | None = None,
) -> str:
    rag_type = result.get("rag_type", "RAG")
    mode = result.get("mode", "auto")
    detected_entities = ", ".join(_display_values(result.get("detected_entities", []) or []))
    chunk_ids = ", ".join(
        str(row.get("chunk_id", "") or "")
        for row in result.get("retrieved_chunks", []) or []
    )
    context = _build_context_block(result)
    assessment = assessment or retrieval_assessment(query, result)
    evidence_items = evidence_items or build_evidence_items(query, result)
    evidence_block = _format_evidence_block(evidence_items)
    covered_methods = ", ".join(assessment.get("covered_methods", []) or [])
    assessment_reasons = "; ".join(assessment.get("reasons", []) or [])

    return (
        "You are a careful assistant for an educational RAG lab.\n"
        "Answer in Vietnamese using only the retrieved context and evidence below.\n"
        "Confidence measures both relevance and coverage; a high chunk score alone is not sufficient.\n"
        "If confidence is low or medium, explicitly state the evidence limitation and avoid overclaiming.\n"
        "For a global or comparison question, compare multiple named methods. Do not replace the requested comparison with a generic definition of RAG.\n"
        "If fewer than three methods are covered for a broad comparison, say that the retrieved evidence is insufficient for a complete comparison.\n"
        "Keep the answer concise, factual, and readable.\n"
        "When helpful, cite chunk ids inline in square brackets like [chunk_01].\n"
        "At the end, add a short section named 'Bằng chứng' with 1-3 bullet points from the evidence snippets.\n\n"
        f"Retrieval confidence: {assessment['confidence_label']}\n"
        f"Calibrated confidence score: {assessment['confidence_score']:.4f}\n"
        f"Top retrieval score: {assessment['top_score']:.4f}\n"
        f"Retrieval threshold: {assessment['threshold']:.4f}\n"
        f"Query scope: {assessment['query_scope']}\n"
        f"Query intent: {assessment['query_intent']}\n"
        f"Coverage score: {assessment['coverage_score']:.4f}\n"
        f"Coverage: {assessment['method_count']} methods across {assessment['document_count']} documents\n"
        f"Covered methods: {covered_methods or 'none'}\n"
        f"Assessment reasons: {assessment_reasons or 'none'}\n"
        f"Top chunk: {assessment['top_chunk_id'] or 'none'}\n\n"
        f"RAG system: {rag_type}\n"
        f"Retrieval mode: {mode}\n"
        f"Detected entities: {detected_entities or 'none'}\n"
        f"Retrieved chunk ids: {chunk_ids or 'none'}\n\n"
        f"Evidence snippets:\n{evidence_block}\n\n"
        f"Question: {query}\n\n"
        f"Context:\n{context}\n\n"
        "Answer:"
    )


def generate_openai_answer(query: str, result: dict[str, Any]) -> dict[str, Any]:
    load_project_env()
    assessment = retrieval_assessment(query, result)
    evidence_items = build_evidence_items(query, result)
    key = openai_api_key()
    if not key:
        return {
            "available": False,
            "answer": "",
            "model": openai_model(),
            "error": "OPENAI_API_KEY is not set.",
            "retrieval_assessment": assessment,
            "evidence": evidence_items,
        }

    client = openai_client()
    if client is None:  # pragma: no cover - runtime dependency guard
        return {
            "available": False,
            "answer": "",
            "model": openai_model(),
            "error": "OpenAI SDK is not available.",
            "retrieval_assessment": assessment,
            "evidence": evidence_items,
        }

    prompt = build_answer_prompt(query, result, assessment=assessment, evidence_items=evidence_items)

    try:
        response = client.responses.create(
            model=openai_chat_model(),
            input=prompt,
            max_output_tokens=openai_max_output_tokens(),
        )
        answer = getattr(response, "output_text", "") or ""
        answer = answer.strip()
        return {
            "available": True,
            "answer": answer,
            "model": openai_chat_model(),
            "error": "",
            "retrieval_assessment": assessment,
            "evidence": evidence_items,
        }
    except Exception as exc:  # pragma: no cover - runtime/network guard
        return {
            "available": False,
            "answer": "",
            "model": openai_chat_model(),
            "error": str(exc),
            "retrieval_assessment": assessment,
            "evidence": evidence_items,
        }


def embed_texts(texts: list[str], model: str | None = None) -> list[list[float]]:
    load_project_env()
    client = openai_client()
    if client is None:
        raise RuntimeError("OPENAI_API_KEY is not set or OpenAI SDK is unavailable.")

    response = client.embeddings.create(
        model=model or openai_embedding_model(),
        input=texts,
        encoding_format="float",
    )
    return [item.embedding for item in response.data]
