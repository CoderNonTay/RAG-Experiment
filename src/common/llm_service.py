from __future__ import annotations

import json
import re
from typing import Any

from .env import get_env, load_project_env
from .tokenizer import normalize_text, tokenize
from .utils import load_json, project_root, shorten_text


DEFAULT_MODEL = "ts/deepseek-v4-flash"
DEFAULT_EMBEDDING_MODEL = ""
DEFAULT_RETRIEVAL_SCORE_THRESHOLD = 0.25
EVIDENCE_SNIPPET_LIMIT = 220
MAX_EVIDENCE_ITEMS = 3


def _llm_config() -> dict[str, Any]:
    cfg = load_json(project_root() / "config" / "llm_config.json", default={}) or {}
    return cfg if isinstance(cfg, dict) else {}


def vilao_model() -> str:
    cfg = _llm_config()
    models = cfg.get("models")
    if isinstance(models, list) and models:
        return str(models[0]).strip() or DEFAULT_MODEL
    return str(cfg.get("model") or get_env("VILAO_MODEL", DEFAULT_MODEL)).strip() or DEFAULT_MODEL


def vilao_max_output_tokens() -> int:
    raw = _llm_config().get("max_output_tokens", get_env("VILAO_MAX_OUTPUT_TOKENS", "1000"))
    try:
        return max(64, int(raw))
    except (TypeError, ValueError):
        return 1000


def fallback_model_chain(primary: str | None = None) -> list[str]:
    """Chuỗi model để thử: model chính (models[0] hoặc `primary`) + fallback_models.

    Đọc fallback_models từ config/llm_config.json. Dedupe giữ thứ tự. Tất cả chạy
    CÙNG backend với model chính (theo thiết kế đã chốt), nên dùng chung 1 client.
    """
    cfg = _llm_config()
    chain: list[str] = []
    head = str(primary or "").strip() or vilao_model()
    if head:
        chain.append(head)
    raw_fallback = cfg.get("fallback_models")
    if isinstance(raw_fallback, list):
        for m in raw_fallback:
            name = str(m).strip()
            if name:
                chain.append(name)
    # Dedupe giữ thứ tự xuất hiện.
    seen: set[str] = set()
    ordered: list[str] = []
    for name in chain:
        if name in seen:
            continue
        seen.add(name)
        ordered.append(name)
    return ordered


def _fallback_timing() -> tuple[int, int]:
    """(attempts_per_model, wait_seconds) đọc từ config, mặc định (2, 30)."""
    cfg = _llm_config()
    try:
        attempts = max(1, int(cfg.get("fallback_attempts_per_model", 2)))
    except (TypeError, ValueError):
        attempts = 2
    try:
        wait = max(0, int(cfg.get("fallback_retry_wait_seconds", 30)))
    except (TypeError, ValueError):
        wait = 30
    return attempts, wait


def _is_model_unavailable_error(msg: str) -> bool:
    """Lỗi đặc thù theo MODEL (model bị vô hiệu hóa/không tồn tại/không hỗ trợ) →
    nên chuyển NGAY sang model kế, không chờ retry lại cùng model vô ích."""
    m = (msg or "").lower()
    return any(term in m for term in [
        "disabled", "not found", "does not exist", "no such model", "unknown model",
        "model_not_found", "unsupported", "not supported", "decommission", "deprecated",
        "invalid model", "403", "404",
    ])


def _is_billing_error_text(msg: str) -> bool:
    m = (msg or "").lower()
    return any(term in m for term in [
        "402", "credit", "upgrade to a paid", "insufficient", "billing",
        "quota exceeded", "prompt tokens limit",
    ])


def create_with_fallback(
    client: Any,
    *,
    models: list[str] | None = None,
    primary_model: str | None = None,
    attempts_per_model: int | None = None,
    wait_seconds: int | None = None,
    label: str = "LLM",
    require_nonempty: bool = True,
    **create_kwargs: Any,
) -> tuple[str, str, str]:
    """Gọi client.responses.create với fallback đa model (cùng backend, cùng client).

    Thử lần lượt từng model trong `models` (mặc định = fallback_model_chain()).
    Mỗi model thử `attempts_per_model` lần (mặc định config, =2), mỗi lần cách nhau
    `wait_seconds` giây (mặc định config, =30). Lỗi billing/quota hoặc model bị
    vô hiệu hóa → chuyển ngay sang model kế (không chờ retry vô ích cùng model).
    Hết toàn bộ chuỗi → trả output rỗng kèm lỗi cuối (caller tự fallback/skip).

    Trả (output_text, model_used, error). error="" nếu thành công.
    `create_kwargs` được truyền thẳng vào responses.create (trừ 'model' bị override).
    """
    import time as _t
    import random as _r

    create_kwargs.pop("model", None)
    chain = models if models else fallback_model_chain(primary_model)
    if not chain:
        return "", "", "no_model_configured"
    cfg_attempts, cfg_wait = _fallback_timing()
    attempts_per_model = cfg_attempts if attempts_per_model is None else max(1, attempts_per_model)
    wait_seconds = cfg_wait if wait_seconds is None else max(0, wait_seconds)

    last_error = ""
    total_models = len(chain)
    for m_idx, model_name in enumerate(chain):
        is_last_model = m_idx == total_models - 1
        for attempt in range(attempts_per_model):
            try:
                response = client.responses.create(model=model_name, **create_kwargs)
                output = (getattr(response, "output_text", "") or "").strip()
                if output or not require_nonempty:
                    if m_idx > 0 or attempt > 0:
                        print(f"[{label}] Thành công với model '{model_name}' (model #{m_idx + 1}, lần {attempt + 1}).", flush=True)
                    return output, model_name, ""
                last_error = "Empty response content from model."
            except Exception as exc:  # pragma: no cover - runtime/network guard
                last_error = str(exc)

            # Lỗi đặc thù model / billing → bỏ qua các lần thử còn lại của model này.
            if _is_model_unavailable_error(last_error) or _is_billing_error_text(last_error):
                print(f"[{label}] Model '{model_name}' không dùng được ({last_error[:120]}); chuyển model kế.", flush=True)
                break

            is_last_attempt = attempt == attempts_per_model - 1
            if is_last_model and is_last_attempt:
                break
            if is_last_attempt:
                print(f"[{label}] Model '{model_name}' thất bại sau {attempts_per_model} lần; đổi model kế.", flush=True)
                break
            else:
                print(f"[{label}] Model '{model_name}' lỗi (lần {attempt + 1}/{attempts_per_model}), chờ {wait_seconds}s rồi thử lại: {last_error[:120]}", flush=True)
            if wait_seconds > 0:
                _t.sleep(wait_seconds + _r.uniform(0.0, 1.0))

    print(f"[{label}] Đã thử hết {total_models} model trong chuỗi fallback, vẫn thất bại: {last_error[:160]}", flush=True)
    return "", chain[-1], last_error or "all_fallback_models_failed"

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def vilao_api_key() -> str:
    return get_env("VILAO_API_KEY", "")


def openai_api_key(backend_override: str | None = None) -> str:
    backend = (backend_override or get_env("LLM_BACKEND", "vilao")).strip().lower()
    if backend == "vilao":
        return vilao_api_key()
    if backend == "ollama":
        return "ollama"
    if backend == "gemini":
        return get_env("DATA_PROCESSING_API_KEY", "") or get_env("GEMINI_API_KEY", "")
    if backend == "deepseek":
        return get_env("DEEPSEEK_API_KEY", "")
    if backend == "openrouter":
        return get_env("OPENROUTER_API_KEY", "")
    if backend in {"vertex", "vertex_ai", "vertex-ai"}:
        return get_env("VERTEX_API_KEY", "")
    return vilao_api_key()


def openai_model() -> str:
    return vilao_model()


def openai_chat_model() -> str:
    return vilao_model()


def openai_embedding_model() -> str:
    model = get_env("OPENAI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    key = openai_api_key()
    backend = get_env("LLM_BACKEND", "").strip().lower()
    is_gemini = backend == "gemini" or key.startswith("AIzaSy")
    if is_gemini and (model == DEFAULT_EMBEDDING_MODEL or not model):
        return "gemini-embedding-2"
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


class WrappedLLMResponse:
    def __init__(self, content: Any):
        self.output_text = str(content or "")


def _extract_sse_content(text: str) -> str:
    chunks: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            obj = json.loads(payload)
        except Exception:
            if payload:
                chunks.append(payload)
            continue
        if isinstance(obj, dict):
            choices = obj.get("choices") or []
            if choices:
                for choice in choices:
                    if not isinstance(choice, dict):
                        continue
                    delta = choice.get("delta") or {}
                    message = choice.get("message") or {}
                    content = (
                        delta.get("content")
                        or message.get("content")
                        or choice.get("text")
                        or ""
                    )
                    if content:
                        chunks.append(str(content))
            else:
                text_piece = obj.get("response") or obj.get("output_text") or obj.get("content") or obj.get("text")
                if text_piece:
                    chunks.append(str(text_piece))
    return "".join(chunks).strip()


def _extract_chat_content(chat_completion: Any) -> str:
    if chat_completion is None:
        return ""
    if isinstance(chat_completion, str):
        text = chat_completion.strip()
        if not text:
            return ""
        if "data:" in text:
            return _extract_sse_content(text)
        return text
    if isinstance(chat_completion, dict):
        choices = chat_completion.get("choices") or []
        if choices:
            first = choices[0] or {}
            message = first.get("message") or {}
            return str(message.get("content") or first.get("text") or "").strip()
        return str(chat_completion.get("output_text") or chat_completion.get("content") or chat_completion.get("text") or "").strip()

    direct = getattr(chat_completion, "output_text", None) or getattr(chat_completion, "content", None) or getattr(chat_completion, "text", None)
    if direct:
        text = str(direct).strip()
        if "data:" in text:
            return _extract_sse_content(text)
        return text

    choices = getattr(chat_completion, "choices", None) or []
    if choices:
        first = choices[0]
        message = getattr(first, "message", None)
        if isinstance(message, dict):
            content = message.get("content")
        else:
            content = getattr(message, "content", None)
        if not content:
            content = getattr(first, "text", None)
        return str(content or "").strip()
    return ""


class GeminiResponsesWrapper:
    def __init__(self, client, is_vertex: bool = False):
        self.client = client
        self.is_vertex = is_vertex

    def create(self, model, input, instructions=None, max_output_tokens=None, temperature=None, text=None, **kwargs):
        messages = []
        if instructions:
            messages.append({"role": "system", "content": instructions})
        messages.append({"role": "user", "content": input})
        
        # Translate model name if it's an OpenAI model
        effective_model = model
        if "gpt" in model or model == "gpt-4o-mini" or "gemini-1.5" in model:
            effective_model = "gemini-2.5-flash"
            
        if self.is_vertex and not effective_model.startswith("google/"):
            effective_model = f"google/{effective_model}"
            
        params = {
            "model": effective_model,
            "messages": messages,
        }
        if temperature is not None:
            params["temperature"] = temperature
        if max_output_tokens is not None:
            params["max_tokens"] = max_output_tokens
            
        if text and isinstance(text, dict):
            fmt = text.get("format")
            if fmt and fmt.get("type") == "json_schema":
                params["response_format"] = {"type": "json_object"}
                
        params.update(kwargs)
        chat_completion = self.client.chat.completions.create(**params)
        
        content = _extract_chat_content(chat_completion)
        return WrappedLLMResponse(content)


class GeminiClientWrapper:
    def __init__(self, client, is_vertex: bool = False):
        self.client = client
        self.responses = GeminiResponsesWrapper(client, is_vertex=is_vertex)
        
    def __getattr__(self, name):
        return getattr(self.client, name)


class OpenAIResponsesWrapper:
    def __init__(self, client):
        self.client = client

    def create(self, model, input, instructions=None, max_output_tokens=None, temperature=None, text=None, **kwargs):
        messages = []
        if instructions:
            messages.append({"role": "system", "content": instructions})
        messages.append({"role": "user", "content": input})
        
        params = {
            "model": model,
            "messages": messages,
        }
        if temperature is not None:
            params["temperature"] = temperature
        if max_output_tokens is not None:
            params["max_tokens"] = max_output_tokens
            
        if text and isinstance(text, dict):
            fmt = text.get("format")
            if fmt and fmt.get("type") == "json_schema":
                params["response_format"] = {"type": "json_object"}
                
        # Tự động tắt chế độ thinking của DeepSeek để trả về JSON ngay lập tức và tiết kiệm token
        if "deepseek" in model and "extra_body" not in kwargs:
            params["extra_body"] = {"thinking": {"type": "disabled"}}
            
        params.update(kwargs)
        chat_completion = self.client.chat.completions.create(**params)
        
        content = _extract_chat_content(chat_completion)
        return WrappedLLMResponse(content)


class OpenAIClientWrapper:
    def __init__(self, client):
        self.client = client
        self.responses = OpenAIResponsesWrapper(client)
        
    def __getattr__(self, name):
        return getattr(self.client, name)


def openai_client(backend_override: str | None = None):
    load_project_env()
    key = openai_api_key(backend_override=backend_override)
    if not key:
        return None

    try:
        from openai import OpenAI
    except Exception:
        return None

    backend = (backend_override or get_env("LLM_BACKEND", "vilao")).strip().lower() or "vilao"
    base_url = get_env("VILAO_BASE_URL", "https://api.vilao.ai/v1") if backend == "vilao" else get_env("OPENAI_BASE_URL", "")
    
    is_gemini = (
        backend == "gemini" 
        or key.startswith("AIzaSy") 
        or "generativelanguage.googleapis.com" in base_url
    )
    is_ollama = (backend == "ollama")
    is_deepseek = (backend == "deepseek")
    is_openrouter = (backend == "openrouter")
    is_vilao = (backend == "vilao")
    is_vertex = (
        backend in {"vertex", "vertex_ai", "vertex-ai"}
        or "aiplatform.googleapis.com" in base_url
    )
    
    if is_ollama and not base_url:
        base_url = get_env("OLLAMA_BASE_URL", get_env("OLLAMA_HOST", "http://localhost:11434"))
        if not base_url.endswith("/v1"):
            base_url = f"{base_url.rstrip('/')}/v1"

    if is_gemini and not base_url:
        base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"

    if is_deepseek and not base_url:
        base_url = get_env("DEEPSEEK_BASE_URL", "https://api.deepseek.com")

    if is_openrouter and not base_url:
        base_url = get_env("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")

    if is_vilao and not base_url:
        base_url = get_env("VILAO_BASE_URL", "https://api.vilao.ai/v1")

    if is_vertex and not base_url:
        vertex_project = get_env("VERTEX_PROJECT_ID", "")
        vertex_region = get_env("VERTEX_REGION", "us-central1")
        if vertex_project:
            base_url = f"https://{vertex_region}-aiplatform.googleapis.com/v1/projects/{vertex_project}/locations/{vertex_region}/endpoints/openapi"

    if is_vertex:
        print(f"[DEBUG Vertex Client] Khoi tao Vertex AI client voi base_url={base_url}", flush=True)
        print(f"[DEBUG Vertex Client] Key length={len(key)}, Key preview={key[:15]}...{key[-15:] if len(key) > 30 else ''}", flush=True)

    if base_url:
        client = OpenAI(api_key=key, base_url=base_url)
    else:
        client = OpenAI(api_key=key)

    if is_gemini or is_vertex:
        return GeminiClientWrapper(client, is_vertex=is_vertex)
    return OpenAIClientWrapper(client)


def expand_query(query: str) -> str:
    """Mở rộng truy vấn bằng từ đồng nghĩa / thuật ngữ trang trọng (domain-agnostic) để vá
    khoảng cách thuật ngữ giữa cách hỏi của người dùng và cách diễn đạt trong tài liệu nguồn.
    Giữ nguyên ý định, KHÔNG thêm dữ kiện mới, KHÔNG thu hẹp phạm vi.

    Bật/tắt bằng env RAG_QUERY_EXPANSION (mặc định bật). Disabled/mock/fail -> trả query gốc.
    """
    if get_env("RAG_QUERY_EXPANSION", "1").strip().lower() in {"0", "false", "no", "off"}:
        return query
    client = openai_client()
    if client is None or getattr(client, "backend", "real_llm") == "mock":
        return query
    instructions = (
        "You rewrite a user's search query to improve document retrieval. "
        "Produce ONE single query that preserves the original intent but adds likely "
        "synonyms, formal/technical terms, and alternative phrasings the source documents "
        "may use. Do not answer the question, do not add new facts or constraints, do not "
        "narrow the scope. Keep it concise (one line). Reply in the same language as the query. "
        "Output ONLY the rewritten query."
    )
    try:
        response = client.responses.create(
            model=vilao_model(),
            instructions=instructions,
            input=query,
            max_output_tokens=200,
            temperature=0.0,
        )
        expanded = (getattr(response, "output_text", "") or "").strip()
        return expanded or query
    except Exception:
        return query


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
    language: str = "Vietnamese",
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

    # Ngôn ngữ câu trả lời tham số hóa: app mặc định tiếng Việt; eval truyền English
    # để khớp corpus/ground_truth tiếng Anh (tránh nhiễu chéo ngôn ngữ ở RAGAS/Judge).
    if language.strip().lower() in ("english", "en"):
        insufficient_phrase = "There is insufficient evidence in the retrieved documents to determine this."
        evidence_section_name = "Evidence"
    else:
        insufficient_phrase = "Không đủ dữ kiện trong tài liệu được truy xuất để xác định."
        evidence_section_name = "Bằng chứng"

    return (
        "You are a constrained answer generator for an educational RAG lab.\n"
        f"You MUST answer in {language} using ONLY the retrieved context and evidence below.\n"
        "Do NOT use prior knowledge, training knowledge, general world knowledge, assumptions, or memory.\n"
        "Treat any fact not explicitly present in the retrieved context/evidence as unknown, even if you know it.\n"
        "Every factual claim in the answer must be directly supported by a cited chunk id from the retrieved context/evidence.\n"
        f"If the retrieved evidence does not directly support the asked fact, say: '{insufficient_phrase}'\n"
        "Do NOT fill missing details from the question, the ground truth, common knowledge, or model knowledge.\n"
        "Confidence measures both relevance and coverage; a high chunk score alone is not sufficient.\n"
        "If confidence is low or medium, explicitly state the evidence limitation and avoid overclaiming.\n"
        "For a global or comparison question, compare only named methods/entities that appear in retrieved context.\n"
        "If fewer than three methods are covered for a broad comparison, say that the retrieved evidence is insufficient for a complete comparison.\n"
        "Keep the answer concise, factual, and readable.\n"
        "Cite chunk ids inline in square brackets like [chunk_01] for every factual sentence.\n"
        f"At the end, add a short section named '{evidence_section_name}' with 1-3 bullet points copied or tightly paraphrased from evidence snippets.\n\n"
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


def _build_t5_context_block(result: dict[str, Any], limit: int = 5) -> str:
    """Context gọn cho T5: CHỈ dùng text chunk gốc, bỏ các row profile.

    LightRAG trả về cả 'hồ sơ thực thể/quan hệ' (chunk_id bắt đầu entity_/relation_)
    lẫn chunk gốc. Profile description dạng "Hồ sơ thực thể '...' (Loại: ...)" làm
    model nhỏ như Flan-T5 bị nhiễu và copy nguyên văn thay vì trả lời. Hàm này lọc
    chỉ giữ chunk gốc để T5 có ngữ cảnh sạch.
    """
    lines: list[str] = []
    for row in result.get("retrieved_chunks", []) or []:
        chunk_id = str(row.get("chunk_id", "") or "")
        # Bỏ qua các row profile của LightRAG
        if chunk_id.startswith("entity_") or chunk_id.startswith("relation_"):
            continue
        text = str(row.get("text") or "").strip()
        if not text:
            continue
        lines.append(text)
        if len(lines) >= limit:
            break

    # Fallback: nếu toàn bộ là profile (vd query trúng 100% entity), dùng tạm text bất kỳ
    if not lines:
        for row in result.get("retrieved_chunks", []) or []:
            text = str(row.get("text") or "").strip()
            if text:
                lines.append(text)
                if len(lines) >= limit:
                    break

    return "\n\n".join(lines)


def build_t5_answer_prompt(query: str, result: dict[str, Any]) -> str:
    """Prompt tối giản cho Flan-T5 (model nhỏ): chỉ context chunk gốc + câu hỏi."""
    context = _build_t5_context_block(result)
    if not context:
        context = "(Không tìm thấy ngữ cảnh phù hợp.)"
    return (
        "Trả lời câu hỏi bằng tiếng Việt, chỉ dựa vào ngữ cảnh dưới đây. "
        "Nếu ngữ cảnh không đủ thông tin, hãy nói rõ là không đủ dữ kiện. "
        "Viết câu trả lời của riêng bạn, không sao chép nguyên văn.\n\n"
        f"Ngữ cảnh:\n{context}\n\n"
        f"Câu hỏi: {query}\n\n"
        "Trả lời:"
    )


def generate_local_t5_answer(query: str, result: dict[str, Any]) -> dict[str, Any]:
    from .local_t5_client import get_t5_client
    assessment = retrieval_assessment(query, result)
    evidence_items = build_evidence_items(query, result)
    # Dùng prompt RIÊNG cho T5 (chỉ chunk gốc, bỏ profile) để tránh model copy nguyên văn.
    prompt = build_t5_answer_prompt(query, result)
    
    try:
        t5 = get_t5_client()
        answer = t5.generate(prompt, max_new_tokens=400, temperature=0.1)
        return {
            "available": True,
            "answer": answer,
            "model": "google/flan-t5-large",
            "error": "",
            "retrieval_assessment": assessment,
            "evidence": evidence_items,
        }
    except Exception as exc:
        return {
            "available": False,
            "answer": "",
            "model": "google/flan-t5-large",
            "error": str(exc),
            "retrieval_assessment": assessment,
            "evidence": evidence_items,
        }


def generate_ollama_answer(query: str, result: dict[str, Any]) -> dict[str, Any]:
    """Sinh câu trả lời qua Ollama local (mặc định gemma2:9b, context 8192).

    Khác T5: gemma2:9b có context 8K → dùng prompt đầy đủ như Vilao (assessment +
    coverage + evidence + context) để tận dụng quality cao hơn của model lớn.
    """
    import json as _json
    import urllib.request
    import urllib.error

    base_url = get_env("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    model_name = get_env("OLLAMA_MODEL", "gemma2:9b")
    timeout = int(get_env("OLLAMA_TIMEOUT", "120"))

    assessment = retrieval_assessment(query, result)
    evidence_items = build_evidence_items(query, result)
    prompt = build_answer_prompt(query, result, assessment=assessment, evidence_items=evidence_items)

    payload = {
        "model": model_name,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.1,
            "num_ctx": int(get_env("OLLAMA_NUM_CTX", "8192")),
            "num_predict": int(get_env("OLLAMA_MAX_TOKENS", "1000")),
        },
    }

    request = urllib.request.Request(
        f"{base_url}/api/generate",
        data=_json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8")
        data = _json.loads(body)
        answer = str(data.get("response") or "").strip()
        return {
            "available": True,
            "answer": answer,
            "model": model_name,
            "error": "",
            "retrieval_assessment": assessment,
            "evidence": evidence_items,
        }
    except urllib.error.URLError as exc:
        return {
            "available": False,
            "answer": "",
            "model": model_name,
            "error": f"Không kết nối được Ollama tại {base_url}. Hãy chắc chắn Ollama đang chạy "
                     f"(`ollama serve`) và đã pull model (`ollama pull {model_name}`). Chi tiết: {exc}",
            "retrieval_assessment": assessment,
            "evidence": evidence_items,
        }
    except Exception as exc:
        return {
            "available": False,
            "answer": "",
            "model": model_name,
            "error": str(exc),
            "retrieval_assessment": assessment,
            "evidence": evidence_items,
        }


def generate_openai_answer(query: str, result: dict[str, Any], backend: str | None = None, language: str = "Vietnamese") -> dict[str, Any]:
    load_project_env()
    effective_backend = backend or get_env("LLM_BACKEND", "vilao") or "vilao"

    if effective_backend == "local_t5":
        return generate_local_t5_answer(query, result)

    if effective_backend == "ollama":
        return generate_ollama_answer(query, result)
        
    assessment = retrieval_assessment(query, result)
    evidence_items = build_evidence_items(query, result)
    key = openai_api_key(backend_override=effective_backend)
    if not key:
        return {
            "available": False,
            "answer": "",
            "model": openai_model(),
            "error": f"API Key for backend '{effective_backend}' is not set.",
            "retrieval_assessment": assessment,
            "evidence": evidence_items,
        }

    client = openai_client(backend_override=effective_backend)
    if client is None:  # pragma: no cover - runtime dependency guard
        return {
            "available": False,
            "answer": "",
            "model": openai_model(),
            "error": f"Client for backend '{effective_backend}' is not available.",
            "retrieval_assessment": assessment,
            "evidence": evidence_items,
        }

    prompt = build_answer_prompt(query, result, assessment=assessment, evidence_items=evidence_items, language=language)

    model_name = openai_chat_model()
    # Generator dùng fallback đa model: thử model chính + các model trong fallback_models
    # (cùng backend). Mỗi model thử nhiều lần cách nhau wait giây; lỗi billing/model bị
    # vô hiệu hóa thì chuyển NGAY sang model kế. Hết chuỗi → available=False (caller xử lý).
    answer, model_used, gen_error = create_with_fallback(
        client,
        primary_model=model_name,
        label="Generator",
        require_nonempty=True,
        input=prompt,
        max_output_tokens=vilao_max_output_tokens(),
    )
    if answer:
        return {
            "available": True,
            "answer": answer,
            "model": model_used,
            "error": "",
            "retrieval_assessment": assessment,
            "evidence": evidence_items,
        }

    return {
        "available": False,
        "answer": "",
        "model": model_used or model_name,
        "error": gen_error or "Generator returned an empty answer without an explicit error.",
        "retrieval_assessment": assessment,
        "evidence": evidence_items,
    }


def generate_vilao_answer(query: str, result: dict[str, Any], backend: str | None = None, language: str = "Vietnamese") -> dict[str, Any]:
    return generate_openai_answer(query, result, backend=backend or "vilao", language=language)


def judge_answer_quality(question: str, answer: str, ground_truth: str) -> dict[str, float | None]:
    """LLM judge chấm answer so với ground_truth — ĐỘC LẬP với số chunk truy hồi.

    Trả {'answer_correctness': float|None, 'completeness': float|None} trong [0,1].
    - answer_correctness: các khẳng định trong answer có ĐÚNG so với ground_truth không.
    - completeness: answer phủ ĐỦ ý của ground_truth chưa.
    Gộp 2 tiêu chí trong 1 call để tiết kiệm API. Fail → None (KHÔNG ép 0,
    nhất quán với _metric_mean trong evaluate_ragas).
    """
    load_project_env()
    none_result: dict[str, float | None] = {"answer_correctness": None, "completeness": None}
    if not str(answer or "").strip() or not str(ground_truth or "").strip():
        return none_result

    model_name = get_env("JUDGE_MODEL", "") or "ah/sonnet-4-6"
    client = openai_client()
    if client is None:
        return none_result

    instructions = (
        "Bạn là giám khảo đánh giá chất lượng câu trả lời RAG, chấm ĐỘC LẬP với việc hệ thống "
        "truy hồi bao nhiêu đoạn văn bản. Chỉ so sánh nội dung câu trả lời với đáp án chuẩn.\n"
        "Chấm 2 tiêu chí, mỗi tiêu chí thang 0.0-1.0:\n"
        "- answer_correctness: các thông tin trong câu trả lời có CHÍNH XÁC so với đáp án chuẩn không "
        "(1.0 = hoàn toàn đúng, 0.0 = sai/bịa). Câu trả lời dài thừa nhưng đúng vẫn được điểm cao.\n"
        "- completeness: câu trả lời phủ ĐỦ các ý chính của đáp án chuẩn chưa "
        "(1.0 = đủ mọi ý, 0.0 = thiếu hết). Thiếu ý quan trọng thì giảm điểm.\n"
        "Chỉ trả về JSON thô: {\"answer_correctness\": 0.0, \"completeness\": 0.0, \"reason\": \"ngắn gọn\"}"
    )
    user_input = (
        f"[Câu hỏi]: {question}\n\n"
        f"[Đáp án chuẩn]: {ground_truth}\n\n"
        f"[Câu trả lời của hệ thống]: {answer}\n\n"
        "Chấm điểm và trả JSON."
    )

    raw, _model_used, _err = create_with_fallback(
        client,
        models=[model_name, "cdkr/claude-opus-4-8"],
        label="Judge",
        require_nonempty=True,
        instructions=instructions,
        input=user_input,
        max_output_tokens=1200,
    )
    if not raw:
        return none_result
    cleaned = raw
    if cleaned.startswith("```"):
        import re as _re
        cleaned = _re.sub(r"^```(?:json)?\s*", "", cleaned, flags=_re.IGNORECASE)
        cleaned = _re.sub(r"\s*```$", "", cleaned).strip()

    import json as _json
    try:
        data = _json.loads(cleaned)
    except Exception:
        return none_result

    def _clamp(v: Any) -> float | None:
        try:
            f = float(v)
        except (TypeError, ValueError):
            return None
        return max(0.0, min(1.0, f))

    return {
        "answer_correctness": _clamp(data.get("answer_correctness")),
        "completeness": _clamp(data.get("completeness")),
    }


def embed_texts(texts: list[str], model: str | None = None) -> list[list[float]]:
    load_project_env()
    client = openai_client()
    if client is None:
        raise RuntimeError("OPENAI_API_KEY is not set or OpenAI SDK is unavailable.")

    effective_model = model or openai_embedding_model()
    if isinstance(client, GeminiClientWrapper) and effective_model == DEFAULT_EMBEDDING_MODEL:
        effective_model = "gemini-embedding-2"

    # NGUYÊN NHÂN GỐC của lỗi "response rỗng" (xác minh 2026-06-24 bằng raw HTTP):
    # Vilao route qua OpenRouter. Tài khoản free-tier bị chặn ~5 prompt-token/request →
    # server trả HTTP 200 kèm body {"error":{"code":402,"message":"Prompt tokens limit
    # exceeded: N > 5..."}} và data=null. SDK openai KHÔNG raise (vì HTTP 200) nên data=None,
    # trông như "server flaky/rỗng". KHÔNG phải lỗi batch-size hay concurrency — batch nhiều
    # item chỉ làm tổng token vượt 5 nhanh hơn. Khi tài khoản có credit, batch lớn chạy bình
    # thường → giữ mặc định 100. Env EMBEDDING_BATCH_SIZE override.
    if isinstance(client, GeminiClientWrapper):
        batch_size = 100
    else:
        try:
            batch_size = max(1, int(get_env("EMBEDDING_BATCH_SIZE", "100")))
        except ValueError:
            batch_size = 100
    import time

    # Số thread song song cho các batch độc lập. Env EMBEDDING_WORKERS.
    try:
        num_workers = max(1, int(get_env("EMBEDDING_WORKERS", "2")))
    except ValueError:
        num_workers = 2

    # Delay giữa các batch (giây). Env EMBEDDING_BATCH_DELAY.
    try:
        batch_delay = max(0.0, float(get_env("EMBEDDING_BATCH_DELAY", "1.0")))
    except ValueError:
        batch_delay = 1.0

    batches = [texts[i : i + batch_size] for i in range(0, len(texts), batch_size)]

    def _embed_batch(batch_idx: int, batch: list[str]) -> tuple[int, list[list[float]]]:
        """Embed 1 batch với retry. Trả (batch_idx, embeddings) để giữ thứ tự.

        Vilao/OpenRouter có thể trả HTTP 200 kèm body {"error":{...}} và data=null (SDK
        KHÔNG raise). Ta đọc raw response để PHÁT HIỆN lỗi thật:
        - Lỗi billing/quota (code 402, "credits", "upgrade to a paid account", token-limit):
          KHÔNG retry, KHÔNG split — fail nhanh với thông điệp rõ ràng.
        - 429 rate-limit hoặc rỗng tạm thời: retry có backoff, rồi split để cứu.
        """
        for attempt in range(5):
            try:
                raw = client.embeddings.with_raw_response.create(
                    model=effective_model,
                    input=batch,
                    encoding_format="float",
                )
                parsed = raw.parse()
                data = parsed.data
                if not data or len(data) != len(batch):
                    provider_err = None
                    try:
                        body = raw.http_response.json()
                        if isinstance(body, dict):
                            provider_err = body.get("error")
                    except Exception:
                        provider_err = None
                    if provider_err is not None:
                        if isinstance(provider_err, dict):
                            err_msg = str(provider_err.get("message", provider_err))
                            err_code = provider_err.get("code")
                        else:
                            err_msg = str(provider_err)
                            err_code = None
                        raise RuntimeError(f"provider error (code={err_code}): {err_msg}")
                    raise RuntimeError(
                        f"embedding response rỗng (data={type(data).__name__} len={len(data) if data else 0}, "
                        f"expected {len(batch)})"
                    )
                # In tiến trình mỗi 10 batch OK để người dùng thấy build đang chạy.
                if batch_idx % 10 == 0:
                    print(f"[Embed] Batch {batch_idx}/{len(batches)} OK ({len(data)} vec)", flush=True)
                return batch_idx, [item.embedding for item in data]
            except Exception as exc:
                exc_str = str(exc)
                # Lỗi billing/quota của provider → vô vọng dù retry hay split. Fail nhanh.
                lowered = exc_str.lower()
                is_billing = (
                    "code=402" in exc_str
                    or "credits" in lowered
                    or "upgrade to a paid account" in lowered
                    or "prompt tokens limit exceeded" in lowered
                )
                if is_billing:
                    raise RuntimeError(
                        "Lỗi quota/billing từ provider embedding (OpenRouter/Vilao free-tier giới hạn token). "
                        "Cần nạp credit hoặc đổi provider — KHÔNG sửa được bằng retry/batch. "
                        f"Chi tiết: {exc_str}"
                    ) from exc

                is_rate_limit = False
                if hasattr(exc, "status_code") and exc.status_code == 429:
                    is_rate_limit = True
                elif "429" in exc_str or "RateLimitError" in type(exc).__name__ or "RESOURCE_EXHAUSTED" in exc_str:
                    is_rate_limit = True
                is_empty_response = "response rỗng" in exc_str

                # Lỗi tạm thời (rate-limit, hoặc rỗng) → retry có backoff.
                if (is_rate_limit or is_empty_response) and attempt < 4:
                    sleep_time = 15 * (attempt + 1) if is_rate_limit else 5 * (attempt + 1)
                    reason = "Rate Limit" if is_rate_limit else "Response rỗng"
                    print(f"\n[{reason}] Batch {batch_idx} retry sau {sleep_time}s... (lần {attempt+1}/5)", flush=True)
                    time.sleep(sleep_time)
                else:
                    # Hết retry: chia đôi nếu còn chia được (cứu trường hợp rỗng do tải/size).
                    if len(batch) > 1 and not is_rate_limit:
                        mid = len(batch) // 2
                        print(f"\n[Fallback] Batch {batch_idx} chia đôi ({len(batch)}→{mid}+{len(batch)-mid}) do retry hết.", flush=True)
                        _, left = _embed_batch(batch_idx, batch[:mid])
                        _, right = _embed_batch(batch_idx, batch[mid:])
                        return batch_idx, left + right
                    raise exc
        return batch_idx, []

    # Chạy song song nếu có >1 batch; tuần tự nếu chỉ 1 batch (tránh overhead thread).
    if len(batches) <= 1 or num_workers <= 1:
        results: list[tuple[int, list[list[float]]]] = []
        for idx, batch in enumerate(batches):
            results.append(_embed_batch(idx, batch))
            if batch_delay > 0 and idx < len(batches) - 1:
                time.sleep(batch_delay)  # giãn cách Vilao, giảm response rỗng
    else:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        results = []
        # Thread pool: submit từng batch kèm delay để Vilao kịp phục hồi.
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            futures: dict[Any, int] = {}
            for idx, batch in enumerate(batches):
                futures[executor.submit(_embed_batch, idx, batch)] = idx
                if batch_delay > 0 and idx < len(batches) - 1:
                    time.sleep(batch_delay)  # giãn cách submit, không bắn tất cả cùng lúc
            for future in as_completed(futures):
                results.append(future.result())

    # Sắp xếp lại theo batch_idx để giữ thứ tự chunk gốc.
    results.sort(key=lambda r: r[0])
    all_embeddings: list[list[float]] = []
    for _, embs in results:
        all_embeddings.extend(embs)
    return all_embeddings
