from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from ..common.storage_paths import store_path, storage_root, trace_path
from ..common.utils import ensure_dir, load_json, project_root, save_json, shorten_text
from ..common.llm_service import create_with_fallback
from .llm_client import load_llm_config, resolve_batch_size, resolve_llm_runtime


DEFAULT_QUESTION_TYPES = ["global", "comparison", "method_explanation"]
MAX_REPRESENTATIVE_CHUNKS = 8
MAX_CONTEXT_CHARS = 7000


def community_summary_paths(storage_dir: str | Path | None = None) -> dict[str, Path]:
    root = storage_root(storage_dir)
    return {
        "storage_dir": root,
        "community_store": store_path("communities", root),
        "chunk_store": store_path("chunks", root),
        "metadata_store": store_path("metadata", root),
        "summary_store": store_path("community_summaries", root),
        "community_embeddings": store_path("community_embeddings", root),
        "community_embedding_index": store_path("community_embedding_index", root),
        "trace": trace_path("community_summary_trace.jsonl", root),
    }


def _load_json_list(path: Path) -> list[dict[str, Any]]:
    data = load_json(path, default=None)
    if data is None:
        raise FileNotFoundError(f"Missing input file: {path}")
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON array in {path}")
    return [record for record in data if isinstance(record, dict)]


def _write_trace(path: Path, events: list[dict[str, Any]]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as file:
        for event in events:
            file.write(json.dumps(event, ensure_ascii=False) + "\n")


def _top_labels(top_entities: Any, limit: int = 10) -> list[str]:
    if not isinstance(top_entities, list):
        return []
    labels: list[str] = []
    seen: set[str] = set()
    for entity in top_entities:
        if not isinstance(entity, dict):
            continue
        label = str(entity.get("label") or entity.get("name") or "").strip()
        if not label or label.casefold() in seen:
            continue
        labels.append(label)
        seen.add(label.casefold())
        if len(labels) >= limit:
            break
    return labels


def _metadata_for_chunks(
    chunk_ids: list[str],
    metadata_by_chunk: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for chunk_id in chunk_ids:
        record = metadata_by_chunk.get(chunk_id)
        if record:
            rows.append(record)
    return rows


def _keywords_and_topics(metadata_records: list[dict[str, Any]], limit: int = 10) -> tuple[list[str], list[str]]:
    topic_counts: Counter[str] = Counter()
    keyword_counts: Counter[str] = Counter()
    for record in metadata_records:
        metadata = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
        main_topic = str(metadata.get("main_topic") or "").strip()
        if main_topic:
            topic_counts[main_topic] += 1
        keywords = metadata.get("keywords", [])
        if isinstance(keywords, list):
            for keyword in keywords:
                cleaned = str(keyword).strip()
                if cleaned:
                    keyword_counts[cleaned] += 1

    topics = [topic for topic, _ in topic_counts.most_common(limit)]
    keywords = [keyword for keyword, _ in keyword_counts.most_common(limit)]
    return topics, keywords


def _representative_chunk_ids(
    community: dict[str, Any],
    metadata_by_chunk: dict[str, dict[str, Any]],
    limit: int = MAX_REPRESENTATIVE_CHUNKS,
) -> list[str]:
    chunk_ids = [str(chunk_id).strip() for chunk_id in community.get("chunk_ids", []) or [] if str(chunk_id).strip()]
    scored: list[tuple[int, int, str]] = []
    for index, chunk_id in enumerate(chunk_ids):
        metadata_record = metadata_by_chunk.get(chunk_id, {})
        metadata = metadata_record.get("metadata") if isinstance(metadata_record.get("metadata"), dict) else {}
        score = 0
        if metadata.get("summary"):
            score += 3
        if metadata.get("main_topic"):
            score += 1
        if metadata.get("keywords"):
            score += 1
        scored.append((-score, index, chunk_id))
    scored.sort()
    return [chunk_id for _, _, chunk_id in scored[:limit]]


def _summary_snippets(metadata_records: list[dict[str, Any]], limit: int = 4) -> list[str]:
    snippets: list[str] = []
    seen: set[str] = set()
    for record in metadata_records:
        metadata = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
        summary = shorten_text(str(metadata.get("summary") or "").strip(), 260)
        if not summary or summary.casefold() in seen:
            continue
        snippets.append(summary)
        seen.add(summary.casefold())
        if len(snippets) >= limit:
            break
    return snippets


def _extractive_summary(
    community: dict[str, Any],
    key_entities: list[str],
    key_topics: list[str],
    key_keywords: list[str],
    snippets: list[str],
) -> str:
    label = str(community.get("label") or "This community").strip()
    parts = [f"{label} groups evidence about {', '.join(key_entities[:5]) or 'related entities'}."]
    if key_topics:
        parts.append(f"Main topics: {', '.join(key_topics[:4])}.")
    if key_keywords:
        parts.append(f"Important keywords: {', '.join(key_keywords[:6])}.")
    if snippets:
        parts.append("Representative evidence: " + " ".join(snippets[:3]))
    return shorten_text(" ".join(parts), 1200)


def _build_llm_input(
    community: dict[str, Any],
    key_entities: list[str],
    key_topics: list[str],
    key_keywords: list[str],
    metadata_records: list[dict[str, Any]],
    chunk_by_id: dict[str, dict[str, Any]],
    representative_chunk_ids: list[str],
) -> str:
    payload = {
        "community_id": community.get("community_id", ""),
        "label": community.get("label", ""),
        "key_entities": key_entities,
        "key_topics": key_topics,
        "key_keywords": key_keywords,
        "metadata_summaries": [
            {
                "chunk_id": record.get("chunk_id", ""),
                "summary": (record.get("metadata") or {}).get("summary", ""),
                "main_topic": (record.get("metadata") or {}).get("main_topic", ""),
                "keywords": (record.get("metadata") or {}).get("keywords", []),
            }
            for record in metadata_records[:MAX_REPRESENTATIVE_CHUNKS]
            if isinstance(record.get("metadata"), dict)
        ],
        "chunks": [
            {
                "chunk_id": chunk_id,
                "doc_id": chunk_by_id.get(chunk_id, {}).get("doc_id", ""),
                "section_title": chunk_by_id.get(chunk_id, {}).get("section_title", ""),
                "text": shorten_text(str(chunk_by_id.get(chunk_id, {}).get("text") or ""), 700),
            }
            for chunk_id in representative_chunk_ids
        ],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)[:MAX_CONTEXT_CHARS]


def _community_summary_prompt(
    community: dict[str, Any],
    key_entities: list[str],
    key_topics: list[str],
    key_keywords: list[str],
    metadata_records: list[dict[str, Any]],
    chunk_by_id: dict[str, dict[str, Any]],
    representative_chunk_ids: list[str],
) -> dict[str, Any]:
    return {
        "community_id": community.get("community_id", ""),
        "label": community.get("label", ""),
        "key_entities": key_entities,
        "key_topics": key_topics,
        "key_keywords": key_keywords,
        "metadata_summaries": [
            {
                "chunk_id": record.get("chunk_id", ""),
                "summary": (record.get("metadata") or {}).get("summary", ""),
                "main_topic": (record.get("metadata") or {}).get("main_topic", ""),
                "keywords": (record.get("metadata") or {}).get("keywords", []),
            }
            for record in metadata_records[:MAX_REPRESENTATIVE_CHUNKS]
            if isinstance(record.get("metadata"), dict)
        ],
        "chunks": [
            {
                "chunk_id": chunk_id,
                "doc_id": chunk_by_id.get(chunk_id, {}).get("doc_id", ""),
                "section_title": chunk_by_id.get(chunk_id, {}).get("section_title", ""),
                "text": shorten_text(str(chunk_by_id.get(chunk_id, {}).get("text") or ""), 700),
            }
            for chunk_id in representative_chunk_ids
        ],
    }


def _community_summary_batch_input(payloads: list[dict[str, Any]]) -> str:
    return json.dumps({"results": payloads}, ensure_ascii=False, indent=2)[: MAX_CONTEXT_CHARS * max(1, len(payloads))]


def _community_summary_batch_instructions() -> str:
    return (
        "You write short community summaries for a GraphRAG-style retrieval system.\n"
        "Use only the provided community entities, chunk snippets, and metadata summaries.\n"
        "Do not add outside facts. Do not cite papers or authors unless they are central entities.\n"
        "Return a JSON object with a 'results' array. Each item must contain community_id, summary, key_entities, key_topics.\n"
        "Write 3-5 concise sentences per community. Focus on what global questions this community can support.\n"
    )


def _community_summary_batch_result(raw_text: str) -> dict[str, dict[str, Any]]:
    text = raw_text.strip()
    if text.startswith("```json"):
        text = text[7:]
    if text.endswith("```"):
        text = text[:-3]
    parsed = json.loads(text)
    items = parsed.get("results", []) if isinstance(parsed, dict) else []
    results: dict[str, dict[str, Any]] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        community_id = str(item.get("community_id") or "").strip()
        summary = str(item.get("summary") or "").strip()
        if not community_id or not summary:
            continue
        results[community_id] = {
            "summary": summary,
            "key_entities": [str(value).strip() for value in item.get("key_entities", []) or [] if str(value).strip()],
            "key_topics": [str(value).strip() for value in item.get("key_topics", []) or [] if str(value).strip()],
        }
    return results
def _llm_summary(
    community: dict[str, Any],
    key_entities: list[str],
    key_topics: list[str],
    key_keywords: list[str],
    metadata_records: list[dict[str, Any]],
    chunk_by_id: dict[str, dict[str, Any]],
    representative_chunk_ids: list[str],
    model_name: str,
    client_instance: Any = None,
    max_output_tokens: int = 300,
    temperature: float = 0,
) -> str:
    instructions = _community_summary_batch_instructions()
    llm_input = _build_llm_input(
        community=community,
        key_entities=key_entities,
        key_topics=key_topics,
        key_keywords=key_keywords,
        metadata_records=metadata_records,
        chunk_by_id=chunk_by_id,
        representative_chunk_ids=representative_chunk_ids,
    )
    client = client_instance
    if client is None:
        runtime = resolve_llm_runtime({"backend": "openai", "model": model_name})
        client = runtime["client"]
    if client is None:
        raise RuntimeError("Không khởi tạo được LLM client.")

    raw, _model_used, _err = create_with_fallback(
        client,
        primary_model=model_name,
        label="CommunitySummary",
        require_nonempty=False,
        instructions=instructions,
        input=llm_input,
        max_output_tokens=max_output_tokens,
        temperature=temperature,
    )
    return str(raw or "").strip()
def _summary_record(
    community: dict[str, Any],
    mode: str,
    metadata_by_chunk: dict[str, dict[str, Any]],
    chunk_by_id: dict[str, dict[str, Any]],
    model_name: str,
    client_instance: Any = None,
    min_llm_entities: int = 6,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    events: list[dict[str, Any]] = []
    key_entities = _top_labels(community.get("top_entities", []))
    representative_chunk_ids = _representative_chunk_ids(community, metadata_by_chunk)
    metadata_records = _metadata_for_chunks(representative_chunk_ids, metadata_by_chunk)
    key_topics, key_keywords = _keywords_and_topics(metadata_records)
    snippets = _summary_snippets(metadata_records)

    num_entities = len(community.get("entity_ids", []))
    effective_mode = mode
    if mode == "llm":
        if num_entities < min_llm_entities:
            effective_mode = "extractive_fallback_small_community"
        else:
            effective_mode = "llm"

    if effective_mode == "llm":
        try:
            summary = _llm_summary(
                community=community,
                key_entities=key_entities,
                key_topics=key_topics,
                key_keywords=key_keywords,
                metadata_records=metadata_records,
                chunk_by_id=chunk_by_id,
                representative_chunk_ids=representative_chunk_ids,
                model_name=model_name,
                client_instance=client_instance,
            )
            if not summary:
                raise RuntimeError("LLM returned an empty summary.")
        except Exception as exc:
            effective_mode = "llm_failed_fallback"
            events.append(
                {
                    "event": "warning",
                    "community_id": community.get("community_id", ""),
                    "reason": "llm_summary_failed",
                    "error": str(exc),
                }
            )
            summary = _extractive_summary(community, key_entities, key_topics, key_keywords, snippets)
    else:
        summary = _extractive_summary(community, key_entities, key_topics, key_keywords, snippets)

    record = {
        "community_id": community.get("community_id", ""),
        "label": community.get("label", ""),
        "summary": summary,
        "key_entities": key_entities,
        "key_topics": key_topics or key_keywords[:8],
        "representative_chunk_ids": representative_chunk_ids,
        "doc_ids": list(community.get("doc_ids", []) or []),
        "question_types_supported": DEFAULT_QUESTION_TYPES,
    }
    events.append(
        {
            "event": "community_summary_created",
            "community_id": record["community_id"],
            "mode": effective_mode,
            "label": record["label"],
            "representative_chunk_count": len(representative_chunk_ids),
            "summary_length": len(summary),
        }
    )
    return record, events


def build_community_embeddings(
    storage_dir: str | Path | None = None,
    summary_records: list[dict[str, Any]] | None = None,
) -> None:
    from ..embedding.embedding_model import encode_texts, resolve_embedding_backend, resolve_embedding_model_name
    import numpy as np

    paths = community_summary_paths(storage_dir)
    embeddings_path = paths["community_embeddings"]
    embedding_index_path = paths["community_embedding_index"]

    if summary_records is None:
        if not paths["summary_store"].exists():
            print(f"[Community Embeddings] Không tìm thấy file tóm tắt cộng đồng tại {paths['summary_store']}. Bỏ qua nhúng.")
            return
        summary_records = load_json(paths["summary_store"], default=[]) or []

    if not summary_records:
        print("[Community Embeddings] Không có tóm tắt cộng đồng nào để nhúng.")
        return

    print(f"[Community Embeddings] Đang sinh vector embedding cho {len(summary_records)} tóm tắt cộng đồng...", flush=True)
    
    texts = []
    index_records = []
    for idx, record in enumerate(summary_records):
        comm_id = str(record.get("community_id") or "")
        label = str(record.get("label") or "")
        summary = str(record.get("summary") or "")
        key_entities = record.get("key_entities", []) or []
        key_topics = record.get("key_topics", []) or []
        
        text = " ".join([
            label,
            summary,
            " ".join(key_entities),
            " ".join(key_topics)
        ])
        texts.append(text)
        index_records.append({
            "row": idx,
            "community_id": comm_id,
            "label": label
        })

    try:
        backend = resolve_embedding_backend()
        model_name = resolve_embedding_model_name(backend)
        
        vectors = encode_texts(texts, backend=backend, model_name=model_name)
        matrix = np.asarray(vectors, dtype=np.float32)
        
        ensure_dir(embeddings_path.parent)
        np.save(str(embeddings_path), matrix)
        save_json(embedding_index_path, index_records)
        print(f"[Community Embeddings] Đã lưu vector nhúng cộng đồng thành công: {matrix.shape} -> {embeddings_path}", flush=True)
    except Exception as e:
        print(f"[LỖI Community Embeddings] Không thể sinh hoặc lưu vector nhúng cộng đồng: {e}", flush=True)


def build_community_summary_artifacts(
    storage_dir: str | Path | None = None,
    mode: str = "extractive",
    model_name: str | None = None,
    workers: int = 20,
    min_llm_entities: int = 6,
    resume: bool = True,
) -> dict[str, Any]:
    normalized_mode = mode.strip().lower()
    if normalized_mode not in {"extractive", "llm"}:
        raise ValueError("mode must be either 'extractive' or 'llm'.")

    paths = community_summary_paths(storage_dir)
    communities = _load_json_list(paths["community_store"])
    chunks = _load_json_list(paths["chunk_store"])
    metadata_records = _load_json_list(paths["metadata_store"])

    # Đọc các tóm tắt cũ để thực hiện resume
    summary_store_path = paths["summary_store"]
    existing_summaries: dict[str, dict[str, Any]] = {}
    if resume and summary_store_path.exists():
        try:
            old_data = _load_json_list(summary_store_path)
            for record in old_data:
                if isinstance(record, dict) and "community_id" in record:
                    existing_summaries[record["community_id"]] = record
            print(f"[Resume] Phát hiện {len(existing_summaries)} tóm tắt đã có sẵn. Sẽ tiếp tục và bỏ qua chúng.", flush=True)
        except Exception as e:
            print(f"[Resume] Không thể đọc file tóm tắt cũ ({e}). Tiến hành xây dựng lại từ đầu.", flush=True)

    chunk_by_id = {
        str(chunk.get("chunk_id") or "").strip(): chunk
        for chunk in chunks
        if str(chunk.get("chunk_id") or "").strip()
    }
    metadata_by_chunk = {
        str(record.get("chunk_id") or "").strip(): record
        for record in metadata_records
        if str(record.get("chunk_id") or "").strip()
    }
    config_data = load_llm_config(None)
    backends = config_data.get("backends")
    models = config_data.get("models")
    if isinstance(backends, list) and backends:
        config_data["backend"] = str(backends[0]).strip()
    if isinstance(models, list) and models:
        config_data["model"] = str(models[0]).strip()
    if model_name:
        config_data["model"] = model_name
    runtime = resolve_llm_runtime(config_data)
    client = runtime["client"]
    model = runtime["model"]
    backend = runtime["backend"]
    batch_size = resolve_batch_size(backend, config_data)

    trace_events: list[dict[str, Any]] = [
        {
            "event": "community_summary_build_started",
            "mode": normalized_mode,
            "model": model if normalized_mode == "llm" else "",
            "backend": backend if normalized_mode == "llm" else "",
            "batch_size": batch_size if normalized_mode == "llm" else 0,
            "community_count": len(communities),
            "resume": resume,
            "existing_count": len(existing_summaries),
        }
    ]

    # Phân loại: Các cụm nào cần xử lý mới, các cụm nào giữ lại từ checkpoint cũ
    communities_to_process = []
    summary_records = []
    for community in communities:
        comm_id = community.get("community_id")
        if resume and comm_id in existing_summaries:
            summary_records.append(existing_summaries[comm_id])
        else:
            communities_to_process.append(community)

    total_to_process = len(communities_to_process)

    # Phân loại 2 nhóm: LLM (>= min_llm_entities) và Offline (< min_llm_entities)
    llm_communities = []
    extractive_communities = []
    for comm in communities_to_process:
        num_entities = len(comm.get("entity_ids", []))
        if normalized_mode == "llm" and num_entities >= min_llm_entities:
            llm_communities.append(comm)
        else:
            extractive_communities.append(comm)

    total_llm = len(llm_communities)
    total_ext = len(extractive_communities)

    if total_to_process > 0:
        import time
        import threading
        from concurrent.futures import ThreadPoolExecutor, as_completed

        try:
            from tqdm import tqdm
            has_tqdm = True
        except ImportError:
            has_tqdm = False

        save_lock = threading.Lock()
        new_completed_count = 0

        # Hàm ghi checkpoint an toàn
        def save_checkpoint():
            sorted_records = sorted(summary_records, key=lambda x: x.get("community_id", ""))
            temp_path = summary_store_path.with_suffix(".tmp")
            try:
                save_json(temp_path, sorted_records)
                if temp_path.exists():
                    if summary_store_path.exists():
                        summary_store_path.unlink()
                    temp_path.rename(summary_store_path)
            except Exception as e:
                print(f"\n[Cảnh báo] Lỗi khi lưu checkpoint: {e}. Thử ghi trực tiếp...", flush=True)
                try:
                    save_json(summary_store_path, sorted_records)
                except Exception as e2:
                    print(f"\n[LỖI] Không thể ghi file tóm tắt: {e2}", flush=True)

        # Định nghĩa các hàm xử lý cho 2 nhóm
        def run_extractive_process():
            nonlocal new_completed_count
            if total_ext == 0:
                return
            
            if has_tqdm:
                # position=1 để dòng progress bar Offline hiển thị phía dưới dòng LLM
                with tqdm(total=total_ext, desc="Tóm tắt (Offline)", unit="cụm", position=1, leave=True) as pbar_ext:
                    for comm in extractive_communities:
                        try:
                            record, events = _summary_record(
                                community=comm,
                                mode="extractive",
                                metadata_by_chunk=metadata_by_chunk,
                                chunk_by_id=chunk_by_id,
                                model_name=model,
                                min_llm_entities=min_llm_entities,
                            )
                            with save_lock:
                                summary_records.append(record)
                                trace_events.extend(events)
                                new_completed_count += 1
                                if new_completed_count % 100 == 0:
                                    save_checkpoint()
                        except Exception as e:
                            print(f"\n[LỖI Offline] Lỗi ở cụm {comm.get('community_id')}: {e}", flush=True)
                        pbar_ext.update(1)
            else:
                for idx, comm in enumerate(extractive_communities, 1):
                    try:
                        record, events = _summary_record(
                            community=comm,
                            mode="extractive",
                            metadata_by_chunk=metadata_by_chunk,
                            chunk_by_id=chunk_by_id,
                            model_name=model,
                            min_llm_entities=min_llm_entities,
                        )
                        with save_lock:
                            summary_records.append(record)
                            trace_events.extend(events)
                            new_completed_count += 1
                            if new_completed_count % 100 == 0:
                                save_checkpoint()
                    except Exception as e:
                        print(f"\n[LỖI Offline] Lỗi ở cụm {comm.get('community_id')}: {e}", flush=True)
                    if idx % 100 == 0 or idx == total_ext:
                        print(f"-> [Offline] Đã xử lý {idx}/{total_ext} cụm.", flush=True)

        def run_llm_process():
            nonlocal new_completed_count
            if total_llm == 0:
                return

            def process_batch(batch: list[dict[str, Any]]):
                payloads = []
                batch_contexts = []
                for community in batch:
                    key_entities = _top_labels(community.get("top_entities", []))
                    representative_chunk_ids = _representative_chunk_ids(community, metadata_by_chunk)
                    metadata_records = _metadata_for_chunks(representative_chunk_ids, metadata_by_chunk)
                    key_topics, key_keywords = _keywords_and_topics(metadata_records)
                    payloads.append(
                        _community_summary_prompt(
                            community=community,
                            key_entities=key_entities,
                            key_topics=key_topics,
                            key_keywords=key_keywords,
                            metadata_records=metadata_records,
                            chunk_by_id=chunk_by_id,
                            representative_chunk_ids=representative_chunk_ids,
                        )
                    )
                    batch_contexts.append(
                        {
                            "community": community,
                            "key_entities": key_entities,
                            "key_topics": key_topics,
                            "key_keywords": key_keywords,
                            "metadata_records": metadata_records,
                            "representative_chunk_ids": representative_chunk_ids,
                        }
                    )

                raw_text, _bm, _be = create_with_fallback(
                    client,
                    primary_model=model,
                    label="CommunitySummary-batch",
                    require_nonempty=False,
                    instructions=_community_summary_batch_instructions(),
                    input=_community_summary_batch_input(payloads),
                    max_output_tokens=max(300, 350 * len(batch)),
                    temperature=0,
                )
                parsed = _community_summary_batch_result(str(raw_text or ""))
                results: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
                for context in batch_contexts:
                    community = context["community"]
                    community_id = str(community.get("community_id") or "")
                    if community_id in parsed:
                        item = parsed[community_id]
                        record = {
                            "community_id": community_id,
                            "label": community.get("label", ""),
                            "summary": item["summary"],
                            "key_entities": item.get("key_entities") or context["key_entities"],
                            "key_topics": item.get("key_topics") or context["key_topics"] or context["key_keywords"][:8],
                            "representative_chunk_ids": context["representative_chunk_ids"],
                            "doc_ids": list(community.get("doc_ids", []) or []),
                            "question_types_supported": DEFAULT_QUESTION_TYPES,
                        }
                        events = [
                            {
                                "event": "community_summary_created",
                                "community_id": community_id,
                                "mode": "llm_batch",
                                "label": record["label"],
                                "representative_chunk_count": len(context["representative_chunk_ids"]),
                                "summary_length": len(record["summary"]),
                            }
                        ]
                        results.append((record, events))
                    else:
                        record, events = _summary_record(
                            community=community,
                            mode="llm",
                            metadata_by_chunk=metadata_by_chunk,
                            chunk_by_id=chunk_by_id,
                            model_name=model,
                            client_instance=client,
                            min_llm_entities=min_llm_entities,
                        )
                        results.append((record, events))
                return results

            batches = [llm_communities[i : i + max(1, batch_size)] for i in range(0, total_llm, max(1, batch_size))]
            if has_tqdm:
                with ThreadPoolExecutor(max_workers=min(workers, len(batches))) as executor:
                    future_to_batch = {executor.submit(process_batch, batch): batch for batch in batches}
                    with tqdm(total=total_llm, desc="Tóm tắt (LLM batch)", unit="cụm", position=0, leave=True) as pbar_llm:
                        for future in as_completed(future_to_batch):
                            try:
                                for record, events in future.result():
                                    with save_lock:
                                        summary_records.append(record)
                                        trace_events.extend(events)
                                        new_completed_count += 1
                                        if new_completed_count % 100 == 0:
                                            save_checkpoint()
                            except Exception as e:
                                print(f"\n[LỖI LLM] Lỗi khi xử lý batch cộng đồng: {e}. Fallback extractive.", flush=True)
                                failed_batch = future_to_batch[future]
                                for comm in failed_batch:
                                    record, events = _summary_record(
                                        comm, mode="extractive",
                                        metadata_by_chunk=metadata_by_chunk,
                                        chunk_by_id=chunk_by_id,
                                        model_name="",
                                    )
                                    with save_lock:
                                        summary_records.append(record)
                                        trace_events.extend(events)
                                        new_completed_count += 1
                            pbar_llm.update(min(batch_size, pbar_llm.total - pbar_llm.n))
            else:
                with ThreadPoolExecutor(max_workers=min(workers, len(batches))) as executor:
                    future_to_batch = {executor.submit(process_batch, batch): batch for batch in batches}
                    processed_count = [0]
                    start_time = time.time()
                    completion_times: list[float] = []
                    lock = threading.Lock()
                    for future in as_completed(future_to_batch):
                        try:
                            for record, events in future.result():
                                with save_lock:
                                    summary_records.append(record)
                                    trace_events.extend(events)
                                    new_completed_count += 1
                                    if new_completed_count % 100 == 0:
                                        save_checkpoint()
                        except Exception as e:
                            print(f"\n[LỖI LLM] Lỗi khi xử lý batch cộng đồng: {e}. Fallback extractive.", flush=True)
                            failed_batch = future_to_batch[future]
                            for comm in failed_batch:
                                record, events = _summary_record(
                                    comm, mode="extractive",
                                    metadata_by_chunk=metadata_by_chunk,
                                    chunk_by_id=chunk_by_id,
                                    model_name="",
                                )
                                with save_lock:
                                    summary_records.append(record)
                                    trace_events.extend(events)
                                    new_completed_count += 1
                        with lock:
                            processed_count[0] += 1
                            completion_times.append(time.time())
                            if len(completion_times) > 20:
                                completion_times.pop(0)
                            if len(completion_times) >= 3:
                                recent_elapsed = completion_times[-1] - completion_times[0]
                                recent_count = len(completion_times) - 1
                                avg_time = recent_elapsed / recent_count if recent_count > 0 else 0
                            else:
                                elapsed = time.time() - start_time
                                avg_time = elapsed / processed_count[0] if processed_count[0] > 0 else 0
                            rem_items = len(batches) - processed_count[0]
                            eta_sec = avg_time * rem_items
                            if eta_sec > 3600:
                                eta_str = f"{int(eta_sec // 3600)}h {int((eta_sec % 3600) // 60)}m"
                            elif eta_sec > 60:
                                eta_str = f"{int(eta_sec // 60)}m {int(eta_sec % 60)}s"
                            else:
                                eta_str = f"{int(eta_sec)}s"
                            print(
                                f"-> [LLM batch] [{processed_count[0]}/{len(batches)}] Đã xử lý batch | Avg: {avg_time:.2f}s | ETA: {eta_str}",
                                flush=True,
                            )

        print(f"[Phân loại] Tổng số cụm cần xử lý mới: {total_to_process}", flush=True)
        print(f"  - Nhóm tóm tắt bằng LLM batch: {total_llm} cụm | backend={backend} | model={model} | batch_size={batch_size}", flush=True)
        print(f"  - Nhóm tóm tắt Offline (Extractive): {total_ext} cụm", flush=True)
        print(f"[Tiến trình] Bắt đầu xử lý song song cả 2 nhóm...", flush=True)

        # Chạy song song 2 luồng lớn
        thread_ext = threading.Thread(target=run_extractive_process)
        thread_llm = threading.Thread(target=run_llm_process)

        thread_ext.start()
        thread_llm.start()

        thread_ext.join()
        thread_llm.join()

    # Sắp xếp các bản ghi tóm tắt theo ID cộng đồng để nhất quán
    summary_records.sort(key=lambda x: x.get("community_id", ""))

    save_json(paths["summary_store"], summary_records)
    
    try:
        build_community_embeddings(storage_dir=storage_dir, summary_records=summary_records)
    except Exception as e:
        print(f"[Warning] Bỏ qua lỗi sinh embedding cộng đồng: {e}")

    trace_events.append(
        {
            "event": "community_summary_build_completed",
            "mode": normalized_mode,
            "community_count": len(summary_records),
            "output": str(paths["summary_store"]),
        }
    )
    _write_trace(paths["trace"], trace_events)

    return {
        "paths": paths,
        "mode": normalized_mode,
        "model": model if normalized_mode == "llm" else "",
        "backend": backend if normalized_mode == "llm" else "",
        "batch_size": batch_size if normalized_mode == "llm" else 0,
        "community_count": len(summary_records),
        "summary_store": summary_records,
        "trace_events": trace_events,
    }
