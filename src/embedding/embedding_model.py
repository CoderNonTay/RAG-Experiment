from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from ..common.env import get_env, load_project_env
from ..common.llm_service import embed_texts, openai_embedding_model, openai_ready
from ..common.storage_paths import ensure_storage_layout, store_path, storage_root, trace_path
from ..common.tracing import Tracer
from ..common.utils import append_jsonl, ensure_dir, load_json, save_json, shorten_text


DEFAULT_EMBEDDING_BACKEND = "openai"
EVIDENCE_PREVIEW_LIMIT = 500
PREVIEW_EMBEDDING_LIMIT = 5


def embedding_storage_dir(storage_dir: str | Path | None = None) -> Path:
    return storage_root(storage_dir)


def embedding_storage_paths(storage_dir: str | Path | None = None) -> dict[str, Path]:
    root = embedding_storage_dir(storage_dir)
    return {
        "storage_dir": root,
        "chunk_store": store_path("chunks", root),
        "embeddings": store_path("embeddings", root),
        "embedding_store": store_path("embeddings", root).parent / "embedding_store.json",
        "embedding_preview": store_path("embedding_preview", root),
        "embedding_index": store_path("embedding_index", root),
        "embedding_index_backup": store_path("embedding_index", root).parent / "embedding_index.old.json",
        "embedding_store_backup": store_path("embeddings", root).parent / "embedding_store.old.json",
        "build_trace": trace_path("embedding_build_trace.jsonl", root),
        "retrieval_trace": trace_path("retrieval_trace.jsonl", root),
    }


def resolve_chunk_store_path(input_path: str | Path | None = None, storage_dir: str | Path | None = None) -> Path:
    if input_path is not None:
        target = Path(input_path)
        if target.is_dir():
            if target.name == "stores":
                return target / "chunk_store.json"
            return store_path("chunks", target)
        return target
    return embedding_storage_paths(storage_dir)["chunk_store"]


def load_chunk_store(input_path: str | Path | None = None, storage_dir: str | Path | None = None) -> list[dict[str, Any]]:
    path = resolve_chunk_store_path(input_path, storage_dir)
    rows = load_json(path, default=[]) or []
    if not isinstance(rows, list):
        return []
    return rows


def _sentence_transformers_available() -> bool:
    return importlib.util.find_spec("sentence_transformers") is not None


# Cache model SentenceTransformer theo (model_name, device) để KHÔNG load lại model
# mỗi lần encode. Đây là nút thắt tốc độ lớn nhất khi eval (8 mode x N câu) hoặc
# khi Ragas gọi embed nhiều lần — load model nomic (~vài trăm MB) mỗi lần rất chậm.
_ST_MODEL_CACHE: dict[tuple[str, str], Any] = {}


def _get_sentence_transformer(model: str, device: str) -> Any:
    key = (model, device)
    encoder = _ST_MODEL_CACHE.get(key)
    if encoder is None:
        from sentence_transformers import SentenceTransformer  # type: ignore

        encoder = SentenceTransformer(model, trust_remote_code=True, device=device)
        _ST_MODEL_CACHE[key] = encoder
    return encoder


def resolve_embedding_backend() -> str:
    load_project_env()
    configured = get_env("EMBEDDING_BACKEND", "").strip().lower()
    if configured:
        return configured
    if openai_ready():
        return "openai"
    if _sentence_transformers_available():
        return "sentence-transformers"
    return DEFAULT_EMBEDDING_BACKEND


def resolve_embedding_model_name(backend: str | None = None) -> str:
    backend_name = (backend or resolve_embedding_backend()).strip().lower()
    if backend_name == "openai":
        return openai_embedding_model()
    if backend_name == "sentence-transformers":
        return get_env("SENTENCE_TRANSFORMERS_MODEL", "all-MiniLM-L6-v2")
    if backend_name == "ollama":
        return get_env("OLLAMA_EMBEDDING_MODEL", "qwen3-embedding:4b")
    return get_env("EMBEDDING_MODEL_NAME", "embedding-default")


def _chunk_embedding_text(chunk: dict[str, Any]) -> str:
    # Ghép section_title vào trước text: với văn bản luật, số Điều/Chương nằm ở
    # section_title chứ không trong text, nên không ghép thì query "Điều 6..." không
    # khớp được chunk nội dung điều đó.
    section = str(chunk.get("section_title") or "").strip()
    text = str(chunk.get("text") or "").strip()
    return f"{section}\n{text}" if section else text


def encode_texts(texts: list[str], backend: str | None = None, model_name: str | None = None) -> list[list[float]]:
    load_project_env()
    backend_name = (backend or resolve_embedding_backend()).strip().lower()
    model = model_name or resolve_embedding_model_name(backend_name)

    if backend_name == "openai":
        return embed_texts(texts, model=model)

    if backend_name == "sentence-transformers":
        if not _sentence_transformers_available():
            raise RuntimeError(
                "sentence-transformers is not installed. Install it or set EMBEDDING_BACKEND=openai."
            )
        import torch
        device = get_env("EMBEDDING_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
        encoder = _get_sentence_transformer(model, device)
        embeddings = encoder.encode(
            texts,
            batch_size=8,
            normalize_embeddings=False,
            # Chỉ hiện progress bar cho batch lớn; encode 1 query không cần.
            show_progress_bar=len(texts) > 50,
        )
        return embeddings.tolist()

    if backend_name == "ollama":
        return _embed_ollama(texts, model)

    raise ValueError(f"Unsupported embedding backend: {backend_name}")


def _embed_ollama(texts: list[str], model: str) -> list[list[float]]:
    import time

    import httpx

    base_url = get_env("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    url = f"{base_url}/api/embed"
    try:
        batch_size = max(1, int(get_env("EMBEDDING_BATCH_SIZE", "16")))
    except ValueError:
        batch_size = 16

    all_embeddings: list[list[float]] = []
    batches = [texts[i : i + batch_size] for i in range(0, len(texts), batch_size)]
    for batch_idx, batch in enumerate(batches):
        for attempt in range(5):
            try:
                resp = httpx.post(url, json={"model": model, "input": batch}, timeout=300)
                resp.raise_for_status()
                data = resp.json().get("embeddings")
                if not data or len(data) != len(batch):
                    raise RuntimeError(
                        f"Ollama trả embeddings không khớp (got={len(data) if data else 0}, expected {len(batch)})"
                    )
                all_embeddings.extend(data)
                if batch_idx % 20 == 0:
                    print(f"[Embed-Ollama] Batch {batch_idx}/{len(batches)} OK ({len(batch)} vec)", flush=True)
                break
            except Exception as exc:
                if attempt < 4:
                    print(f"\n[Embed-Ollama] Batch {batch_idx} lỗi, retry sau {3*(attempt+1)}s: {str(exc)[:120]}", flush=True)
                    time.sleep(3 * (attempt + 1))
                else:
                    raise
    return all_embeddings


def _write_build_trace_event(path: Path, event: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")


def _embedding_index_contains_vectors(path: Path) -> bool:
    raw = load_json(path, default=None)
    if raw is None:
        return False
    if isinstance(raw, dict):
        return "embeddings" in raw or "embedding" in raw
    if isinstance(raw, list):
        return any(isinstance(record, dict) and "embedding" in record for record in raw)
    return True


def _backup_legacy_embedding_files(paths: dict[str, Path]) -> dict[str, str]:
    backups: dict[str, str] = {}

    index_path = paths["embedding_index"]
    if index_path.exists() and _embedding_index_contains_vectors(index_path):
        ensure_dir(paths["embedding_index_backup"].parent)
        shutil.copy2(index_path, paths["embedding_index_backup"])
        backups["embedding_index"] = str(paths["embedding_index_backup"])

    store_path = paths["embedding_store"]
    if store_path.exists():
        ensure_dir(paths["embedding_store_backup"].parent)
        shutil.copy2(store_path, paths["embedding_store_backup"])
        store_path.unlink()
        backups["embedding_store"] = str(paths["embedding_store_backup"])

    return backups


def _build_embedding_index_records(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for row, chunk in enumerate(chunks):
        records.append(
            {
                "row": row,
                "chunk_id": chunk.get("chunk_id", ""),
                "doc_id": chunk.get("doc_id", ""),
                "doc_title": chunk.get("doc_title") or chunk.get("title", ""),
                "section_title": chunk.get("section_title", ""),
                "source_file": chunk.get("source_file", ""),
                "word_count": int(chunk.get("word_count") or 0),
            }
        )
    return records


def _build_embedding_preview(
    index_records: list[dict[str, Any]],
    matrix: np.ndarray,
    backend: str,
    model_name: str,
) -> list[dict[str, Any]]:
    preview_records: list[dict[str, Any]] = []
    for record, vector in zip(index_records[:PREVIEW_EMBEDDING_LIMIT], matrix[:PREVIEW_EMBEDDING_LIMIT]):
        preview_records.append(
            {
                **record,
                "embedding": vector.tolist(),
                "backend": backend,
                "model_name": model_name,
                "preview_only": True,
            }
        )
    return preview_records


def _load_latest_build_metadata(storage_dir: str | Path | None = None) -> dict[str, str]:
    paths = embedding_storage_paths(storage_dir)
    backend = resolve_embedding_backend()
    model_name = resolve_embedding_model_name(backend)
    trace_path = paths["build_trace"]
    if not trace_path.exists():
        return {"backend": backend, "model_name": model_name}

    latest: dict[str, Any] | None = None
    for line in trace_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict) and event.get("event") == "embedding_build_completed":
            latest = event

    if latest:
        backend = str(latest.get("embedding_backend") or latest.get("backend") or backend)
        model_name = str(latest.get("model_name") or model_name)
    return {"backend": backend, "model_name": model_name}


def build_embedding_artifacts(
    input_path: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    paths = embedding_storage_paths(output_dir)
    ensure_storage_layout(paths["storage_dir"])
    step = "load_chunks"

    try:
        chunk_store_path = resolve_chunk_store_path(input_path, output_dir)
        chunks = load_chunk_store(input_path=input_path, storage_dir=output_dir)
        if not chunks:
            raise FileNotFoundError(f"No chunks found at {chunk_store_path}")
        if chunk_store_path.resolve() != paths["chunk_store"].resolve():
            save_json(paths["chunk_store"], chunks)

        step = "resolve_backend"
        backend = resolve_embedding_backend()
        model_name = resolve_embedding_model_name(backend)

        # Precompute indexing information to save memory
        index_records = _build_embedding_index_records(chunks)
        chunk_ids = {str(chunk.get("chunk_id", "")) for chunk in chunks if chunk.get("chunk_id")}
        chunk_count = len(chunks)
        texts = [_chunk_embedding_text(chunk) for chunk in chunks]

        # Free chunk list memory immediately
        import gc
        del chunks
        gc.collect()

        step = "encode_chunks"
        embeddings = encode_texts(texts, backend=backend, model_name=model_name)
        if len(embeddings) != chunk_count:
            raise RuntimeError("Embedding count does not match chunk count.")

        matrix = np.asarray(embeddings, dtype=np.float32)
        if matrix.ndim != 2:
            raise RuntimeError(f"Expected a 2D embedding matrix, got shape {matrix.shape}.")

        # Free text list memory
        del texts
        gc.collect()

        step = "write_artifacts"
        backups = _backup_legacy_embedding_files(paths)
        ensure_dir(paths["embeddings"].parent)
        ensure_dir(paths["embedding_index"].parent)
        ensure_dir(paths["embedding_preview"].parent)
        np.save(paths["embeddings"], matrix)
        save_json(paths["embedding_index"], index_records)
        save_json(paths["embedding_preview"], _build_embedding_preview(index_records, matrix, backend, model_name))

        step = "validate_artifacts"
        validation = validate_embedding_storage(
            output_dir, 
            raise_on_error=True,
            chunk_ids=chunk_ids,
            chunk_count=chunk_count
        )

        event = {
            "event": "embedding_build_completed",
            "num_chunks": chunk_count,
            "embedding_dim": int(matrix.shape[1]) if matrix.size else 0,
            "embedding_backend": backend,
            "model_name": model_name,
            "output_embeddings": str(paths["embeddings"]),
            "output_index": str(paths["embedding_index"]),
            "backup_files": backups,
        }
        _write_build_trace_event(paths["build_trace"], event)

        return {
            "embedding_index": index_records,
            "embedding_matrix_shape": tuple(int(value) for value in matrix.shape),
            "paths": paths,
            "chunk_store_path": str(chunk_store_path),
            "backend": backend,
            "model_name": model_name,
            "chunk_count": chunk_count,
            "embedding_dim": int(matrix.shape[1]) if matrix.size else 0,
            "validation": validation,
            "backup_files": backups,
        }
    except Exception as exc:
        _write_build_trace_event(
            paths["build_trace"],
            {
                "event": "embedding_build_failed",
                "error": str(exc),
                "step": step,
            },
        )
        raise


def load_embedding_matrix(storage_dir: str | Path | None = None) -> np.ndarray:
    paths = embedding_storage_paths(storage_dir)
    if not paths["embeddings"].exists():
        raise FileNotFoundError(f"Missing embedding matrix: {paths['embeddings']}")
    return np.load(paths["embeddings"])


def load_embedding_store(storage_dir: str | Path | None = None) -> list[dict[str, Any]]:
    """Compatibility helper: returns the small debug preview, not the full vector store."""
    paths = embedding_storage_paths(storage_dir)
    rows = load_json(paths["embedding_preview"], default=[]) or []
    if not isinstance(rows, list):
        return []
    return rows


def load_embedding_index(storage_dir: str | Path | None = None) -> list[dict[str, Any]]:
    paths = embedding_storage_paths(storage_dir)
    rows = load_json(paths["embedding_index"], default=[]) or []
    if not isinstance(rows, list):
        return []
    return rows


def validate_embedding_storage(
    storage_dir: str | Path | None = None,
    raise_on_error: bool = True,
    chunk_ids: set[str] | None = None,
    chunk_count: int | None = None,
) -> dict[str, Any]:
    paths = embedding_storage_paths(storage_dir)
    errors: list[str] = []

    if chunk_ids is None or chunk_count is None:
        chunks = load_chunk_store(storage_dir=storage_dir)
        chunk_ids = {str(chunk.get("chunk_id", "")) for chunk in chunks if chunk.get("chunk_id")}
        chunk_count = len(chunks)

    index_raw = load_json(paths["embedding_index"], default=None)
    if index_raw is None:
        errors.append(f"Missing embedding index: {paths['embedding_index']}")
        index_records: list[dict[str, Any]] = []
    elif not isinstance(index_raw, list):
        errors.append("embedding_index.json must be a list of row mapping records, not a vector payload.")
        index_records = []
    else:
        index_records = [record for record in index_raw if isinstance(record, dict)]
        if len(index_records) != len(index_raw):
            errors.append("embedding_index.json contains non-object records.")

    if not paths["embeddings"].exists():
        errors.append(f"Missing embedding matrix: {paths['embeddings']}")
        matrix = np.empty((0, 0), dtype=np.float32)
    else:
        try:
            matrix = np.load(paths["embeddings"])
        except Exception as exc:
            errors.append(f"Cannot load embeddings.npy: {exc}")
            matrix = np.empty((0, 0), dtype=np.float32)

    expected_rows = list(range(len(index_records)))
    actual_rows = [record.get("row") for record in index_records]
    if actual_rows != expected_rows:
        errors.append("embedding_index.json rows must be continuous from 0 to num_chunks - 1.")

    records_with_embedding = [
        str(record.get("chunk_id", record.get("row", ""))) for record in index_records if "embedding" in record
    ]
    if records_with_embedding:
        errors.append("embedding_index.json must not contain key 'embedding' in any record.")

    if matrix.ndim != 2:
        errors.append(f"embeddings.npy must be a 2D array, got shape {matrix.shape}.")
    elif matrix.shape[0] != len(index_records):
        errors.append(
            f"embeddings.npy row count ({matrix.shape[0]}) does not match embedding_index.json ({len(index_records)})."
        )

    if len(index_records) != chunk_count:
        errors.append(
            f"embedding_index.json record count ({len(index_records)}) does not match chunk_store.json ({chunk_count})."
        )

    missing_chunk_ids = [
        str(record.get("chunk_id", "")) for record in index_records if str(record.get("chunk_id", "")) not in chunk_ids
    ]
    if missing_chunk_ids:
        preview = ", ".join(missing_chunk_ids[:5])
        errors.append(f"embedding_index.json has chunk_id values missing from chunk_store.json: {preview}")

    result = {
        "valid": not errors,
        "errors": errors,
        "num_chunks": chunk_count,
        "num_index_records": len(index_records),
        "embedding_shape": tuple(int(value) for value in matrix.shape),
        "embedding_dim": int(matrix.shape[1]) if matrix.ndim == 2 and matrix.shape[0] else 0,
    }
    if errors and raise_on_error:
        raise ValueError("Embedding storage validation failed: " + " | ".join(errors))
    return result


def ensure_embedding_storage(storage_dir: str | Path | None = None) -> dict[str, Any]:
    paths = embedding_storage_paths(storage_dir)
    missing_required = [
        path for path in [paths["embeddings"], paths["embedding_index"]] if not path.exists()
    ]
    if missing_required:
        return build_embedding_artifacts(output_dir=storage_dir)

    validation = validate_embedding_storage(storage_dir, raise_on_error=True)
    metadata = _load_latest_build_metadata(storage_dir)

    # Validate embedding dimension matches current model (detect stale embeddings from old model)
    stored_dim = validation["embedding_dim"]
    if stored_dim > 0:
        try:
            probe = encode_texts(["dimension check"])
            current_dim = len(probe[0]) if probe else 0
            if current_dim > 0 and current_dim != stored_dim:
                raise ValueError(
                    f"Embedding dimension mismatch: stored={stored_dim}, current model={current_dim}. "
                    f"Rebuild embeddings with: rtk python scripts/build_embeddings.py --force"
                )
        except ValueError:
            raise
        except Exception:
            pass  # probe failed (model offline) — skip validation, will catch at query time

    return {
        "embedding_matrix": load_embedding_matrix(storage_dir),
        "embedding_index": load_embedding_index(storage_dir),
        "paths": paths,
        "backend": metadata["backend"],
        "model_name": metadata["model_name"],
        "chunk_count": validation["num_index_records"],
        "embedding_dim": validation["embedding_dim"],
        "validation": validation,
    }


def _build_chunk_lookup(storage_dir: str | Path | None = None) -> dict[str, dict[str, Any]]:
    chunks = load_chunk_store(storage_dir=storage_dir)
    return {str(chunk.get("chunk_id", "")): chunk for chunk in chunks if chunk.get("chunk_id")}


def _query_embedding_preview(query: str) -> str:
    return shorten_text(query, 120)


def run_naive_dense_query(
    query: str,
    top_k: int = 3,
    storage_dir: str | Path | None = None,
    tracer: Tracer | None = None,
) -> dict[str, Any]:
    tracer = tracer or Tracer(name="naive_dense")
    storage = ensure_embedding_storage(storage_dir)
    index_records = storage["embedding_index"]
    matrix = storage["embedding_matrix"]
    chunk_lookup = _build_chunk_lookup(storage_dir)
    backend = str(storage.get("backend") or resolve_embedding_backend())
    model_name = str(storage.get("model_name") or resolve_embedding_model_name(backend))

    tracer.add(
        step="query_received",
        message="Received user query",
        input_data={"query": query, "top_k": top_k, "mode": "naive_dense"},
    )
    tracer.add(
        step="embedding_artifacts_loaded",
        message="Loaded embeddings.npy and embedding_index.json",
        output_data={
            "chunk_count": len(index_records),
            "embedding_shape": tuple(int(value) for value in matrix.shape),
            "embedding_backend": backend,
            "model_name": model_name,
        },
    )

    query_embedding = encode_texts([query], backend=backend, model_name=model_name)[0]
    query_vector = np.asarray(query_embedding, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError(f"embeddings.npy must be a 2D array, got shape {matrix.shape}.")
    if query_vector.shape[0] != matrix.shape[1]:
        raise ValueError(
            f"Query embedding dim ({query_vector.shape[0]}) does not match embeddings.npy dim ({matrix.shape[1]})."
        )

    tracer.add(
        step="query_embedded",
        message="Encoded query with the same embedding backend as the chunks",
        input_data={"query_preview": _query_embedding_preview(query)},
        output_data={"embedding_dim": int(query_vector.shape[0])},
    )

    scores = cosine_similarity(query_vector.reshape(1, -1), matrix).ravel().tolist()
    scored = sorted(enumerate(scores), key=lambda item: item[1], reverse=True)
    tracer.add(
        step="similarity_computed",
        message="Computed cosine similarity against all rows in embeddings.npy",
        input_data={"candidate_count": int(matrix.shape[0])},
        output_data={"scored_count": len(scored)},
    )

    top_rows: list[dict[str, Any]] = []
    selected_chunks: list[dict[str, Any]] = []
    for rank, (row_idx, score) in enumerate(scored[:top_k], start=1):
        index_record = index_records[row_idx]
        chunk_id = str(index_record.get("chunk_id", ""))
        chunk = chunk_lookup.get(chunk_id, {})
        text = str(chunk.get("text") or "")
        preview = shorten_text(text, EVIDENCE_PREVIEW_LIMIT)
        doc_title = str(index_record.get("doc_title") or chunk.get("doc_title") or chunk.get("title", ""))
        row = {
            "rank": rank,
            "score": round(float(score), 6),
            "row": row_idx,
            "chunk_id": chunk_id,
            "doc_id": index_record.get("doc_id", ""),
            "doc_title": doc_title,
            "section_title": index_record.get("section_title", ""),
            "preview": preview,
            "text_preview": preview,
            "text": text,
            "backend": backend,
            "model_name": model_name,
        }
        top_rows.append(row)
        selected_chunks.append(
            {
                "rank": rank,
                "score": row["score"],
                "row": row_idx,
                "chunk_id": chunk_id,
                "doc_id": row["doc_id"],
                "doc_title": row["doc_title"],
                "section_title": row["section_title"],
                "preview": preview,
            }
        )

    tracer.add(
        step="top_k_selected",
        message="Selected top-k chunks from dense retrieval",
        input_data={"top_k": top_k},
        output_data={"rows": [row["row"] for row in top_rows], "chunk_ids": [row["chunk_id"] for row in top_rows]},
    )

    retrieval_trace = {
        "query": query,
        "mode": "naive_dense",
        "embedding_backend": backend,
        "model_name": model_name,
        "top_k": top_k,
        "selected_chunks": selected_chunks,
        "scores": [round(float(score), 6) for _, score in scored[:top_k]],
    }
    append_jsonl(storage["paths"]["retrieval_trace"], retrieval_trace)

    context = "\n\n".join(
        f"[row {row['row']} | {row['chunk_id']}] {row['doc_title']} :: {row['section_title']}\n{row['text']}"
        for row in top_rows
    )
    tracer.add(
        step="context_assembled",
        message="Final dense retrieval context assembled",
        input_data={"retrieved_rows": [row["row"] for row in top_rows]},
        output_data={"context_length": len(context)},
    )

    return {
        "rag_type": "NaiveDenseRAG",
        "query": query,
        "backend": backend,
        "model_name": model_name,
        "retrieved_chunks": top_rows,
        "context": context,
        "trace": tracer.to_list(),
    }
