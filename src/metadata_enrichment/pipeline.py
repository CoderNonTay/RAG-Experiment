from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import json
import shutil
from typing import Any

from ..common.tokenizer import normalize_text
from ..common.storage_paths import ensure_storage_layout, store_path, storage_root, trace_path
from ..common.utils import append_jsonl, ensure_dir, load_json, project_root, save_json, shorten_text
from ..embedding.embedding_model import load_chunk_store, resolve_chunk_store_path
from .graph_store_builder import build_graph_artifact
from .llm_client import (
    DEFAULT_LLM_CONFIG,
    LLMClient,
    load_llm_config,
    parse_batch_metadata_json,
    parse_metadata_json,
    resolve_llm_runtime,
    validate_metadata_payload,
)
from .relation_utils import metadata_needs_relation_reenrichment


def metadata_storage_dir(storage_dir: str | Path | None = None) -> Path:
    return storage_root(storage_dir)


def metadata_storage_paths(storage_dir: str | Path | None = None) -> dict[str, Path]:
    root = metadata_storage_dir(storage_dir)
    return {
        "storage_dir": root,
        "chunk_store": store_path("chunks", root),
        "llm_metadata_store": store_path("metadata", root),
        "llm_metadata_store_backup": store_path("metadata", root).parent / "llm_metadata_store.old.json",
        "llm_metadata_trace": trace_path("llm_metadata_trace.jsonl", root),
        "llm_metadata_reenrich_trace": trace_path("llm_metadata_reenrich_trace.jsonl", root),
        "entity_index": store_path("entities", root),
        "graph_store": store_path("graph", root),
    }


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_metadata_config(config_path: str | Path | None = None, config: dict[str, Any] | None = None) -> dict[str, Any]:
    merged = load_llm_config(config_path)
    if config is not None:
        merged.update(config)
    return merged


def _normalize_metadata_record(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "chunk_id": str(record.get("chunk_id", "")).strip(),
        "doc_id": str(record.get("doc_id", "")).strip(),
        "section_title": str(record.get("section_title", "")).strip(),
        "metadata": record.get("metadata", {}),
        "backend": str(record.get("backend", "")).strip(),
        "created_at": str(record.get("created_at", "")).strip(),
    }


def _log_trace(paths: dict[str, Path], event: dict[str, Any], trace_key: str = "llm_metadata_trace") -> None:
    append_jsonl(paths[trace_key], event)


def _entity_sort_key(item: dict[str, Any]) -> tuple[int, int, str]:
    return (-int(item.get("mention_count", 0) or 0), -len(item.get("chunk_ids", []) or []), str(item.get("name", "")).lower())


def _relation_sort_key(item: dict[str, Any]) -> tuple[int, str, str, str]:
    return (-int(item.get("count", 0) or 0), str(item.get("source", "")).lower(), str(item.get("relation", "")).lower(), str(item.get("target", "")).lower())


def _dedupe_ordered(values: list[str]) -> list[str]:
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


def build_entity_index(metadata_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from .entity_extractor import is_generic_entity
    aggregated: dict[tuple[str, str], dict[str, Any]] = {}
    type_counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)

    for record in metadata_records:
        metadata = record.get("metadata", {}) or {}
        chunk_id = str(record.get("chunk_id", "")).strip()
        doc_id = str(record.get("doc_id", "")).strip()
        section_title = str(record.get("section_title", "")).strip()
        summary = str(metadata.get("summary", "")).strip()
        main_topic = str(metadata.get("main_topic", "")).strip()

        for entity in metadata.get("entities", []) or []:
            if not isinstance(entity, dict):
                continue
            name = str(entity.get("name", "")).strip()
            entity_type = str(entity.get("type", "")).strip() or "topic"
            if not name:
                continue
            # Lọc entity generic (danh từ vai trò pháp lý/tài chính) để không
            # làm ngập bucket retrieval (vd "company", "borrower").
            if is_generic_entity(name):
                continue
            key = (normalize_text(name) or name.lower(), entity_type.lower())
            if key not in aggregated:
                aggregated[key] = {
                    "entity_id": "",
                    "name": name,
                    "type": entity_type,
                    "chunk_ids": [],
                    "doc_ids": [],
                    "section_titles": [],
                    "mention_count": 0,
                    "summary": "",
                    "main_topics": [],
                }
            row = aggregated[key]
            row["chunk_ids"].append(chunk_id)
            row["doc_ids"].append(doc_id)
            row["section_titles"].append(section_title)
            row["mention_count"] += 1
            if summary and len(summary) > len(str(row.get("summary", ""))):
                row["summary"] = summary
            if main_topic:
                row["main_topics"].append(main_topic)
            type_counts[key][entity_type] += 1

    rows: list[dict[str, Any]] = []
    for key, row in aggregated.items():
        entity_id = f"ent_{len(rows) + 1:03d}"
        types = type_counts[key]
        row["entity_id"] = entity_id
        row["chunk_ids"] = _dedupe_ordered(row["chunk_ids"])
        row["doc_ids"] = _dedupe_ordered(row["doc_ids"])
        row["section_titles"] = _dedupe_ordered(row["section_titles"])
        row["main_topics"] = _dedupe_ordered(row["main_topics"])
        if types:
            row["type"] = types.most_common(1)[0][0]
        rows.append(row)

    rows.sort(key=_entity_sort_key)
    for idx, row in enumerate(rows, start=1):
        row["entity_id"] = f"ent_{idx:03d}"
    return rows


def build_graph_store(metadata_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from .entity_extractor import is_generic_entity
    aggregated: dict[tuple[str, str, str], dict[str, Any]] = {}

    for record in metadata_records:
        metadata = record.get("metadata", {}) or {}
        chunk_id = str(record.get("chunk_id", "")).strip()
        doc_id = str(record.get("doc_id", "")).strip()
        section_title = str(record.get("section_title", "")).strip()
        for relation in metadata.get("relations", []) or []:
            if not isinstance(relation, dict):
                continue
            source = str(relation.get("source", "")).strip()
            relation_name = str(relation.get("relation", "")).strip()
            target = str(relation.get("target", "")).strip()
            evidence = str(relation.get("evidence", "")).strip()
            if not source or not relation_name or not target:
                continue
            # Bỏ quan hệ có đầu/cuối là entity generic để graph không bị nhiễu.
            if is_generic_entity(source) or is_generic_entity(target):
                continue
            key = (normalize_text(source) or source.lower(), normalize_text(relation_name) or relation_name.lower(), normalize_text(target) or target.lower())
            if key not in aggregated:
                aggregated[key] = {
                    "relation_id": "",
                    "source": source,
                    "relation": relation_name,
                    "target": target,
                    "evidence": shorten_text(evidence, 220),
                    "chunk_ids": [],
                    "doc_ids": [],
                    "section_titles": [],
                    "count": 0,
                }
            row = aggregated[key]
            row["chunk_ids"].append(chunk_id)
            row["doc_ids"].append(doc_id)
            row["section_titles"].append(section_title)
            row["count"] += 1
            if evidence and len(evidence) > len(str(row.get("evidence", ""))):
                row["evidence"] = shorten_text(evidence, 220)

    rows = list(aggregated.values())
    rows.sort(key=_relation_sort_key)
    for idx, row in enumerate(rows, start=1):
        row["relation_id"] = f"rel_{idx:03d}"
        row["chunk_ids"] = _dedupe_ordered(row["chunk_ids"])
        row["doc_ids"] = _dedupe_ordered(row["doc_ids"])
        row["section_titles"] = _dedupe_ordered(row["section_titles"])
    return rows


class ActiveClient:
    """Client wrapper với Half-Open Circuit Breaker.

    Trạng thái:
        ACTIVE     → Hoạt động bình thường
        OPEN       → Bị ngắt do lỗi liên tiếp, đang chờ cooldown
        HALF_OPEN  → Đang thử phục hồi (1 chunk test)

    Flow:
        ACTIVE --[3 lỗi liên tiếp]--> OPEN --[hết cooldown]--> HALF_OPEN
        HALF_OPEN --[thành công]--> ACTIVE
        HALF_OPEN --[thất bại]--> OPEN (cooldown x2)
    """

    STATE_ACTIVE = "active"
    STATE_OPEN = "open"
    STATE_HALF_OPEN = "half_open"

    INITIAL_COOLDOWN = 60      # Cooldown đầu tiên: 60 giây
    MAX_COOLDOWN = 300         # Cooldown tối đa: 5 phút
    MAX_RECOVERY_ATTEMPTS = 5  # Tối đa 5 lần thử phục hồi trước khi bỏ hẳn

    def __init__(self, backend: str, model: str, client_instance: Any, config: dict[str, Any] | None = None):
        self.backend = backend
        self.model = model
        self.client = client_instance
        self.consecutive_failures = 0
        self.state = self.STATE_ACTIVE
        self._config = config or {}
        self._token_refreshed = False
        self.cooldown_until: float = 0.0    # Epoch timestamp khi hết cooldown
        self.cooldown_seconds: int = self.INITIAL_COOLDOWN
        self.recovery_attempts: int = 0

    @property
    def is_active(self) -> bool:
        """Tương thích ngược: True nếu đang ACTIVE hoặc HALF_OPEN."""
        return self.state in (self.STATE_ACTIVE, self.STATE_HALF_OPEN)

    @is_active.setter
    def is_active(self, value: bool) -> None:
        """Tương thích ngược với code cũ."""
        if value:
            self.state = self.STATE_ACTIVE
        else:
            self.trip_circuit()

    def has_any_hope(self) -> bool:
        """Kiểm tra xem client này còn hy vọng phục hồi không."""
        # Cho phép phục hồi vô số lần
        return True

    def trip_circuit(self) -> None:
        """Kích hoạt circuit breaker → OPEN với cooldown."""
        import time
        self.state = self.STATE_OPEN
        self.cooldown_until = time.time() + self.cooldown_seconds
        self._token_refreshed = False

    def is_cooldown_expired(self) -> bool:
        """Kiểm tra cooldown đã hết chưa."""
        import time
        return self.state == self.STATE_OPEN and time.time() >= self.cooldown_until

    def enter_half_open(self) -> None:
        """Chuyển sang HALF_OPEN để thử phục hồi."""
        self.state = self.STATE_HALF_OPEN
        self.recovery_attempts += 1

    def recover(self) -> None:
        """Phục hồi thành công → trở về ACTIVE."""
        self.state = self.STATE_ACTIVE
        self.consecutive_failures = 0
        self.cooldown_seconds = self.INITIAL_COOLDOWN
        self.recovery_attempts = 0
        self._token_refreshed = False

    def fail_recovery(self) -> None:
        """Phục hồi thất bại → quay về OPEN với cooldown cố định 60s."""
        import time
        self.state = self.STATE_OPEN
        self.cooldown_seconds = self.INITIAL_COOLDOWN
        self.cooldown_until = time.time() + self.cooldown_seconds
        self._token_refreshed = False

    def is_permanently_dead(self) -> bool:
        """Kiểm tra đã vượt quá số lần phục hồi tối đa."""
        # Không bao giờ ngừng hẳn
        return False

    def try_refresh_vertex_token(self) -> bool:
        """Thử refresh Vertex AI token và tái tạo client."""
        if self.backend != "vertex":
            return False
        if self._token_refreshed:
            return False

        try:
            from ..common.vertex_utils import refresh_vertex_token
            # Đổi sang force=False để tận dụng token vừa được làm mới bởi client khác trong vòng 60s
            refresh_vertex_token(force=False)
            runtime = resolve_llm_runtime(self._config)
            self.client = runtime["client"]
            self._token_refreshed = True
            return True
        except Exception:
            return False

    def reset_token_refresh_flag(self) -> None:
        """Reset cờ refresh token sau khi xử lý thành công."""
        self._token_refreshed = False

    def status_label(self) -> str:
        """Nhãn trạng thái để hiển thị."""
        import time
        if self.state == self.STATE_ACTIVE:
            return "✅ Active"
        elif self.state == self.STATE_HALF_OPEN:
            return f"🔄 Đang thử phục hồi (lần {self.recovery_attempts})"
        else:
            remaining = max(0, int(self.cooldown_until - time.time()))
            return f"⏸️ Tạm ngừng (cooldown {remaining}s, lần thử {self.recovery_attempts})"


def enrich_metadata_storage(
    input_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    config_path: str | Path | None = None,
    config: dict[str, Any] | None = None,
    client: LLMClient | None = None,
    retry_on_parse_error: bool | None = None,
    max_chunks: int | None = None,
    only_missing_relations: bool = False,
    workers: int = 1,
) -> dict[str, Any]:
    paths = metadata_storage_paths(output_dir)
    ensure_storage_layout(paths["storage_dir"])

    # Theo dõi số lần lỗi theo lô của từng chunk_id để tránh vòng lặp vô hạn
    batch_failures_tracker: dict[str, int] = {}

    chunk_store_path = resolve_chunk_store_path(input_path, output_dir)
    chunks = load_chunk_store(input_path=input_path, storage_dir=output_dir)
    if not chunks:
        raise FileNotFoundError(f"No chunks found at {chunk_store_path}")
    if chunk_store_path.resolve() != paths["chunk_store"].resolve():
        save_json(paths["chunk_store"], chunks)

    config_data = _load_metadata_config(config_path=config_path, config=config)
    if max_chunks is not None:
        config_data["max_chunks"] = max_chunks
    if retry_on_parse_error is not None:
        config_data["retry_on_parse_error"] = retry_on_parse_error

    # Phân giải danh sách backends và models
    backends = config_data.get("backends")
    models = config_data.get("models")
    if not backends:
        backends = [config_data.get("backend", "mock")]
    if not models:
        models = [config_data.get("model", "gpt-4o-mini")]

    max_len = max(len(backends), len(models))
    backends = (backends + [backends[-1]] * max_len)[:max_len]
    models = (models + [models[-1]] * max_len)[:max_len]

    # Tự động refresh Vertex AI token trước khi tạo client (nếu cần)
    has_vertex = any(
        b.strip().lower() in {"vertex", "vertex_ai", "vertex-ai"}
        for b in backends
    )
    if has_vertex:
        try:
            from ..common.vertex_utils import refresh_vertex_token
            new_token = refresh_vertex_token()
            print(f"[INFO] Đã làm mới Vertex AI token thành công.", flush=True)
        except Exception as vex:
            print(
                f"[WARNING] Không thể làm mới Vertex AI token: {vex}\n"
                f"         Sẽ sử dụng token hiện tại trong .env (có thể đã hết hạn).",
                flush=True,
            )

    # Khởi tạo các ActiveClient với số lượng instances song song tùy chọn
    active_clients = []
    print("\n[INFO] Đang cấu hình số luồng chạy song song cho từng backend:", flush=True)
    for b, m in zip(backends, models):
        backend_clean = b.strip().lower()
        if backend_clean == "ollama":
            num_instances = 1  # Ollama local chạy 1 luồng duy nhất để tránh nghẽn phần cứng
            print(f"  - Ollama ({m}): 1 luồng duy nhất", flush=True)
        elif backend_clean in {"mock", "offline"}:
            num_instances = 1
            print(f"  - Mock ({m}): 1 luồng duy nhất", flush=True)
        else:
            num_instances = 15  # Tất cả các cloud backend khác chạy song song 15 luồng theo yêu cầu của bạn
            print(f"  - {b.upper()} ({m}): 15 luồng song song", flush=True)
            
        for i in range(num_instances):
            if client is not None:
                active_clients.append(ActiveClient(
                    getattr(client, "backend", b),
                    getattr(client, "model", m),
                    client,
                    config={**config_data, "backend": b, "model": m},
                ))
            else:
                single_config = {**config_data, "backend": b, "model": m}
                runtime = resolve_llm_runtime(single_config)
                active_clients.append(ActiveClient(
                    runtime["backend"],
                    runtime["model"],
                    runtime["client"],
                    config=single_config,
                ))

    import queue
    client_queue = queue.Queue()
    for c in active_clients:
        client_queue.put(c)

    metadata_store_path = paths["llm_metadata_store"]
    existing_records = []
    
    if metadata_store_path.exists():
        # Đọc nội dung file dưới dạng chuỗi để kiểm tra tính hợp lệ và backup
        try:
            with open(metadata_store_path, "r", encoding="utf-8") as f:
                content = f.read()
        except Exception as e:
            content = ""
            print(f"[ERROR] Không thể đọc file metadata store: {e}")
            
        if content.strip():
            is_valid_json = False
            try:
                existing_records_raw = json.loads(content)
                is_valid_json = True
                print(f"[INFO] File metadata store hợp lệ, tìm thấy {len(existing_records_raw)} records.")
            except json.JSONDecodeError as e:
                print(f"[WARNING] Phát hiện file metadata store bị lỗi JSON tại vị trí {e.pos}.")
                
            if is_valid_json:
                # Nếu file hợp lệ, tiến hành tạo backup an toàn sang .old.json trước khi tiếp tục
                try:
                    shutil.copy2(metadata_store_path, paths["llm_metadata_store_backup"])
                    print(f"[INFO] Đã tạo file sao lưu an toàn tại: {paths['llm_metadata_store_backup'].name}")
                except Exception as exc_bak:
                    print(f"[WARNING] Không thể tạo file sao lưu: {exc_bak}")
                
                existing_records = [
                    _normalize_metadata_record(record)
                    for record in existing_records_raw
                    if isinstance(record, dict)
                ]
            else:
                # Nếu file hỏng cú pháp, lưu bản gốc lỗi lại thành .corrupted
                corrupted_backup_path = metadata_store_path.with_name(metadata_store_path.name + ".corrupted")
                try:
                    shutil.copy2(metadata_store_path, corrupted_backup_path)
                    print(f"[CẢNH BÁO] Đã lưu bản sao lưu file bị lỗi tại: {corrupted_backup_path.name}")
                except Exception as exc_corrupt:
                    print(f"[WARNING] Không thể tạo bản sao lưu file lỗi: {exc_corrupt}")
                
                # Cố gắng khôi phục dữ liệu tối đa từ file lỗi bằng tìm kiếm ngược
                print("[INFO] Đang tiến hành khôi phục tự động dữ liệu từ file bị lỗi...")
                pos = min(e.pos, len(content) - 1)
                fixed_data = None
                while pos > 0:
                    pos = content.rfind('}', 0, pos)
                    if pos == -1:
                        break
                    candidate = content[:pos + 1] + "\n]"
                    try:
                        fixed_data = json.loads(candidate)
                        break
                    except json.JSONDecodeError:
                        pos -= 1
                
                if fixed_data is not None:
                    print(f"[THÀNH CÔNG] Đã khôi phục thành công {len(fixed_data)} records từ file bị lỗi.")
                    existing_records = [
                        _normalize_metadata_record(record)
                        for record in fixed_data
                        if isinstance(record, dict)
                    ]
                    # Lưu lại file đã khôi phục (sử dụng save_json để ghi file nguyên tử)
                    try:
                        save_json(metadata_store_path, existing_records)
                        print(f"[INFO] Đã ghi đè file store đã khôi phục: {metadata_store_path.name}")
                    except Exception as exc_write:
                        print(f"[WARNING] Không thể ghi file store đã khôi phục: {exc_write}")
                else:
                    print("[LỖI] Không thể khôi phục dữ liệu từ file bị lỗi. Sẽ bắt đầu chạy từ đầu (0 records).")
                    existing_records = []

    existing_by_chunk = {
        record["chunk_id"]: record
        for record in existing_records
        if record["chunk_id"]
    }

    metadata_records: list[dict[str, Any]] = []
    replacement_records: dict[str, dict[str, Any]] = {}
    
    if not only_missing_relations:
        for record in existing_records:
            metadata_records.append(record)


    if only_missing_relations:
        candidate_chunks = [
            chunk
            for chunk in chunks
            if str(chunk.get("chunk_id") or "").strip() not in existing_by_chunk
            or metadata_needs_relation_reenrichment(
                existing_by_chunk[str(chunk.get("chunk_id") or "").strip()].get("metadata")
            )
        ]
        trace_key = "llm_metadata_reenrich_trace"
    else:
        candidate_chunks = [
            chunk
            for chunk in chunks
            if str(chunk.get("chunk_id") or "").strip() not in existing_by_chunk
        ]
        trace_key = "llm_metadata_trace"

    max_items = int(config_data.get("max_chunks", DEFAULT_LLM_CONFIG["max_chunks"]))
    chunks_to_process = candidate_chunks[:max_items] if max_items > 0 else candidate_chunks

    if only_missing_relations and paths["llm_metadata_store"].exists():
        shutil.copy2(paths["llm_metadata_store"], paths["llm_metadata_store_backup"])

    # Log sự kiện bắt đầu chạy
    _log_trace(
        paths,
        {
            "event": "reenrich_run_started" if only_missing_relations else "run_started",
            "requested_backend": ", ".join(backends),
            "effective_backend": ", ".join(c.backend for c in active_clients),
            "model": ", ".join(c.model for c in active_clients),
            "chunk_count": len(chunks_to_process),
            "candidate_chunk_count": len(candidate_chunks),
            "total_chunks_available": len(chunks),
            "fallback_reason": "",
            "only_missing_relations": only_missing_relations,
            "mock_relation_quality_warning": (
                "Mock mode uses heuristic relations and is not equivalent to semantic LLM extraction."
                if any(c.backend == "mock" for c in active_clients)
                else ""
            ),
        },
        trace_key=trace_key,
    )

    import time
    start_time = time.time()
    total_to_process = len(chunks_to_process)

    # Quản lý công việc bằng Queue theo batch thật, không cắt lẻ từng chunk
    effective_batch_size = max(
        1,
        min(
            int(getattr(c.client, "batch_size", 1) or 1)
            for c in active_clients
            if getattr(c.client, "batch_size", 1)
        ),
    )
    task_queue = queue.Queue()
    for start in range(0, len(chunks_to_process), effective_batch_size):
        task_queue.put(chunks_to_process[start : start + effective_batch_size])
    print(
        f"[INFO] Batch metadata enrichment: batch_size={effective_batch_size}, batch_count={task_queue.qsize()}",
        flush=True,
    )

    import threading
    lock = threading.Lock()
    processed_count = [0]
    failures_count = [0]
    parse_failures_count = [0]
    completion_times: list[float] = []
    fatal_errors: list[str] = []
    strict_batch_min_size = int(config_data.get("strict_batch_min_size", 0) or 0)
    strict_batch_fail_fast = bool(config_data.get("strict_batch_fail_fast", strict_batch_min_size > 0))
    batch_min_completion_ratio = float(config_data.get("batch_min_completion_ratio", 0.0) or 0.0)
    batch_output_tokens_per_chunk = int(config_data.get("batch_output_tokens_per_chunk", 700) or 700)
    max_batch_output_tokens = int(config_data.get("max_batch_output_tokens", 0) or 0)

    def _record_success(chunk, normalized_metadata, curr_client, attempts):
        """Lưu + log + ETA cho 1 chunk thành công (dùng chung cho cả single và batch)."""
        chunk_id = str(chunk.get("chunk_id", "")).strip()
        doc_id = str(chunk.get("doc_id", "")).strip()
        section_title = str(chunk.get("section_title", "")).strip()
        record = _normalize_metadata_record(
            {
                "chunk_id": chunk_id,
                "doc_id": doc_id,
                "section_title": section_title,
                "metadata": normalized_metadata,
                "backend": curr_client.backend,
                "created_at": _utc_now_iso(),
            }
        )

        with lock:
            processed_count[0] += 1

            if only_missing_relations:
                replacement_records[chunk_id] = record
                if processed_count[0] % 10 == 0 or processed_count[0] == total_to_process:
                    temp_records = []
                    seen_chunk_ids = set()
                    for c in chunks:
                        c_id = str(c.get("chunk_id") or "").strip()
                        rec = replacement_records.get(c_id) or existing_by_chunk.get(c_id)
                        if rec is not None:
                            temp_records.append(rec)
                            seen_chunk_ids.add(c_id)
                    for rec in existing_records:
                        if rec["chunk_id"] and rec["chunk_id"] not in seen_chunk_ids:
                            temp_records.append(rec)
                    save_json(paths["llm_metadata_store"], temp_records)
            else:
                metadata_records.append(record)
                if processed_count[0] % 10 == 0 or processed_count[0] == total_to_process:
                    save_json(paths["llm_metadata_store"], metadata_records)

            completion_times.append(time.time())
            if len(completion_times) > 50:
                completion_times.pop(0)

            if len(completion_times) >= 5:
                recent_elapsed = completion_times[-1] - completion_times[0]
                recent_count = len(completion_times) - 1
                avg_time = recent_elapsed / recent_count if recent_count > 0 else 0
            else:
                elapsed = time.time() - start_time
                avg_time = elapsed / processed_count[0] if processed_count[0] > 0 else 0

            rem_chunks = total_to_process - processed_count[0]
            eta_sec = avg_time * rem_chunks
            if eta_sec > 3600:
                eta_str = f"{int(eta_sec // 3600)}h {int((eta_sec % 3600) // 60)}m"
            elif eta_sec > 60:
                eta_str = f"{int(eta_sec // 60)}m {int(eta_sec % 60)}s"
            else:
                eta_str = f"{int(eta_sec)}s"

            avg_str = f"{avg_time:.2f}s"
            print(
                f"-> [{processed_count[0]}/{total_to_process}] Xử lý chunk: {chunk_id} "
                f"({curr_client.backend}/{curr_client.model}) "
                f"| Avg: {avg_str} | ETA: {eta_str}",
                flush=True,
            )

            _log_trace(
                paths,
                {
                    "event": "chunk_enriched",
                    "chunk_id": chunk_id,
                    "doc_id": doc_id,
                    "section_title": section_title,
                    "backend": curr_client.backend,
                    "model": curr_client.model,
                    "attempts": attempts,
                    "status": "success",
                    "summary_length": len(str(normalized_metadata.get("summary", ""))),
                    "keyword_count": len(normalized_metadata.get("keywords", []) or []),
                    "entity_count": len(normalized_metadata.get("entities", []) or []),
                    "relation_count": len(normalized_metadata.get("relations", []) or []),
                    "question_types_supported": normalized_metadata.get("question_types_supported", []),
                    "raw_preview": "",
                },
                trace_key=trace_key,
            )

    def _mark_client_recovered(curr_client):
        if curr_client.state == ActiveClient.STATE_HALF_OPEN:
            with lock:
                curr_client.recover()
            print(
                f"\n[RECOVERY ✅] {curr_client.backend}/{curr_client.model} "
                f"đã phục hồi thành công! Tiếp tục xử lý bình thường.",
                flush=True,
            )
        else:
            curr_client.consecutive_failures = 0

    def _apply_failure_breaker(curr_client):
        """Cập nhật circuit breaker sau khi client lỗi (không giữ lock)."""
        if curr_client.state == ActiveClient.STATE_HALF_OPEN:
            curr_client.fail_recovery()
            print(
                f"\n[RECOVERY ❌] {curr_client.backend}/{curr_client.model} "
                f"phục hồi thất bại. Thử lại sau {curr_client.cooldown_seconds}s "
                f"(lần {curr_client.recovery_attempts}/{ActiveClient.MAX_RECOVERY_ATTEMPTS}).",
                flush=True,
            )
        elif curr_client.consecutive_failures >= 3:
            curr_client.trip_circuit()
            print(
                f"\n[CIRCUIT BREAKER ⏸️] {curr_client.backend} ({curr_client.model}) "
                f"tạm ngừng do {curr_client.consecutive_failures} lỗi liên tiếp. "
                f"Sẽ tự thử phục hồi sau {curr_client.cooldown_seconds}s...",
                flush=True,
            )
        else:
            client_queue.put(curr_client)  # Vẫn cho hoạt động tiếp

    def _attempt_single(curr_client, chunk, attempts):
        """Gọi LLM cho 1 chunk với retry parse. Trả (normalized_metadata|None, last_error)."""
        chunk_id = str(chunk.get("chunk_id", "")).strip()
        doc_id = str(chunk.get("doc_id", "")).strip()
        section_title = str(chunk.get("section_title", "")).strip()
        last_error = ""
        for attempt in range(1, attempts + 1):
            try:
                raw_output = curr_client.client.generate_metadata(chunk, retry_reason=last_error or None)
                return validate_metadata_payload(parse_metadata_json(raw_output)), ""
            except Exception as exc:
                last_error = str(exc)
                if curr_client.backend == "vertex":
                    from ..common.vertex_utils import is_vertex_auth_error
                    if is_vertex_auth_error(last_error):
                        with lock:
                            refreshed = curr_client.try_refresh_vertex_token()
                        if refreshed:
                            last_error = ""
                            continue
                with lock:
                    _log_trace(
                        paths,
                        {
                            "event": "chunk_attempt_failed",
                            "chunk_id": chunk_id,
                            "doc_id": doc_id,
                            "section_title": section_title,
                            "backend": curr_client.backend,
                            "model": curr_client.model,
                            "attempt": attempt,
                            "attempts": attempts,
                            "status": "retrying" if attempt < attempts else "failed",
                            "error": last_error,
                        },
                        trace_key=trace_key,
                    )
        return None, last_error

    def _estimate_batch_input_chars(batch: list[dict[str, Any]]) -> int:
        return sum(len(str(chunk.get("text") or "")) for chunk in batch)

    def _estimated_batch_output_tokens(batch_size: int) -> int:
        estimated = batch_output_tokens_per_chunk * batch_size + 512
        if max_batch_output_tokens > 0:
            return min(estimated, max_batch_output_tokens)
        return estimated

    def _is_strict_batch(batch: list[dict[str, Any]]) -> bool:
        return strict_batch_fail_fast and strict_batch_min_size > 0 and len(batch) >= strict_batch_min_size

    def _attempt_batch(curr_client, batch, attempts):
        """Gọi LLM batch với retry parse. Trả (results_map {chunk_id: metadata}, last_error)."""
        last_error = ""
        input_chars = _estimate_batch_input_chars(batch)
        requested_output_tokens = _estimated_batch_output_tokens(len(batch))
        for attempt in range(1, attempts + 1):
            try:
                print(
                    f"[BATCH] Gọi API metadata: batch_size={len(batch)}, "
                    f"input_chars≈{input_chars}, max_output_tokens≈{requested_output_tokens}, "
                    f"attempt={attempt}/{attempts}",
                    flush=True,
                )
                raw_output = curr_client.client.generate_metadata_batch(batch, retry_reason=last_error or None)
                results = parse_batch_metadata_json(raw_output)
                result_count = len(results)
                completion_ratio = result_count / len(batch) if batch else 0.0
                print(
                    f"[BATCH] Nhận kết quả: {result_count}/{len(batch)} chunks "
                    f"({completion_ratio:.1%}), raw_chars={len(raw_output or '')}",
                    flush=True,
                )
                if (
                    strict_batch_min_size > 0
                    and len(batch) >= strict_batch_min_size
                    and batch_min_completion_ratio > 0
                    and completion_ratio < batch_min_completion_ratio
                ):
                    raise RuntimeError(
                        f"Batch lớn trả thiếu kết quả: {result_count}/{len(batch)} chunks "
                        f"(< {batch_min_completion_ratio:.0%}). "
                        "Dừng để tránh fallback đơn lẻ âm thầm gây tốn API. "
                        "Hãy kiểm tra dashboard request đầu tiên có input token lớn không, "
                        "hoặc tăng output cap/giảm strict_batch_min_size."
                    )
                return results, ""
            except Exception as exc:
                last_error = str(exc)
                if curr_client.backend == "vertex":
                    from ..common.vertex_utils import is_vertex_auth_error
                    if is_vertex_auth_error(last_error):
                        with lock:
                            refreshed = curr_client.try_refresh_vertex_token()
                        if refreshed:
                            last_error = ""
                            continue
                with lock:
                    _log_trace(
                        paths,
                        {
                            "event": "batch_attempt_failed",
                            "batch_size": len(batch),
                            "chunk_ids": [str(c.get("chunk_id") or "").strip() for c in batch],
                            "backend": curr_client.backend,
                            "model": curr_client.model,
                            "attempt": attempt,
                            "attempts": attempts,
                            "status": "retrying" if attempt < attempts else "failed",
                            "error": last_error,
                            "input_chars": input_chars,
                            "requested_output_tokens": requested_output_tokens,
                        },
                        trace_key=trace_key,
                    )
        return {}, last_error

    def _log_chunk_failed(curr_client, chunk, attempts, error):
        with lock:
            _log_trace(
                paths,
                {
                    "event": "chunk_failed",
                    "chunk_id": str(chunk.get("chunk_id", "")).strip(),
                    "doc_id": str(chunk.get("doc_id", "")).strip(),
                    "section_title": str(chunk.get("section_title", "")).strip(),
                    "backend": curr_client.backend,
                    "model": curr_client.model,
                    "attempts": attempts,
                    "status": "failed",
                    "error": error or "metadata validation failed",
                    "client_state": curr_client.state,
                    "recovery_attempt": curr_client.recovery_attempts,
                },
                trace_key=trace_key,
            )

    def worker():
        attempts = 2 if bool(config_data.get("retry_on_parse_error", True)) else 1
        
        while True:
            with lock:
                if fatal_errors:
                    break
                any_hope = any(c.has_any_hope() for c in active_clients)
            if not any_hope:
                break

            # Lấy client từ hàng đợi trước để đảm bảo có tài nguyên xử lý
            curr_client = None
            try:
                curr_client = client_queue.get(timeout=1.0)
            except queue.Empty:
                continue

            if curr_client is None:
                break

            try:
                batch = task_queue.get(timeout=1.0)
            except queue.Empty:
                client_queue.put(curr_client)
                break

            if not batch:
                client_queue.put(curr_client)
                break

            # === Xử lý: 1 chunk đi đường đơn lẻ, nhiều chunk đi đường batch ===
            if len(batch) == 1:
                normalized_metadata, last_error = _attempt_single(curr_client, batch[0], attempts)
                results_map = (
                    {str(batch[0].get("chunk_id") or "").strip(): normalized_metadata}
                    if normalized_metadata is not None
                    else {}
                )
            else:
                results_map, last_error = _attempt_batch(curr_client, batch, attempts)

            batch_level_failed = bool(last_error) and not results_map and len(batch) > 1
            strict_batch_failed = _is_strict_batch(batch) and batch_level_failed
            strict_completion_failed = last_error.startswith("Batch lớn trả thiếu kết quả")
            if strict_batch_failed or strict_completion_failed:
                fatal_message = (
                    last_error
                    if strict_completion_failed
                    else (
                        f"Batch lớn thất bại toàn bộ sau {attempts} lần thử: "
                        f"batch_size={len(batch)}, input_chars≈{_estimate_batch_input_chars(batch)}, "
                        f"max_output_tokens≈{_estimated_batch_output_tokens(len(batch))}. "
                        f"Lỗi cuối: {last_error or 'không có kết quả parse được'}. "
                        "Dừng để tránh requeue/fallback sang single API call hàng loạt."
                    )
                )
                with lock:
                    fatal_errors.append(fatal_message)
                    failures_count[0] += len(batch)
                    print(f"\n[FATAL] {fatal_message}", flush=True)
                task_queue.task_done()
                break

            # Tách chunk thành công / thiếu
            succeeded: list[tuple[dict[str, Any], dict[str, Any]]] = []
            missing: list[dict[str, Any]] = []
            for chunk in batch:
                c_id = str(chunk.get("chunk_id") or "").strip()
                meta = results_map.get(c_id)
                if meta is not None:
                    succeeded.append((chunk, meta))
                else:
                    missing.append(chunk)

            # Batch trả thiếu vài chunk → Trì hoãn fallback đơn lẻ nếu còn đủ chunk để gom lô ở lượt sau
            if missing and len(batch) > 1:
                print(
                    f"[BATCH WARNING] Batch thiếu {len(missing)}/{len(batch)} chunks; "
                    "sẽ requeue hoặc fallback theo ngưỡng an toàn.",
                    flush=True,
                )
                still_missing: list[dict[str, Any]] = []
                fallback_single_now: list[dict[str, Any]] = []
                
                with lock:
                    has_pending_batches = not task_queue.empty()
                is_enough_for_future_batches = has_pending_batches or len(missing) >= 2
                
                for chunk in missing:
                    c_id = str(chunk.get("chunk_id") or "").strip()
                    # Tăng bộ đếm lỗi theo lô cho chunk này
                    with lock:
                        batch_failures_tracker[c_id] = batch_failures_tracker.get(c_id, 0) + 1
                        failures_count_for_chunk = batch_failures_tracker[c_id]
                    
                    # Nếu đã bị lỗi lô từ 2 lần trở lên, hoặc số lượng còn lại không đủ để gom lô (chỉ còn 1 chunk):
                    # Bắt buộc phải xử lý đơn lẻ ngay lập tức
                    if failures_count_for_chunk >= 2 or not is_enough_for_future_batches:
                        fallback_single_now.append(chunk)
                    else:
                        # Tạm thời đưa vào danh sách vẫn thiếu để đẩy lại vào queue xử lý lô sau
                        still_missing.append(chunk)
                
                # Chạy fallback đơn lẻ cho các chunk bắt buộc phải giải quyết ngay
                if fallback_single_now:
                    print(
                        f"[FALLBACK] Xử lý đơn lẻ {len(fallback_single_now)} chunks còn thiếu từ batch.",
                        flush=True,
                    )
                    for chunk in fallback_single_now:
                        meta, _err = _attempt_single(curr_client, chunk, 1)
                        if meta is not None:
                            succeeded.append((chunk, meta))
                        else:
                            still_missing.append(chunk)
                            
                missing = still_missing

            # Cập nhật trạng thái circuit breaker + trả client về pool
            if succeeded:
                _mark_client_recovered(curr_client)
                client_queue.put(curr_client)
            else:
                # Không chunk nào qua được → tính 1 lần lỗi cho client
                curr_client.consecutive_failures += 1
                _log_chunk_failed(curr_client, batch[0], attempts, last_error)
                _apply_failure_breaker(curr_client)

            # Ghi nhận các chunk thành công (lưu/log/ETA)
            for chunk, meta in succeeded:
                _record_success(chunk, meta, curr_client, attempts)

            if missing:
                if succeeded:
                    for chunk in missing:
                        _log_chunk_failed(curr_client, chunk, attempts, last_error)
                task_queue.put(missing)

            task_queue.task_done()

    # Tự động điều chỉnh workers để tận dụng tối đa tất cả các model instances trong pool
    num_models = len([c for c in active_clients if c.is_active])
    num_workers = max(1, min(max(workers, num_models), total_to_process, num_models))
    print(
        f"[INFO] Cấu hình chạy song song thực tế: {num_workers} workers "
        f"(tổng số model instances trong pool: {num_models}).",
        flush=True,
    )

    # Recovery Monitor: background thread tự phục hồi models bị rụng
    recovery_stop_event = threading.Event()

    def recovery_monitor():
        """Background thread giám sát và phục hồi các models bị ngắt.

        Cứ mỗi 10 giây, kiểm tra các client đang ở trạng thái OPEN.
        Nếu cooldown đã hết → chuyển sang HALF_OPEN và đẩy lại vào client_queue.
        Với Vertex AI: tự refresh token trước khi thử phục hồi.
        """
        while not recovery_stop_event.is_set():
            recovery_stop_event.wait(10)  # Kiểm tra mỗi 10 giây
            if recovery_stop_event.is_set():
                break

            # Kiểm tra còn chunk cần xử lý không
            if task_queue.empty():
                break

            for client in active_clients:
                if client.is_permanently_dead():
                    continue

                if client.is_cooldown_expired():
                    # Vertex AI: refresh token trước khi thử phục hồi
                    if client.backend == "vertex":
                        refreshed = client.try_refresh_vertex_token()
                        if refreshed:
                            with lock:
                                print(
                                    f"\n[RECOVERY 🔑] Đã refresh Vertex AI token "
                                    f"trước khi thử phục hồi {client.backend}/{client.model}.",
                                    flush=True,
                                )

                    with lock:
                        client.enter_half_open()
                        remaining = task_queue.qsize()
                        print(
                            f"\n[RECOVERY 🔄] Thử phục hồi {client.backend}/{client.model} "
                            f"(lần {client.recovery_attempts}/{ActiveClient.MAX_RECOVERY_ATTEMPTS}, "
                            f"còn {remaining} chunks chờ xử lý)...",
                            flush=True,
                        )
                        _log_trace(
                            paths,
                            {
                                "event": "client_recovery_attempt",
                                "backend": client.backend,
                                "model": client.model,
                                "recovery_attempt": client.recovery_attempts,
                                "max_recovery_attempts": ActiveClient.MAX_RECOVERY_ATTEMPTS,
                                "cooldown_seconds": client.cooldown_seconds,
                            },
                            trace_key=trace_key,
                        )
                    client_queue.put(client)

    if total_to_process > 0:
        print(
            f"\n[Tiến trình] Bắt đầu làm giàu metadata đa luồng cho {total_to_process} chunks "
            f"sử dụng {num_workers} workers và các models: "
            f"{', '.join(f'{b}/{m}' for b, m in zip(backends, models))}...",
            flush=True
        )

        # Khởi động recovery monitor như daemon thread
        recovery_thread = threading.Thread(
            target=recovery_monitor,
            name="recovery-monitor",
            daemon=True,
        )
        recovery_thread.start()

        from concurrent.futures import ThreadPoolExecutor
        try:
            with ThreadPoolExecutor(max_workers=num_workers) as executor:
                thread_futures = [executor.submit(worker) for _ in range(num_workers)]
                for future in thread_futures:
                    future.result()
        finally:
            with lock:
                if only_missing_relations:
                    temp_records = []
                    seen_chunk_ids = set()
                    for c in chunks:
                        c_id = str(c.get("chunk_id") or "").strip()
                        rec = replacement_records.get(c_id) or existing_by_chunk.get(c_id)
                        if rec is not None:
                            temp_records.append(rec)
                            seen_chunk_ids.add(c_id)
                    for rec in existing_records:
                        if rec["chunk_id"] and rec["chunk_id"] not in seen_chunk_ids:
                            temp_records.append(rec)
                    save_json(paths["llm_metadata_store"], temp_records)
                else:
                    save_json(paths["llm_metadata_store"], metadata_records)

        # Dừng recovery monitor
        recovery_stop_event.set()
        recovery_thread.join(timeout=5)

        if fatal_errors:
            raise RuntimeError(fatal_errors[0])

    # Thu thập các công việc dở dang (nếu có do tất cả client rụng)
    unfinished_chunks = []
    while not task_queue.empty():
        try:
            batch_or_chunk = task_queue.get_nowait()
        except queue.Empty:
            break
        if isinstance(batch_or_chunk, list):
            unfinished_chunks.extend(batch_or_chunk)
        elif isinstance(batch_or_chunk, dict):
            unfinished_chunks.append(batch_or_chunk)
            
    failures = len(unfinished_chunks) + failures_count[0]
    parse_failures = parse_failures_count[0]

    # Cập nhật kết quả cuối cùng
    if only_missing_relations:
        metadata_records = []
        seen_chunk_ids = set()
        for chunk in chunks:
            chunk_id = str(chunk.get("chunk_id") or "").strip()
            record = replacement_records.get(chunk_id) or existing_by_chunk.get(chunk_id)
            if record is not None:
                metadata_records.append(record)
                seen_chunk_ids.add(chunk_id)
        for record in existing_records:
            if record["chunk_id"] and record["chunk_id"] not in seen_chunk_ids:
                metadata_records.append(record)

    entity_index = build_entity_index(metadata_records)
    save_json(paths["llm_metadata_store"], metadata_records)
    save_json(paths["entity_index"], entity_index)
    graph_summary = build_graph_artifact(paths["storage_dir"])

    summary = {
        "paths": paths,
        "config": config_data,
        "requested_backend": ", ".join(backends),
        "backend": ", ".join(set(c.backend for c in active_clients)),
        "model": ", ".join(set(c.model for c in active_clients)),
        "chunk_count_available": len(chunks),
        "batch_size": effective_batch_size,
        "chunk_count_processed": processed_count[0],
        "chunk_count_enriched": len(replacement_records) if only_missing_relations else len(metadata_records),
        "metadata_record_count": len(metadata_records),
        "chunk_count_failed": failures,
        "parse_failures": parse_failures,
        "entity_count": len(entity_index),
        "relation_count": graph_summary["num_llm_edges"],
        "graph_edge_count": graph_summary["num_edges"],
        "cooccurrence_edge_count": graph_summary["num_cooccurrence_edges"],
        "only_missing_relations": only_missing_relations,
        "candidate_chunk_count": len(candidate_chunks),
        "mock_relation_quality_warning": (
            "Mock mode uses heuristic relations and should not be treated as high-quality semantic extraction."
            if any(c.backend == "mock" for c in active_clients)
            else ""
        ),
    }

    _log_trace(
        paths,
        {
            "event": "reenrich_run_completed" if only_missing_relations else "run_completed",
            "requested_backend": ", ".join(backends),
            "effective_backend": ", ".join(set(c.backend for c in active_clients)),
            "model": ", ".join(set(c.model for c in active_clients)),
            "batch_size": effective_batch_size,
            "chunk_count_processed": processed_count[0],
            "chunk_count_enriched": len(replacement_records) if only_missing_relations else len(metadata_records),
            "metadata_record_count": len(metadata_records),
            "chunk_count_failed": failures,
            "entity_count": len(entity_index),
            "relation_count": graph_summary["num_llm_edges"],
            "graph_edge_count": graph_summary["num_edges"],
            "cooccurrence_edge_count": graph_summary["num_cooccurrence_edges"],
        },
        trace_key=trace_key,
    )

    return summary
