from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")


from src.common.utils import project_root
from src.common.storage_paths import store_path, storage_root


@dataclass(frozen=True)
class ValidationIssue:
    file: Path
    message: str
    chunk_id: str = ""

    def format(self) -> str:
        location = str(self.file)
        if self.chunk_id:
            location += f" | chunk_id={self.chunk_id}"
        return f"[ERROR] {location} | {self.message}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate consistency across chunk, embedding, and LLM metadata artifacts."
    )
    parser.add_argument("--storage", default="storage", help="Storage directory to validate.")
    return parser.parse_args()


def _load_json_list(path: Path, issues: list[ValidationIssue]) -> list[dict[str, Any]]:
    if not path.exists():
        issues.append(ValidationIssue(path, "File does not exist."))
        return []

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        issues.append(ValidationIssue(path, f"Cannot read valid JSON: {exc}"))
        return []

    if not isinstance(data, list):
        issues.append(ValidationIssue(path, "Expected a JSON array."))
        return []

    records: list[dict[str, Any]] = []
    for position, record in enumerate(data):
        if not isinstance(record, dict):
            issues.append(ValidationIssue(path, f"Record at position {position} must be an object."))
            continue
        records.append(record)
    return records


def _load_embedding_matrix(path: Path, issues: list[ValidationIssue]) -> np.ndarray:
    if not path.exists():
        issues.append(ValidationIssue(path, "File does not exist."))
        return np.empty((0, 0), dtype=np.float32)

    try:
        matrix = np.load(path, allow_pickle=False)
    except (OSError, ValueError) as exc:
        issues.append(ValidationIssue(path, f"Cannot load NumPy array: {exc}"))
        return np.empty((0, 0), dtype=np.float32)

    if matrix.ndim != 2:
        issues.append(ValidationIssue(path, f"Expected a 2D array, got shape {matrix.shape}."))
    return matrix


def _collect_chunk_ids(
    records: list[dict[str, Any]],
    path: Path,
    issues: list[ValidationIssue],
) -> tuple[list[str], set[str]]:
    ordered_ids: list[str] = []
    seen: set[str] = set()

    for position, record in enumerate(records):
        chunk_id = str(record.get("chunk_id") or "").strip()
        if not chunk_id:
            issues.append(ValidationIssue(path, f"Missing required chunk_id at position {position}."))
            continue
        if chunk_id in seen:
            issues.append(ValidationIssue(path, "Duplicate chunk_id.", chunk_id))
        seen.add(chunk_id)
        ordered_ids.append(chunk_id)

    return ordered_ids, seen


def _validate_embedding_index(
    records: list[dict[str, Any]],
    path: Path,
    chunk_lookup: dict[str, dict[str, Any]],
    issues: list[ValidationIssue],
) -> None:
    for position, record in enumerate(records):
        chunk_id = str(record.get("chunk_id") or "").strip()
        if "embedding" in record:
            issues.append(
                ValidationIssue(path, "Field 'embedding' is forbidden; vectors belong in embeddings.npy.", chunk_id)
            )

        if record.get("row") != position:
            issues.append(
                ValidationIssue(
                    path,
                    f"Expected row={position}, got row={record.get('row')!r}.",
                    chunk_id,
                )
            )

        if chunk_id and chunk_id not in chunk_lookup:
            issues.append(ValidationIssue(path, "chunk_id does not exist in chunk_store.json.", chunk_id))
            continue

        if chunk_id:
            chunk_doc_id = str(chunk_lookup[chunk_id].get("doc_id") or "").strip()
            index_doc_id = str(record.get("doc_id") or "").strip()
            if index_doc_id != chunk_doc_id:
                issues.append(
                    ValidationIssue(
                        path,
                        f"doc_id mismatch: index={index_doc_id!r}, chunk_store={chunk_doc_id!r}.",
                        chunk_id,
                    )
                )


def _validate_metadata_records(
    records: list[dict[str, Any]],
    path: Path,
    chunk_lookup: dict[str, dict[str, Any]],
    issues: list[ValidationIssue],
) -> tuple[int, int, Counter[str]]:
    chunks_with_entities = 0
    chunks_with_relations = 0
    entity_frequency: Counter[str] = Counter()
    entity_display_names: dict[str, str] = {}

    for position, record in enumerate(records):
        chunk_id = str(record.get("chunk_id") or "").strip()
        doc_id = str(record.get("doc_id") or "").strip()

        if chunk_id and chunk_id not in chunk_lookup:
            issues.append(ValidationIssue(path, "chunk_id does not exist in chunk_store.json.", chunk_id))

        if "doc_id" not in record or not doc_id:
            issues.append(ValidationIssue(path, "Missing required field 'doc_id'.", chunk_id))
        elif chunk_id in chunk_lookup:
            chunk_doc_id = str(chunk_lookup[chunk_id].get("doc_id") or "").strip()
            if doc_id != chunk_doc_id:
                issues.append(
                    ValidationIssue(
                        path,
                        f"doc_id mismatch: metadata={doc_id!r}, chunk_store={chunk_doc_id!r}.",
                        chunk_id,
                    )
                )

        metadata = record.get("metadata")
        if not isinstance(metadata, dict):
            issues.append(ValidationIssue(path, "Missing or invalid required object 'metadata'.", chunk_id))
            continue

        for field in ("summary", "keywords", "entities"):
            if field not in metadata:
                issues.append(ValidationIssue(path, f"Missing required field 'metadata.{field}'.", chunk_id))

        summary = metadata.get("summary")
        if "summary" in metadata and not isinstance(summary, str):
            issues.append(ValidationIssue(path, "metadata.summary must be a string.", chunk_id))

        keywords = metadata.get("keywords")
        if "keywords" in metadata and not isinstance(keywords, list):
            issues.append(ValidationIssue(path, "metadata.keywords must be an array.", chunk_id))

        entities = metadata.get("entities")
        if "entities" in metadata and not isinstance(entities, list):
            issues.append(ValidationIssue(path, "metadata.entities must be an array.", chunk_id))
            entities = []
        elif not isinstance(entities, list):
            entities = []

        valid_entity_count = 0
        for entity_position, entity in enumerate(entities):
            if not isinstance(entity, dict):
                issues.append(
                    ValidationIssue(
                        path,
                        f"metadata.entities[{entity_position}] must be an object.",
                        chunk_id,
                    )
                )
                continue
            name = str(entity.get("name") or "").strip()
            if not name:
                issues.append(
                    ValidationIssue(
                        path,
                        f"metadata.entities[{entity_position}] is missing name.",
                        chunk_id,
                    )
                )
                continue
            normalized_name = name.casefold()
            entity_display_names.setdefault(normalized_name, name)
            entity_frequency[normalized_name] += 1
            valid_entity_count += 1

        if valid_entity_count:
            chunks_with_entities += 1

        relations = metadata.get("relations", [])
        if not isinstance(relations, list):
            issues.append(ValidationIssue(path, "metadata.relations must be an array when present.", chunk_id))
        elif relations:
            chunks_with_relations += 1

    display_frequency = Counter(
        {
            entity_display_names[normalized_name]: frequency
            for normalized_name, frequency in entity_frequency.items()
        }
    )
    return chunks_with_entities, chunks_with_relations, display_frequency


def validate_pipeline(storage_dir: str | Path) -> tuple[dict[str, Any], list[ValidationIssue]]:
    storage = storage_root(storage_dir)
    paths = {
        "chunks": store_path("chunks", storage),
        "embedding_index": store_path("embedding_index", storage),
        "embeddings": store_path("embeddings", storage),
        "metadata": store_path("metadata", storage),
    }
    issues: list[ValidationIssue] = []

    chunks = _load_json_list(paths["chunks"], issues)
    embedding_index = _load_json_list(paths["embedding_index"], issues)
    metadata_records = _load_json_list(paths["metadata"], issues)
    embedding_matrix = _load_embedding_matrix(paths["embeddings"], issues)

    _, chunk_ids = _collect_chunk_ids(chunks, paths["chunks"], issues)
    _, embedding_ids = _collect_chunk_ids(
        embedding_index, paths["embedding_index"], issues
    )
    _, metadata_ids = _collect_chunk_ids(metadata_records, paths["metadata"], issues)
    chunk_lookup = {
        str(record.get("chunk_id") or "").strip(): record
        for record in chunks
        if str(record.get("chunk_id") or "").strip()
    }

    _validate_embedding_index(embedding_index, paths["embedding_index"], chunk_lookup, issues)
    chunks_with_entities, chunks_with_relations, entity_frequency = _validate_metadata_records(
        metadata_records, paths["metadata"], chunk_lookup, issues
    )

    if len(embedding_index) != len(chunks):
        issues.append(
            ValidationIssue(
                paths["embedding_index"],
                f"Record count {len(embedding_index)} does not match chunk_store.json count {len(chunks)}.",
            )
        )

    if embedding_matrix.ndim == 2 and embedding_matrix.shape[0] != len(chunks):
        issues.append(
            ValidationIssue(
                paths["embeddings"],
                f"Row count {embedding_matrix.shape[0]} does not match chunk_store.json count {len(chunks)}.",
            )
        )

    if embedding_matrix.ndim == 2 and embedding_matrix.shape[0] != len(embedding_index):
        issues.append(
            ValidationIssue(
                paths["embeddings"],
                f"Row count {embedding_matrix.shape[0]} does not match embedding_index.json count {len(embedding_index)}.",
            )
        )

    if len(metadata_records) != len(chunks):
        issues.append(
            ValidationIssue(
                paths["metadata"],
                f"Record count {len(metadata_records)} does not match chunk_store.json count {len(chunks)}.",
            )
        )

    for chunk_id in sorted(chunk_ids - embedding_ids):
        issues.append(
            ValidationIssue(
                paths["embedding_index"],
                "Missing embedding index record for chunk.",
                chunk_id,
            )
        )

    for chunk_id in sorted(chunk_ids - metadata_ids):
        issues.append(
            ValidationIssue(
                paths["metadata"],
                "Missing metadata record for chunk.",
                chunk_id,
            )
        )

    summary = {
        "num_chunks": len(chunks),
        "embedding_shape": tuple(int(value) for value in embedding_matrix.shape),
        "num_embedding_index_records": len(embedding_index),
        "num_metadata_records": len(metadata_records),
        "num_chunks_with_entities": chunks_with_entities,
        "num_chunks_with_relations": chunks_with_relations,
        "top_entities": entity_frequency.most_common(20),
        "num_errors": len(issues),
    }
    return summary, issues


def _print_summary(summary: dict[str, Any]) -> None:
    print("Pipeline validation summary")
    print(f"- num_chunks: {summary['num_chunks']}")
    print(f"- embedding_shape: {summary['embedding_shape']}")
    print(f"- num_embedding_index_records: {summary['num_embedding_index_records']}")
    print(f"- num_metadata_records: {summary['num_metadata_records']}")
    print(f"- num_chunks_with_entities: {summary['num_chunks_with_entities']}")
    print(f"- num_chunks_with_relations: {summary['num_chunks_with_relations']}")
    print("- top_20_entities_by_frequency:")
    top_entities = summary["top_entities"]
    if not top_entities:
        print("  (none)")
    for rank, (name, frequency) in enumerate(top_entities, start=1):
        print(f"  {rank:>2}. {name}: {frequency}")
    print(f"- num_errors: {summary['num_errors']}")


def main() -> None:
    args = parse_args()
    storage_dir = Path(args.storage)
    if not storage_dir.is_absolute():
        storage_dir = project_root() / storage_dir

    summary, issues = validate_pipeline(storage_dir)
    _print_summary(summary)

    if issues:
        print("\nValidation errors")
        for issue in issues:
            print(issue.format())
        raise SystemExit(1)

    print("\nValidation passed.")


if __name__ == "__main__":
    main()
