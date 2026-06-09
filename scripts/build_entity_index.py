from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


from src.common.storage_paths import store_path, storage_root
from src.common.utils import load_json, project_root, save_json
from src.metadata_enrichment.pipeline import build_entity_index


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rebuild entity_index.json from llm_metadata_store.json.")
    parser.add_argument("--storage", default="storage", help="Storage directory containing metadata artifacts.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    storage = Path(args.storage)
    if not storage.is_absolute():
        storage = project_root() / storage
    storage = storage_root(storage)
    metadata_path = store_path("metadata", storage)
    output_path = store_path("entities", storage)

    records = load_json(metadata_path, default=None)
    if not isinstance(records, list):
        raise SystemExit(f"Expected a JSON array: {metadata_path}")
    entity_index = build_entity_index([row for row in records if isinstance(row, dict)])
    save_json(output_path, entity_index)

    print("Entity index built successfully.")
    print(f"- metadata_records: {len(records)}")
    print(f"- entities: {len(entity_index)}")
    print(f"- output: {output_path}")


if __name__ == "__main__":
    main()
