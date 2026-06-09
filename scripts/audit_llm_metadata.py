from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


from src.common.utils import project_root
from src.metadata_enrichment.audit import audit_metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit LLM metadata quality and relation coverage.")
    parser.add_argument("--storage", default="storage", help="Storage directory containing pipeline artifacts.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    storage = Path(args.storage)
    if not storage.is_absolute():
        storage = project_root() / storage

    report = audit_metadata(storage)
    summary = report["summary"]
    formats = report["relation_format_counts"]

    print("Metadata audit completed.")
    print(f"- chunks: {summary['num_chunks']}")
    print(f"- metadata_records: {summary['num_metadata_records']}")
    print(f"- missing_metadata_chunks: {summary['num_missing_metadata_chunks']}")
    print(f"- chunks_with_entities: {summary['chunks_with_entities']}")
    print(f"- chunks_with_relations: {summary['chunks_with_relations']}")
    print(f"- relation_chunk_ratio: {summary['relation_chunk_ratio']:.2%}")
    print(f"- total_raw_relations: {summary['total_raw_relations']}")
    print(f"- average_relations_per_chunk: {summary['average_relations_per_chunk']:.3f}")
    print(f"- valid_relations: {formats['valid_relation_count']}")
    print(f"- alternate_format_relations: {formats['alternate_format_relation_count']}")
    print(f"- invalid_relations: {formats['invalid_relation_count']}")
    print(f"- malformed_relations: {formats['malformed_relation_count']}")
    print(f"- json_report: {report['outputs']['json']}")
    print(f"- markdown_report: {report['outputs']['markdown']}")


if __name__ == "__main__":
    main()
