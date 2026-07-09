from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from src.common.utils import project_root
from src.embedding.embedding_model import resolve_chunk_store_path
from src.metadata_enrichment.pipeline import enrich_metadata_storage


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Enrich chunk metadata with a mock or real LLM backend.")
    parser.add_argument(
        "--input",
        default=None,
        help="Path to chunk_store.json or its storage root. "
        "Defaults to the canonical chunk store under the storage layout.",
    )
    parser.add_argument("--output", default="storage", help="Output directory for metadata artifacts.")
    parser.add_argument("--config", default="config/llm_config.json", help="Path to llm_config.json.")
    parser.add_argument(
        "--max-chunks",
        type=int,
        default=None,
        help="Override config max_chunks for this run.",
    )
    parser.add_argument(
        "--only-missing-relations",
        "--only_missing_relations",
        dest="only_missing_relations",
        action="store_true",
        help="Re-enrich only chunks with missing, empty, or invalid relations while preserving other metadata.",
    )
    retry_group = parser.add_mutually_exclusive_group()
    retry_group.add_argument(
        "--retry-on-parse-error",
        dest="retry_on_parse_error",
        action="store_true",
        help="Retry once when the LLM output cannot be parsed or validated.",
    )
    retry_group.add_argument(
        "--no-retry-on-parse-error",
        dest="retry_on_parse_error",
        action="store_false",
        help="Do not retry if parsing or validation fails.",
    )
    parser.add_argument(
        "--backend",
        default=None,
        help="Override LLM backend: 'openai', 'ollama', 'vertex', 'mock', or a comma-separated list like 'openai,ollama,vertex'.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Override model name: e.g. 'gpt-4o-mini', 'gemma4:31b-cloud', 'gemini-2.5-flash', or a comma-separated list.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of worker threads for parallel processing (default: 1).",
    )
    parser.set_defaults(retry_on_parse_error=None)
    return parser.parse_args()


def _resolve_path(raw_path: str) -> Path:
    target = Path(raw_path)
    if not target.is_absolute():
        target = project_root() / target
    return target


def main() -> None:
    args = parse_args()
    input_path = _resolve_path(args.input) if args.input else None
    output_dir = _resolve_path(args.output)
    config_path = _resolve_path(args.config)

    config_overrides: dict[str, object] = {}
    if args.backend:
        if "," in args.backend:
            config_overrides["backends"] = [b.strip() for b in args.backend.split(",") if b.strip()]
        else:
            config_overrides["backend"] = args.backend.strip()
            
    if args.model:
        if "," in args.model:
            config_overrides["models"] = [m.strip() for m in args.model.split(",") if m.strip()]
        else:
            config_overrides["model"] = args.model.strip()

    summary = enrich_metadata_storage(
        input_path=input_path,
        output_dir=output_dir,
        config_path=config_path,
        config=config_overrides if config_overrides else None,
        retry_on_parse_error=args.retry_on_parse_error,
        max_chunks=args.max_chunks,
        only_missing_relations=args.only_missing_relations,
        workers=args.workers,
    )

    resolved_input = resolve_chunk_store_path(input_path, output_dir)
    print("Metadata enrichment completed.")
    print(f"- Input: {resolved_input}")
    print(f"- Config: {config_path}")
    print(f"- Output dir: {output_dir}")
    print(f"- Requested backend: {summary['requested_backend']}")
    print(f"- Effective backend: {summary['backend']}")
    print(f"- Model: {summary['model']}")
    print(f"- Chunks available: {summary['chunk_count_available']}")
    print(f"- Candidate chunks: {summary.get('candidate_chunk_count', summary['chunk_count_available'])}")
    print(f"- Chunks processed: {summary['chunk_count_processed']}")
    print(f"- Chunks enriched: {summary['chunk_count_enriched']}")
    print(f"- Metadata records after merge: {summary.get('metadata_record_count', summary['chunk_count_enriched'])}")
    print(f"- Failed chunks: {summary['chunk_count_failed']}")
    print(f"- Entities: {summary['entity_count']}")
    print(f"- LLM relation edges: {summary['relation_count']}")
    print(f"- Co-occurrence edges: {summary['cooccurrence_edge_count']}")
    print(f"- Total graph edges: {summary['graph_edge_count']}")
    print(f"- Metadata store: {summary['paths']['llm_metadata_store']}")
    print(f"- Trace: {summary['paths']['llm_metadata_trace']}")
    print(f"- Entity index: {summary['paths']['entity_index']}")
    print(f"- Graph store: {summary['paths']['graph_store']}")
    if summary.get("only_missing_relations"):
        print(f"- Backup: {summary['paths']['llm_metadata_store_backup']}")
        print(f"- Re-enrich trace: {summary['paths']['llm_metadata_reenrich_trace']}")
    if summary.get("mock_relation_quality_warning"):
        print(f"WARNING: {summary['mock_relation_quality_warning']}")


if __name__ == "__main__":
    main()
