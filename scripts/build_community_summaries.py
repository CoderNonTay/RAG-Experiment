from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")


from src.common.llm_service import openai_model
from src.common.utils import project_root, shorten_text
from src.metadata_enrichment.community_summary_builder import build_community_summary_artifacts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build community summaries for global retrieval.")
    parser.add_argument("--storage", default="storage", help="Storage directory containing community artifacts.")
    parser.add_argument(
        "--mode",
        choices=["extractive", "llm"],
        default="extractive",
        help="Summary generation mode.",
    )
    parser.add_argument("--model", default="", help="LLM model name for --mode llm. Defaults to OPENAI_MODEL.")
    parser.add_argument(
        "--workers",
        type=int,
        default=20,
        help="Number of workers for LLM summarization (default: 20).",
    )
    parser.add_argument(
        "--min-llm-entities",
        type=int,
        default=6,
        help="Minimum number of entities in a community to use LLM summarization. Communities with fewer entities will fall back to extractive summary (default: 6).",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Do not resume from previous progress, rebuild all summaries from scratch.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    storage_dir = Path(args.storage)
    if not storage_dir.is_absolute():
        storage_dir = project_root() / storage_dir

    result = build_community_summary_artifacts(
        storage_dir=storage_dir,
        mode=args.mode,
        model_name=args.model or openai_model(),
        workers=args.workers,
        min_llm_entities=args.min_llm_entities,
        resume=not args.no_resume,
    )

    print("Community summaries built successfully.")
    print(f"- mode: {result['mode']}")
    if result.get("backend"):
        print(f"- backend: {result['backend']}")
    if result.get("model"):
        print(f"- model: {result['model']}")
    if result.get("batch_size"):
        print(f"- batch_size: {result['batch_size']}")
    print(f"- communities: {result['community_count']}")
    print(f"- summary_store: {result['paths']['summary_store']}")
    print(f"- trace: {result['paths']['trace']}")
    print("- summaries:")
    for row in result["summary_store"]:
        print(
            f"  - {row['community_id']} | label={row['label']} | "
            f"chunks={len(row['representative_chunk_ids'])} | "
            f"entities={', '.join(row['key_entities'][:5])} | "
            f"summary={shorten_text(row['summary'], 180)}"
        )


if __name__ == "__main__":
    main()
