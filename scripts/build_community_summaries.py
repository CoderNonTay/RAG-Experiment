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


from src.common.openai_service import openai_model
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
    )

    print("Community summaries built successfully.")
    print(f"- mode: {result['mode']}")
    if result.get("model"):
        print(f"- model: {result['model']}")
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
