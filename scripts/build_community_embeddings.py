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


from src.metadata_enrichment.community_summary_builder import build_community_embeddings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build pre-computed embeddings for community summaries.")
    parser.add_argument("--storage", default="storage", help="Storage directory containing community artifacts.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    storage_dir = Path(args.storage)
    if not storage_dir.is_absolute():
        storage_dir = ROOT / storage_dir

    print(f"Bắt đầu sinh vector embedding cho tóm tắt cộng đồng tại: {storage_dir}")
    build_community_embeddings(storage_dir=storage_dir)
    print("Hoàn tất!")


if __name__ == "__main__":
    main()
