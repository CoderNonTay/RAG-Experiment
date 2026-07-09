from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from src.common.utils import project_root
from src.embedding.embedding_model import build_embedding_artifacts, resolve_chunk_store_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build dense embeddings from the chunk store.")
    parser.add_argument(
        "--input",
        default=None,
        help="Path to chunk_store.json or the directory that contains it. "
        "Defaults to the canonical chunk store under the storage layout.",
    )
    parser.add_argument("--output", default="storage", help="Output directory for embedding artifacts.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = project_root()

    output_dir = Path(args.output)
    if not output_dir.is_absolute():
        output_dir = root / output_dir

    input_path = None
    if args.input:
        input_path = Path(args.input)
        if not input_path.is_absolute():
            input_path = root / input_path

    resolved_input = resolve_chunk_store_path(input_path, output_dir)
    summary = build_embedding_artifacts(input_path=resolved_input, output_dir=output_dir)

    print("Built embeddings successfully.")
    print(f"- Input: {summary['chunk_store_path']}")
    print(f"- Output dir: {summary['paths']['storage_dir']}")
    print(f"- Backend: {summary['backend']}")
    print(f"- Model: {summary['model_name']}")
    print(f"- Chunks: {summary['chunk_count']}")
    print(f"- Embedding dim: {summary['embedding_dim']}")
    print(f"- Embeddings: {summary['paths']['embeddings']}")
    print(f"- Embedding index: {summary['paths']['embedding_index']}")
    print(f"- Debug preview: {summary['paths']['embedding_preview']}")
    print(f"- Build trace: {summary['paths']['build_trace']}")
    if summary.get("backup_files"):
        print("- Backups:")
        for name, backup_path in summary["backup_files"].items():
            print(f"  - {name}: {backup_path}")


if __name__ == "__main__":
    main()
