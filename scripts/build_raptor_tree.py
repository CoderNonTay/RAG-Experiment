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

from src.common.utils import project_root
from src.raptor import build_raptor_tree


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dựng RAPTOR summary tree từ leaf nodes.")
    parser.add_argument("--storage", default="storage", help="Thư mục storage.")
    parser.add_argument("--config", default="config/llm_config.json", help="File cấu hình LLM.")
    parser.add_argument("--max-levels", type=int, default=3, help="Số tầng RAPTOR tối đa.")
    parser.add_argument("--max-children", type=int, default=8, help="Số node con tối đa mỗi cụm.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = project_root()
    storage_dir = Path(args.storage)
    if not storage_dir.is_absolute():
        storage_dir = root / storage_dir
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = root / config_path

    summary = build_raptor_tree(
        storage_dir=storage_dir,
        config_path=config_path,
        max_levels=args.max_levels,
        max_children=args.max_children,
    )
    print("RAPTOR tree built successfully.")
    print(f"- node_count: {summary['node_count']}")
    print(f"- levels: {summary['levels']}")
    print(f"- embedding_shape: {summary['embedding_shape']}")
    print(f"- backend: {summary['backend']}")
    print(f"- model: {summary['model']}")
    print(f"- batch_size: {summary['batch_size']}")


if __name__ == "__main__":
    main()
