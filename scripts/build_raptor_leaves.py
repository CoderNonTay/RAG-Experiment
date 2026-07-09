from __future__ import annotations

"""build_raptor_leaves.py — Dựng leaf layer (level 0) cho RAPTOR.

Khâu XỬ LÝ DỮ LIỆU của RAPTOR: gói chunk + embedding sẵn có thành leaf node
đúng schema, làm input cho bước build tree (cluster -> summarize) về sau.

Tiền đề (chạy trước):
    python scripts/chunk_md.py          # tạo chunk_store.json
    python scripts/build_embeddings.py  # tạo embeddings.npy + embedding_index.json

Sử dụng:
    python scripts/build_raptor_leaves.py
    python scripts/build_raptor_leaves.py --storage storage
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.utils import project_root
from src.raptor import build_raptor_leaf_layer


def main() -> None:
    parser = argparse.ArgumentParser(description="Dựng leaf layer RAPTOR từ chunk + embedding.")
    parser.add_argument("--storage", default="storage", help="Thư mục storage (mặc định: storage).")
    args = parser.parse_args()

    root = project_root()
    storage_dir = Path(args.storage)
    if not storage_dir.is_absolute():
        storage_dir = root / storage_dir

    print("=== DỰNG LEAF LAYER RAPTOR (level 0) ===")
    try:
        summary = build_raptor_leaf_layer(storage_dir)
    except FileNotFoundError as exc:
        print(f"  [Lỗi] {exc}")
        sys.exit(1)

    print(f"  Leaf nodes : {summary['leaf_count']:,}")
    print(f"  Bỏ qua     : {summary['skipped']:,} (thiếu row/chunk_id)")
    print(f"  Embed dim  : {summary['embedding_dim']}")
    print(f"  Node store : {summary['node_store_path']}")
    print(f"  Embeddings : {summary['embeddings_path']}")
    print(f"  Index      : {summary['embedding_index_path']}")
    print("=== HOÀN TẤT (sẵn sàng cho bước cluster + summarize) ===")


if __name__ == "__main__":
    main()
