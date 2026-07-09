import os
import shutil
from pathlib import Path

# Đường dẫn thư mục dự án
PROJECT_ROOT = Path(__file__).resolve().parents[1]
STORES_DIR = PROJECT_ROOT / "storage" / "stores"

# Từ điển ánh xạ từ file cũ (ở gốc stores) sang thư mục con mới
MIGRATION_MAP = {
    # Dữ liệu gốc / Dùng chung
    "document_store.json": "documents/document_store.json",
    "paragraph_store.json": "documents/paragraph_store.json",
    "chunk_store.json": "documents/chunk_store.json",
    "llm_metadata_store.json": "metadata/llm_metadata_store.json",
    "llm_metadata_store.old.json": "metadata/llm_metadata_store.old.json",
    
    # Naive RAG
    "embeddings.npy": "naive_rag/embeddings.npy",
    "embedding_index.json": "naive_rag/embedding_index.json",
    "embedding_store_preview.json": "naive_rag/embedding_store_preview.json",
    "embedding_store.json": "naive_rag/embedding_store.json",
    
    # GraphRAG / Graph nói chung
    "entity_index.json": "graph/entity_index.json",
    "graph_store.json": "graph/graph_store.json",
    "community_store.json": "graph/community_store.json",
    "community_summary_store.json": "graph/community_summary_store.json",
    "relation_embeddings.npy": "graph/relation_embeddings.npy",
    "relation_embedding_index.json": "graph/relation_embedding_index.json",
}

def migrate():
    print("=== BẮT ĐẦU DI CHUYỂN DỮ LIỆU RAG ===")
    if not STORES_DIR.exists():
        print(f"[Lỗi] Thư mục {STORES_DIR} không tồn tại. Không có dữ liệu để di chuyển.")
        return

    moved_count = 0
    skipped_count = 0

    for filename, rel_dest in MIGRATION_MAP.items():
        src_path = STORES_DIR / filename
        dest_path = STORES_DIR / rel_dest

        # Tạo thư mục con đích nếu chưa tồn tại
        dest_path.parent.mkdir(parents=True, exist_ok=True)

        if src_path.exists():
            print(f"[Di chuyển] {filename} -> {rel_dest} ...", end="")
            try:
                # Di chuyển file, ghi đè nếu đã tồn tại ở đích
                if dest_path.exists():
                    os.remove(dest_path)
                shutil.move(str(src_path), str(dest_path))
                print(" THÀNH CÔNG")
                moved_count += 1
            except Exception as e:
                print(f" THẤT BẠI (Lỗi: {e})")
        else:
            # Nếu file nguồn không có ở root, kiểm tra xem nó đã ở đích chưa
            if dest_path.exists():
                # Đã di chuyển từ trước
                skipped_count += 1
            else:
                print(f"[Bỏ qua] Không tìm thấy file gốc: {filename}")
                skipped_count += 1

    print("=====================================")
    print(f"Hoàn thành di chuyển: {moved_count} file(s) đã được chuyển.")
    print(f"Bỏ qua/Đã ở vị trí mới: {skipped_count} file(s).")
    print("=== DI CHUYỂN DỮ LIỆU HOÀN TẤT ===")

if __name__ == "__main__":
    migrate()
