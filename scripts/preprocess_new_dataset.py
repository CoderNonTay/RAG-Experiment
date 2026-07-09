from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.utils import project_root, save_json, ensure_dir
from src.data.markdown_cleaner import clean_markdown_directory
from src.data.markdown_chunker import run_markdown_chunking

def get_dir_hash(directory: Path) -> str:
    """Tính toán hash của toàn bộ nội dung trong thư mục để tạo corpus_hash."""
    hasher = hashlib.sha256()
    for f in sorted(directory.glob("*.md")):
        hasher.update(f.read_bytes())
    return hasher.hexdigest()

def main() -> None:
    print("=== BẮT ĐẦU TIỀN XỬ LÝ BỘ DỮ LIỆU MỚI (LINEAGE MỚI) ===")
    root = project_root()
    
    raw_dir = root / "raw"
    cleaned_dir = root / "cleaned"
    processed_dir = root / "processed"
    stores_dir = root / "storage" / "stores"
    
    # 1. Kiểm tra dữ liệu đầu vào trong raw/
    raw_files = list(raw_dir.glob("*.md")) + list(raw_dir.glob("*.txt"))
    if not raw_files:
        print("  [Cảnh báo] Không tìm thấy file dữ liệu mới nào (.md hoặc .txt) trong thư mục raw/!")
        print("  Vui lòng copy các file tài liệu mới của bạn vào thư mục raw/ trước khi chạy script này.")
        sys.exit(1)
        
    print(f"Tìm thấy {len(raw_files)} file tài liệu mới trong raw/. Bắt đầu xử lý...")
    
    # Nếu có file .txt, đổi tên/chuyển đổi định dạng sang .md thô để đưa vào pipeline
    for f in raw_files:
        if f.suffix == ".txt":
            target_md = f.with_suffix(".md")
            if not target_md.exists():
                shutil.copy(str(f), str(target_md))
                print(f"  [Định dạng] Đã chuyển đổi {f.name} thành {target_md.name}")
    
    # 2. Bước 1: Dọn dẹp & Làm sạch dữ liệu (Clean Raw)
    print("\nBước 1: Chạy dọn dẹp và làm sạch dữ liệu (Raw -> Cleaned)...")
    cleaning_result = clean_markdown_directory(
        source_dir=raw_dir,
        target_dir=cleaned_dir,
        log_path=cleaned_dir / "cleaning_log.jsonl"
    )
    print(f"  - Làm sạch xong. Nhật ký lưu tại: cleaned/cleaning_log.jsonl")
    print(f"  - Số dòng đã được chuẩn hóa: {cleaning_result['cleaned_line_count']}")
    
    # 3. Bước 2: Phân tích cấu trúc tài liệu (Cleaned -> Processed)
    print("\nBước 2: Phân tích cấu trúc phân cấp tài liệu (Cleaned -> Processed)...")
    process_script = root / "scripts" / "process_dataset.py"
    try:
        # Chạy process_dataset.py để parse document và paragraph cấu trúc lưu vào processed/
        subprocess.run([sys.executable, str(process_script)], check=True)
        print("  - Phân tích cấu trúc hoàn tất. File store cấu trúc đã được lưu tại processed/.")
    except subprocess.CalledProcessError as e:
        print(f"  [Lỗi] Không thể chạy bước cấu trúc hóa tài liệu: {e}")
        sys.exit(1)
        
    # 4. Bước 3: Phân mảnh thích ứng (Processed -> Chunking -> Runtime Stores)
    print("\nBước 3: Thực hiện Adaptive Chunking và tạo runtime stores...")
    # Quá trình chunking sẽ đọc tài liệu sạch từ cleaned/ và ghi kết quả chunk chỉ mục vào storage/stores/
    chunk_result = run_markdown_chunking(
        input_dir=cleaned_dir,
        output_dir=stores_dir,
        adaptive=True
    )
    
    print("  - Phân mảnh hoàn tất:")
    print(f"    + Số lượng tài liệu: {chunk_result['document_count']}")
    print(f"    + Số lượng đoạn văn (paragraphs): {chunk_result['paragraph_count']}")
    print(f"    + Số lượng chunks (text units): {chunk_result['chunk_count']}")
    print(f"    + Kích thước chunk trung bình: {chunk_result['avg_words_per_chunk']} từ")
    
    # 5. Bước 4: Tạo file manifest lưu thông tin đợt build tại processed/
    print("\nBước 4: Khởi tạo tệp manifest ghi nhận cấu hình...")
    manifest_path = processed_dir / "build_manifest.json"
    
    # Tính hash cấu hình và corpus
    corpus_hash = get_dir_hash(cleaned_dir)
    config_hash = hashlib.sha256(b"adaptive=True;min_words=100;max_words=300").hexdigest()
    
    manifest_payload = {
        "corpus_hash": corpus_hash,
        "config_hash": config_hash,
        "prompt_version": "v1.0_adaptive",
        "model": os.getenv("OPENAI_MODEL", "gpt-5.5"),
        "temperature": float(os.getenv("OPENAI_TEMPERATURE", 0.0)),
        "seed": 42,
        "artifact_schema_version": "1.0",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S+07:00"),
        "statistics": {
            "document_count": chunk_result['document_count'],
            "paragraph_count": chunk_result['paragraph_count'],
            "chunk_count": chunk_result['chunk_count']
        }
    }
    
    save_json(manifest_path, manifest_payload)
    print(f"  - Đã lưu build_manifest.json tại: {manifest_path.relative_to(ROOT)}")
    
    print("\n=== QUÁ TRÌNH TIỀN XỬ LÝ DỮ LIỆU MỚI HOÀN TẤT THÀNH CÔNG ===")
    print("Dữ liệu cấu trúc nguyên bản nằm ở processed/. Chỉ mục chunks nằm ở storage/stores/.")

if __name__ == "__main__":
    import shutil
    main()
