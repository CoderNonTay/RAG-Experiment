from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.utils import project_root, save_json, ensure_dir
from src.data.markdown_chunker import parse_markdown_document

def main() -> None:
    print("=== BẮT ĐẦU XỬ LÝ CẤU TRÚC TÀI LIỆU (PARSE DOCUMENT) ===")
    root = project_root()
    
    cleaned_dir = root / "cleaned"
    processed_dir = root / "processed"
    ensure_dir(processed_dir)
    
    cleaned_files = sorted(cleaned_dir.glob("*.md"))
    if not cleaned_files:
        print("  [Error] Không tìm thấy file markdown sạch nào trong cleaned/.")
        print("  Vui lòng chạy bước làm sạch trước.")
        sys.exit(1)
        
    print(f"Tìm thấy {len(cleaned_files)} file markdown sạch. Tiến hành phân tích cấu trúc...")
    
    documents = []
    paragraphs = []
    
    for idx, filepath in enumerate(cleaned_files, start=1):
        print(f"  [{idx}/{len(cleaned_files)}] Phân tích: {filepath.name} ...")
        try:
            parsed_doc = parse_markdown_document(filepath)
            
            # Chuyển đổi sang định dạng lưu trữ cấu trúc
            doc_record = parsed_doc.to_document_record()
            documents.append(doc_record)
            
            # Thu thập toàn bộ các paragraph
            for p in parsed_doc.paragraphs:
                paragraphs.append(p.to_dict())
                
        except Exception as e:
            print(f"  [Lỗi] Thất bại khi phân tích cấu trúc {filepath.name}: {e}")
            
    # Ghi nhận các store cấu trúc vào processed/
    doc_store_path = processed_dir / "document_store.json"
    paragraph_store_path = processed_dir / "paragraph_store.json"
    
    save_json(doc_store_path, documents)
    save_json(paragraph_store_path, paragraphs)
    
    print(f"\n  - Đã lưu trữ cấu trúc tài liệu thành công:")
    print(f"    + Document store: processed/document_store.json ({len(documents)} docs)")
    print(f"    + Paragraph store: processed/paragraph_store.json ({len(paragraphs)} paragraphs)")
    print("=== PHÂN TÍCH CẤU TRÚC HOÀN TẤT ===")

if __name__ == "__main__":
    main()
